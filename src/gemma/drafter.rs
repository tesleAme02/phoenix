//! Gemma 4's drafter: a small model that Google publishes for it, gemma-4-E4B-it-assistant, and that
//! guesses the tokens that follow. It has no keys of its own: it attends to those that Gemma keeps,
//! and starts from the state that gave the last token. Gemma checks its guesses together, in one pass
//! over the weights, so what it writes does not change; only how soon.

use super::{Gemma, Input, head, products};
use crate::gguf::{Config, Kind};
use crate::kernels as k;
use crate::model::{Embedding, Weight, add, normed};
use crate::team::{Member, Slots, team};
use crate::{Error, Result, reader};
use serde_json::Value;
use std::cell::Cell;
use std::fs::File;
use std::path::{Path, PathBuf};

/// How likely the first guess has to be, the first two together and the three, no more. On an M1 a
/// pass of Gemma over two, three and four tokens takes 1.1, 1.2 and 1.5 times what it takes over one,
/// and over five twice as long; and guesses that it calls less than 0.9 likely come right less often.
const SURE: [f32; 3] = [0.2, 0.35, 0.5];
/// How many of its guesses have to be a copy's first tokens for the whole copy to be checked.
const SAME: usize = 8;
/// The groups of tokens it looks for the next one in: `centroid_intermediate_top_k` in its config.json.
const GROUPS: usize = 32;
const EPS: f32 = 1e-6;

struct Layer {
    norm: Vec<f32>,
    q: Weight,
    q_norm: Vec<f32>,
    out: Weight,
    post_attention: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Weight,
    up: Weight,
    down: Weight,
    post_ffw: Vec<f32>,
    scale: f32,
}

pub(crate) struct Drafter {
    /// Its state from Gemma's embedding of the last token and the state of Gemma's that gave it.
    pre: Weight,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    /// The state that Gemma would have, for the next guess.
    post: Weight,
    /// Each group of tokens, and their embeddings a group after another, whose tokens these are.
    groups: Weight,
    embed: Weight,
    tokens: Vec<u32>,
}

/// Where the drafter of a model is, whose weights are at `model`.
fn path(model: &Path) -> PathBuf {
    model.with_file_name("drafter").join("model.safetensors")
}

/// The memory that it takes; 0 if there is none.
pub(crate) fn bytes(model: &Path) -> u64 {
    // BF16 in the file and Q8_0 in memory, whose blocks of 32 values take 34 bytes; an empty file is a
    // wrong one, and not none
    std::fs::metadata(path(model)).map_or(0, |m| (m.len() / 64 + 1) * 34)
}

/// A file of tensors as Hugging Face's safetensors writes them: the length of the header, the header,
/// in JSON, and the values.
struct Tensors {
    file: File,
    path: PathBuf,
    header: Value,
    /// Where the values start, and end.
    data: u64,
    size: u64,
}

impl Tensors {
    fn open(path: PathBuf) -> Result<Tensors> {
        let bad = |why: &str| Error::Format(format!("{}: {why}", path.display()));
        let file = File::open(&path)?;
        let size = file.metadata()?.len();
        let mut n = [0; 8];
        reader::read(&file, 0, &mut n, 8).map_err(|_| bad("the file is cut short"))?;
        let n = u64::from_le_bytes(n);
        if n > size - 8 {
            return Err(bad("this is no safetensors file, or it is cut short"));
        }
        let mut header = vec![0; n as usize];
        reader::read(&file, 8, &mut header, n as usize)?;
        let header: Value = serde_json::from_slice(&header).map_err(|_| bad("this is no safetensors file"))?;
        if !header.is_object() {
            return Err(bad("this is no safetensors file"));
        }
        Ok(Tensors { file, path, header, data: 8 + n, size })
    }

    fn bad(&self, why: String) -> Error {
        Error::Format(format!("{}: {why}", self.path.display()))
    }

    /// The rows and columns of a tensor.
    fn shape(&self, name: &str) -> Result<[usize; 2]> {
        let shape = self.header[name]["shape"].as_array().ok_or_else(|| self.bad(format!("no {name}")))?;
        let n = |i: usize| shape[i].as_u64().map(|n| n as usize);
        match shape.len() {
            1 => n(0).map(|cols| [1, cols]),
            2 => n(0).zip(n(1)).map(|(rows, cols)| [rows, cols]),
            _ => None,
        }
        .filter(|s| s[0] > 0 && s[1] > 0)
        .ok_or_else(|| self.bad(format!("{name} is no matrix")))
    }

    /// Where a tensor of this type and shape is in the file.
    fn find(&self, name: &str, ty: &str, value: usize, [rows, cols]: [usize; 2]) -> Result<u64> {
        let shape = self.shape(name)?;
        let t = &self.header[name];
        if shape != [rows, cols] || t["dtype"] != ty {
            let [r, c] = shape;
            return Err(self.bad(format!("{name} is {r} x {c} of {}, not {rows} x {cols} of {ty}", t["dtype"])));
        }
        let [from, to] = [0, 1].map(|i| t["data_offsets"][i].as_u64().unwrap_or(0));
        if to.checked_sub(from) != Some((rows * cols * value) as u64) || self.data.checked_add(to).is_none_or(|to| to > self.size) {
            return Err(self.bad(format!("the file is cut short: {name} ends after it")));
        }
        Ok(self.data + from)
    }

    /// `each` of the rows of a matrix, with its number, read some 1 MB at a time.
    fn rows(&self, name: &str, [rows, cols]: [usize; 2], mut each: impl FnMut(usize, &[f32])) -> Result<()> {
        let (at, row) = (self.find(name, "BF16", 2, [rows, cols])?, 2 * cols);
        let some = ((1 << 20) / row).clamp(1, rows);
        let (mut buf, mut x) = (vec![0; some * row], vec![0.0; cols]);
        for first in (0..rows).step_by(some) {
            let n = some.min(rows - first) * row;
            reader::read(&self.file, at + (first * row) as u64, &mut buf, n)?;
            for (r, b) in buf[..n].chunks_exact(row).enumerate() {
                k::dequantize(Kind::Bf16, b, &mut x)?;
                each(first + r, &x);
            }
        }
        Ok(())
    }

    fn floats(&self, name: &str, cols: usize) -> Result<Vec<f32>> {
        let mut v = Vec::new();
        self.rows(name, [1, cols], |_, x| v.extend_from_slice(x))?;
        Ok(v)
    }

    /// A matrix with its row r at `place(r)`. As Q8_0 it takes half the memory, and guesses as well.
    fn weight(&self, name: &str, shape: [usize; 2], place: impl Fn(usize) -> usize) -> Result<Weight> {
        let mut w = Weight::q8(shape[0], shape[1])?;
        self.rows(name, shape, |r, x| w.set_row(place(r), x))?;
        Ok(w)
    }
}

impl Drafter {
    pub(crate) fn load(model: &Path, c: &Config) -> Result<Drafter> {
        let (t, g) = (Tensors::open(path(model))?, c.gemma.as_ref().expect("a Gemma"));
        let [groups, d] = t.shape("masked_embedding.centroids.weight")?;
        if c.vocab % groups != 0 || d % 32 != 0 {
            return Err(t.bad(format!("{groups} groups of tokens, of {d} values each, do not suit a vocabulary of {}", c.vocab)));
        }
        let weight = |name: &str, rows, cols| t.weight(&format!("{name}.weight"), [rows, cols], |r| r);

        // the groups' tokens, a group after another: every token once
        let order = "masked_embedding.token_ordering";
        let mut buf = vec![0; 8 * c.vocab];
        reader::read(&t.file, t.find(order, "I64", 8, [1, c.vocab])?, &mut buf, 8 * c.vocab)?;
        let tokens: Vec<u32> =
            buf.chunks_exact(8).map(|b| b.try_into().map_or(0, u64::from_le_bytes).min(u32::MAX as u64) as u32).collect();
        let mut place = vec![usize::MAX; c.vocab];
        for (i, &id) in tokens.iter().enumerate() {
            match place.get_mut(id as usize) {
                Some(p) if *p == usize::MAX => *p = i,
                _ => return Err(t.bad(format!("{order} does not have every token once"))),
            }
        }

        let mut layers = Vec::new();
        while layers.is_empty() || t.header.get(format!("model.layers.{}.layer_scalar", layers.len())).is_some() {
            let n = |s: &str| format!("model.layers.{}.{s}", layers.len());
            let norm = |s: &str| t.floats(&n(&format!("{s}_layernorm.weight")), d);
            let ([_, hd], [heads, _]) = (t.shape(&n("self_attn.q_norm.weight"))?, t.shape(&n("self_attn.q_proj.weight"))?);
            // the keys are Gemma's: the heads are as its local layers' or as the others', and some for each
            if ![g.head_dim_local, c.head_dim].contains(&hd) || heads % (c.kv_heads * hd) != 0 {
                return Err(t.bad(format!("{} has heads that this model's keys do not suit", n("self_attn"))));
            }
            let [inner, _] = t.shape(&n("mlp.gate_proj.weight"))?;
            layers.push(Layer {
                norm: norm("input")?,
                q: weight(&n("self_attn.q_proj"), heads, d)?,
                q_norm: t.floats(&n("self_attn.q_norm.weight"), hd)?,
                out: weight(&n("self_attn.o_proj"), d, heads)?,
                post_attention: norm("post_attention")?,
                ffn_norm: norm("pre_feedforward")?,
                gate: weight(&n("mlp.gate_proj"), inner, d)?,
                up: weight(&n("mlp.up_proj"), inner, d)?,
                down: weight(&n("mlp.down_proj"), d, inner)?,
                post_ffw: norm("post_feedforward")?,
                scale: t.floats(&n("layer_scalar"), 1)?[0],
            });
        }
        Ok(Drafter {
            pre: weight("pre_projection", d, 2 * c.hidden)?,
            layers,
            norm: t.floats("model.norm.weight", d)?,
            post: weight("post_projection", c.hidden, d)?,
            groups: weight("masked_embedding.centroids", groups, d)?,
            embed: t.weight("model.embed_tokens.weight", [c.vocab, d], |id| place[id])?,
            tokens,
        })
    }

    /// The tokens that likely follow `last`: `copy`, which followed the same words before, if it guesses
    /// so too; otherwise its own guesses, up to `most`, and none that is not sure enough. Gemma, `g`,
    /// holds the `pos` tokens before `last`, and `h` is the state that gave it. `embed` and `output` are
    /// for Gemma's embedding. By a team of the pool's threads, as `Gemma::few`: what each member does on
    /// its own is little, and gives them all the same.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn guess(
        &self,
        c: &Config,
        g: &Gemma,
        (embed, output): (&Embedding, &Weight),
        h: &[f32],
        last: u32,
        pos: usize,
        most: usize,
        copy: &[u32],
    ) -> Vec<u32> {
        // the last token's position is that of every guess: it was trained so
        let angles = [false, true].map(|local| g.angles(c, local, pos));
        let (scale, group) = ((c.hidden as f32).sqrt(), self.tokens.len() / self.groups.rows);
        let widest = self.layers.iter().map(|l| (2 * l.gate.rows).max(l.q.rows)).max().unwrap_or(0);
        let widest = widest.max(self.post.rows + self.groups.rows).max(GROUPS * group);
        let slots = [Slots::new(widest), Slots::new(widest)];
        let mut done = team(|m| {
            let t = Turns { m, slots: &slots, turn: Cell::new(0) };
            let (mut h, mut last, mut sure, mut ids) = (h.to_vec(), last, 1.0, Vec::new());
            // of its guesses, those that it is sure of; and of the copy's, those to compare
            let (mut enough, same) = (SURE.len().min(most), SAME.min(copy.len()));
            while ids.len() < enough || ids.len() < same && copy.starts_with(&ids) {
                let mut x = t.whole(c.hidden, |into| {
                    m.share(1, |_| {
                        let mut x = vec![0.0; c.hidden];
                        if embed.rows(output, &[last], &mut x).is_err() {
                            // nor is any number what follows from it: no guess
                            x.fill(f32::NAN);
                        }
                        x.iter_mut().for_each(|v| *v *= scale);
                        into.put(0, &x);
                    })
                });
                x.append(&mut h);
                let mut x = t.mul(&x, &[&self.pre]);
                for l in &self.layers {
                    l.run(&t, c, g, &mut x, pos, &angles);
                }
                let x = normed(&x, &self.norm, EPS);
                h = t.mul(&x, &[&self.post, &self.groups]);
                let near = h.split_off(self.post.rows);

                // the tokens of the groups nearest to its state
                let (mut best, some) = ((0..near.len()).collect::<Vec<_>>(), GROUPS.min(near.len()));
                best.select_nth_unstable_by(some - 1, |&a, &b| near[b].total_cmp(&near[a]).then(a.cmp(&b)));
                best.truncate(some);
                let input = Input::new(&x, x.len(), false, &[&self.embed]);
                let mut p = t.whole(some * group, |into| {
                    m.share(some, |i| {
                        let mut y = vec![0.0; group];
                        input.part(&self.embed, best[i] * group, &mut y);
                        into.put(i * group, &y);
                    })
                });
                k::softmax(&mut p);
                let top = (0..p.len()).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0);
                sure *= p[top];
                if ids.len() < enough && (sure < SURE[ids.len()] || sure.is_nan()) {
                    enough = ids.len();
                }
                last = self.tokens[best[top / group] * group + top % group];
                ids.push(last);
            }
            if copy.len() > enough && ids.starts_with(&copy[..same]) {
                return copy.to_vec();
            }
            ids.truncate(enough);
            ids
        });
        done.swap_remove(0)
    }
}

/// A member of the team, and what all of them write in parts and read whole, by turns: who still reads
/// one when another writes the next is done with it before anyone writes in it again.
struct Turns<'a> {
    m: &'a Member<'a>,
    slots: &'a [Slots; 2],
    turn: Cell<usize>,
}

impl Turns<'_> {
    /// The `n` values that the members write with `f`.
    fn whole(&self, n: usize, f: impl FnOnce(&Slots)) -> Vec<f32> {
        let into = &self.slots[self.turn.replace(1 - self.turn.get())];
        f(into);
        let mut y = vec![0.0; n];
        into.get(0, &mut y);
        y
    }

    /// x . each row of `ws`, one after another.
    fn mul(&self, x: &[f32], ws: &[&Weight]) -> Vec<f32> {
        let mut n = 0;
        let mut at = |rows| {
            n += rows;
            n - rows
        };
        let at: Vec<_> = ws.iter().map(|&w| (w, at(w.rows))).collect();
        self.whole(n, |into| products(self.m, &Input::new(x, x.len(), false, ws), &at, into))
    }
}

impl Layer {
    /// The state `x` after the layer, with Gemma's keys and values of the positions before `pos`, that
    /// of the last token.
    fn run(&self, t: &Turns, c: &Config, g: &Gemma, x: &mut [f32], pos: usize, angles: &[Vec<(f32, f32)>; 2]) {
        let shape = c.gemma.as_ref().expect("a Gemma");
        let (hd, local) = (self.q_norm.len(), self.q_norm.len() == shape.head_dim_local);
        let mut q = t.mul(&normed(x, &self.norm, EPS), &[&self.q]);
        for h in q.chunks_exact_mut(hd) {
            k::rms_norm(h, &self.q_norm, EPS);
            k::rope(h, &angles[local as usize]);
        }
        // those of the last layer of its kind that keeps them
        let src = &g.layers[shape.own_kv - if local { 2 } else { 1 }];
        let (kv, share) = (c.kv_heads * hd, q.len() / c.kv_heads);
        let from = if local { (pos + 1).saturating_sub(shape.window) } else { 0 };
        let a = t.whole(q.len(), |into| {
            t.m.share(c.kv_heads, |i| {
                let [ks, vs] = [&src.keys, &src.values].map(|b| head(b, g.ring, local, kv, i * hd..(i + 1) * hd, from..pos));
                let mut out = vec![0.0; share];
                out.chunks_mut(4 * hd).zip(q[i * share..][..share].chunks(4 * hd)).for_each(|(o, q)| k::attend(o, q, &ks, &vs, hd, 1.0));
                into.put(i * share, &out);
            })
        });
        add(x, &normed(&t.mul(&a, &[&self.out]), &self.post_attention, EPS));

        let mut inner = t.mul(&normed(x, &self.ffn_norm, EPS), &[&self.gate, &self.up]);
        let (gate, up) = inner.split_at_mut(self.gate.rows);
        k::gelu_mul(gate, up);
        add(x, &normed(&t.mul(gate, &[&self.down]), &self.post_ffw, EPS));
        x.iter_mut().for_each(|v| *v *= self.scale);
    }
}
