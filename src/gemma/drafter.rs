//! Gemma 4's drafter: a small model that Google publishes for it, gemma-4-E4B-it-assistant, and that
//! guesses the tokens that follow. It has no keys of its own: it attends to those that Gemma keeps,
//! and starts from the state that gave the last token. Gemma checks its guesses together, in one pass
//! over the weights, so what it writes does not change; only how soon.

use super::{Attention, Gemma, Input, head, products, widths};
use crate::Result;
use crate::gguf::{Config, Gguf, Kind};
use crate::kernels::{self as k, Store};
use crate::model::{Embedding, Weight, add, normed};
use crate::safetensors::Tensors;
use crate::team::{Member, Slots, team};
use std::cell::Cell;
use std::path::{Path, PathBuf};

/// How likely the first guess has to be, the first two together and the three, no more. On an M1 a
/// pass of Gemma over two, three and four tokens takes 1.1, 1.2 and 1.5 times what it takes over one,
/// and over five twice as long; and guesses that it calls less than 0.9 likely come right less often.
const SURE: [f32; 3] = [0.2, 0.35, 0.5];
/// The same for the mobile version, whose pass over four tokens takes 1.3 times that over one.
const MOBILE_SURE: [f32; 3] = [0.1, 0.2, 0.3];
/// How many of its guesses have to be a copy's first tokens for the whole copy to be checked.
const SAME: usize = 8;
/// The groups of tokens it looks for the next one in: `centroid_intermediate_top_k` in its config.json.
const GROUPS: usize = 32;
const EPS: f32 = 1e-6;

/// What Google's drafter for gemma-4-E4B-it lacks to guess after its mobile version, whose words have 2 bits a
/// value and whose states are not those that it was trained with. Products of a column and a row that some of its
/// matrices get added, in the order that `load` reads them: a scale, and both in 8 bits.
const MOBILE: &[u8] = include_bytes!("mobile.bin");
/// The products of its `pre_projection`, and of each of the others.
const RANKS: [usize; 2] = [128, 16];
/// How that drafter's `pre_projection` starts.
const GOOGLES: [f32; 4] = [0.1015625, 0.1015625, 0.083_007_81, -0.109375];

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
    sure: [f32; 3],
}

/// What the drafter whose `pre_projection` starts with `row` lacks to guess after a Gemma with its words in `words`,
/// and how sure its guesses have to be then.
fn fitted(words: Kind, row: &[f32]) -> (&'static [u8], [f32; 3]) {
    match words == Kind::Q2F && row.starts_with(&GOOGLES) {
        true => (MOBILE, MOBILE_SURE),
        false => (&[], SURE),
    }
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

impl Tensors {
    /// A matrix plus the products of `more`, with its row r at `place(r)`. As Q8_0 it takes half the memory, and
    /// guesses as well.
    fn weight(&self, name: &str, [rows, cols]: [usize; 2], more: &[u8], place: impl Fn(usize) -> usize) -> Result<Weight> {
        let (mut w, mut y) = (Weight::q8(rows, cols)?, vec![0.0; cols]);
        self.rows(name, [rows, cols], |r, x| {
            y.copy_from_slice(x);
            for p in more.chunks_exact(4 + rows + cols) {
                let by = f32::from_le_bytes([p[0], p[1], p[2], p[3]]) * f32::from(p[4 + r] as i8);
                y.iter_mut().zip(&p[4 + rows..]).for_each(|(y, &v)| *y += by * f32::from(v as i8));
            }
            w.set_row(place(r), &y);
        })?;
        Ok(w)
    }
}

impl Drafter {
    pub(crate) fn load(gguf: &Gguf) -> Result<Drafter> {
        let c = gguf.config();
        let (t, g) = (Tensors::open(path(gguf.path()))?, c.gemma.as_ref().expect("a Gemma"));
        let [groups, d] = t.shape("masked_embedding.centroids.weight")?;
        if c.vocab % groups != 0 || d % 32 != 0 {
            return Err(t.bad(format!("{groups} groups of tokens, of {d} values each, do not suit a vocabulary of {}", c.vocab)));
        }
        let words = gguf.tensor("token_embd.weight")?.kind;
        let (mut more, mut sure): (&[u8], _) = (&[], SURE);
        t.rows("pre_projection.weight", [d, 2 * c.hidden], |r, x| {
            if r == 0 {
                (more, sure) = fitted(words, x);
            }
        })?;
        let mut weight = |name: &str, rows, cols, rank| {
            let (now, after) = more.split_at(more.len().min(rank * (4 + rows + cols)));
            more = after;
            t.weight(&format!("{name}.weight"), [rows, cols], now, |r| r)
        };

        // the groups' tokens, a group after another: every token once
        let order = "masked_embedding.token_ordering";
        let mut tokens = Vec::new();
        t.bytes(order, ("I64", 8), [1, c.vocab], |_, b| {
            tokens.extend(b.chunks_exact(8).map(|b| b.try_into().map_or(0, u64::from_le_bytes).min(u32::MAX as u64) as u32));
            Ok(())
        })?;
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
            let norm = |s: &str| t.floats(&n(&format!("{s}_layernorm.weight")), [1, d]);
            let ([_, hd], [heads, _]) = (t.shape(&n("self_attn.q_norm.weight"))?, t.shape(&n("self_attn.q_proj.weight"))?);
            // the keys are Gemma's: the heads are as its local layers' or as the others', and some for each
            if ![g.head_dim_local, c.head_dim].contains(&hd) || heads % (c.kv_heads * hd) != 0 {
                return Err(t.bad(format!("{} has heads that this model's keys do not suit", n("self_attn"))));
            }
            let [inner, _] = t.shape(&n("mlp.gate_proj.weight"))?;
            layers.push(Layer {
                norm: norm("input")?,
                q: weight(&n("self_attn.q_proj"), heads, d, RANKS[1])?,
                q_norm: t.floats(&n("self_attn.q_norm.weight"), [1, hd])?,
                out: weight(&n("self_attn.o_proj"), d, heads, RANKS[1])?,
                post_attention: norm("post_attention")?,
                ffn_norm: norm("pre_feedforward")?,
                gate: weight(&n("mlp.gate_proj"), inner, d, RANKS[1])?,
                up: weight(&n("mlp.up_proj"), inner, d, RANKS[1])?,
                down: weight(&n("mlp.down_proj"), d, inner, RANKS[1])?,
                post_ffw: norm("post_feedforward")?,
                scale: t.floats(&n("layer_scalar"), [1, 1])?[0],
            });
        }
        Ok(Drafter {
            pre: weight("pre_projection", d, 2 * c.hidden, RANKS[0])?,
            layers,
            norm: t.floats("model.norm.weight", [1, d])?,
            post: weight("post_projection", c.hidden, d, RANKS[1])?,
            groups: weight("masked_embedding.centroids", groups, d, 0)?,
            embed: t.weight("model.embed_tokens.weight", [c.vocab, d], &[], |id| place[id])?,
            tokens,
            sure,
        })
    }

    /// The tokens that likely follow `last`: `copy`, which followed the same words before, if it guesses
    /// so too; otherwise its own guesses, up to `most`, and none that is not sure enough. Gemma, `g`,
    /// holds the `pos` tokens before `last`, and `h` is the state that gave it. `embed` and `output` are
    /// for Gemma's embedding, and the conversation is kept in `T`. By a team of the pool's threads, as
    /// `Gemma::few`: what each member does on its own is little, and gives them all the same.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn guess<T: Store>(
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
        let heads = self.layers.iter().map(|l| l.q.rows / l.q_norm.len()).max().unwrap_or(0);
        let slots = [Slots::new(widest), Slots::new(widest)];
        let attention = Attention::<T>::new(1, heads, pos);
        let mut done = team(|m| {
            let t = Turns { m, slots: &slots, turn: Cell::new(0), attention: &attention };
            let (mut h, mut last, mut sure, mut ids) = (h.to_vec(), last, 1.0, Vec::new());
            // of its guesses, those that it is sure of; and of the copy's, those to compare
            let (mut enough, same) = (self.sure.len().min(most), SAME.min(copy.len()));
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
                if ids.len() < enough && (sure < self.sure[ids.len()] || sure.is_nan()) {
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
struct Turns<'a, T: Store> {
    m: &'a Member<'a>,
    slots: &'a [Slots; 2],
    turn: Cell<usize>,
    attention: &'a Attention<T>,
}

impl<T: Store> Turns<'_, T> {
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
    fn run<T: Store>(&self, t: &Turns<T>, c: &Config, g: &Gemma, x: &mut [f32], pos: usize, angles: &[Vec<(f32, f32)>; 2]) {
        let shape = c.gemma.as_ref().expect("a Gemma");
        let (hd, local) = (self.q_norm.len(), self.q_norm.len() == shape.head_dim_local);
        let mut q = t.mul(&normed(x, &self.norm, EPS), &[&self.q]);
        for h in q.chunks_exact_mut(hd) {
            k::rms_norm(h, &self.q_norm, EPS);
            k::rope(h, &angles[local as usize]);
        }
        // those of the last layer of its kind that keeps them
        let l = shape.own_kv - if local { 2 } else { 1 };
        let (src, [keys, values], share) = (&g.layers[l], widths::<T>(c, l), q.len() / c.kv_heads);
        let from = if local { (pos + 1).saturating_sub(shape.window) } else { 0 };
        let a = t.whole(q.len(), |into| {
            let ask = |h: usize, to: &mut [f32]| to.copy_from_slice(&q[h * share..][..share]);
            let view = |of_keys: bool, part, t| {
                let (bufs, kv) = if of_keys { (&src.keys, keys) } else { (&src.values, values) };
                head(bufs, g.ring, local, kv, part, t)
            };
            let shape = [c.kv_heads, share / hd, hd];
            t.attention.run(t.m, shape, std::slice::from_ref(&(from..pos)), &mut Vec::new(), ask, view, |at, y| into.put(at, y));
        });
        add(x, &normed(&t.mul(&a, &[&self.out]), &self.post_attention, EPS));

        let mut inner = t.mul(&normed(x, &self.ffn_norm, EPS), &[&self.gate, &self.up]);
        let (gate, up) = inner.split_at_mut(self.gate.rows);
        k::gelu_mul(gate, up);
        add(x, &normed(&t.mul(gate, &[&self.down]), &self.post_ffw, EPS));
        x.iter_mut().for_each(|v| *v *= self.scale);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each row of a matrix, plus its value of each column by the row of that product.
    #[test]
    fn products_are_added() {
        let dir = std::env::temp_dir().join(format!("phoenix-{}-products", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (rows, cols) = (3, 32);
        let values: Vec<f32> = (0..rows * cols).map(|i| (i * 37 % 64) as f32 / 32.0 - 1.0).collect();
        let header = r#"{"m":{"dtype":"F32","shape":[3,32],"data_offsets":[0,384]}}"#;
        let bytes =
            [&(header.len() as u64).to_le_bytes(), header.as_bytes(), &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()];
        std::fs::write(dir.join("m"), bytes.concat()).unwrap();
        let products = [(0.25, [1, -2, 0], 3i8), (0.5, [0, 1, -1], -1)];
        let more: Vec<u8> = products
            .iter()
            .flat_map(|(scale, column, first): &(f32, [i8; 3], i8)| {
                let row = (0..cols as i8).map(|i| first + i % 2);
                scale.to_le_bytes().into_iter().chain(column.iter().copied().chain(row).map(|v| v as u8)).collect::<Vec<_>>()
            })
            .collect();
        let w = Tensors::open(dir.join("m")).unwrap().weight("m", [rows, cols], &more, |r| 2 - r).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        for r in 0..rows {
            let mut got = vec![0.0; cols];
            k::dequantize(Kind::Q8_0, &w.data()[(2 - r) * 34..][..34], &mut got).unwrap();
            for (i, got) in got.into_iter().enumerate() {
                let more: f32 = products.iter().map(|(scale, column, first)| scale * column[r] as f32 * (first + i as i8 % 2) as f32).sum();
                let want = values[r * cols + i] + more;
                assert!((got - want).abs() < 0.02, "row {r}, column {i}: {got} for {want}");
            }
        }
    }

    /// Only Google's drafter gets them, and only with its mobile Gemma.
    #[test]
    fn the_others_stay_as_they_are() {
        let row = [&GOOGLES[..], &[0.5; 4]].concat();
        assert_eq!(fitted(Kind::Q2F, &row), (MOBILE, MOBILE_SURE));
        assert_eq!(fitted(Kind::Q6K, &row), (&[][..], SURE));
        assert_eq!(fitted(Kind::Q2F, &row[1..]), (&[][..], SURE));
    }

    /// Those for the mobile version are of the shapes of Google's drafter.
    #[test]
    fn the_mobile_ones_are_whole() {
        let layer = |heads| [(heads, 256), (256, heads), (2048, 256), (2048, 256), (256, 2048)];
        let others = [1024, 1024, 1024, 2048].into_iter().flat_map(layer).chain([(2560, 256)]);
        let bytes = RANKS[0] * (4 + 256 + 5120) + others.map(|(rows, cols)| RANKS[1] * (4 + rows + cols)).sum::<usize>();
        assert_eq!(MOBILE.len(), bytes);
    }
}
