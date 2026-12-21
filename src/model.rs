//! Qwen3 mixture-of-experts: the dense weights and the conversation in memory, the experts
//! through the cache.

use crate::cache::{self, Cache};
use crate::gguf::{Config, ExpertSlot, Gguf, Kind};
use crate::kernels::{self as k, Activations};
use crate::reader::{self, Reader};
use crate::sys::{self, AlignedBuf};
use crate::{Error, Result};
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Positions the conversation's memory grows by.
const KV_STEP: usize = 256;
/// Prompt tokens computed at once. A longer chunk reads each expert fewer times and needs
/// about 70 KB more a token.
const CHUNK: usize = 1024;
/// Code, tokenizer and the buffers of a chunk.
const SCRATCH: u64 = 270 << 20;
/// Two fill the M1's disk. With more, what was guessed wrong slows what is needed.
pub(crate) const READ_THREADS: usize = 2;

/// The memory that the system keeps for itself, unless told otherwise.
pub const SYSTEM: u64 = 1_200_000_000;

struct Weight {
    kind: Kind,
    rows: usize,
    buf: AlignedBuf,
    at: usize,
    bytes: usize,
}

impl Weight {
    fn data(&self) -> &[u8] {
        &self.buf[self.at..][..self.bytes]
    }
    /// y = x . self, for every row of x
    fn mul(&self, a: &Activations) -> Vec<f32> {
        let mut y = vec![0.0; a.rows() * self.rows];
        k::matmul(&mut y, a, self.data(), self.kind);
        y
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    q: Weight,
    k: Weight,
    v: Weight,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Weight,
    ffn_norm: Vec<f32>,
    router: Vec<f32>,
    /// Blocks of KV_STEP positions of keys, and of values: f16 [position][kv head][head_dim]
    keys: Vec<AlignedBuf>,
    values: Vec<AlignedBuf>,
}

pub struct Model {
    gguf: Arc<Gguf>,
    c: Config,
    embed: Weight,
    norm: Vec<f32>,
    /// None: the embedding's weights
    output: Option<Weight>,
    layers: Vec<Layer>,
    cache: Cache,
    /// Memory for the conversation and the experts.
    budget: u64,
    context: usize,
    chunk: usize,
    pool: Arc<rayon::ThreadPool>,
}

/// What a run may use. `ram` is for the whole process.
pub struct Options {
    pub ram: u64,
    pub context: usize,
    pub chunk: usize,
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        // what a 4 GB machine can spare its engine; a bigger one has more to give
        let ram = sys::physical_memory().saturating_sub(SYSTEM).min(sys::available_memory());
        Options { ram, context: 4096, chunk: CHUNK, threads: sys::fast_cores() }
    }
}

struct Loader<'a> {
    gguf: &'a Gguf,
    file: File,
}

impl Loader<'_> {
    fn weight(&self, name: &str, rows: usize, cols: usize) -> Result<Weight> {
        let t = self.gguf.tensor(name)?;
        if (t.rows, t.cols) != (rows, cols) {
            return Err(Error::Format(format!("{name} is {} x {}, not {rows} x {cols}", t.rows, t.cols)));
        }
        if t.kind == Kind::F32 {
            return Err(Error::Unsupported(format!("{name}: F32 is not supported here")));
        }
        self.load(t.kind, rows, t.offset, t.bytes)
    }
    fn load(&self, kind: Kind, rows: usize, offset: u64, bytes: usize) -> Result<Weight> {
        let start = offset / crate::gguf::ALIGN * crate::gguf::ALIGN;
        let at = (offset - start) as usize;
        let size = (at + bytes).next_multiple_of(crate::gguf::ALIGN as usize);
        let mut buf = AlignedBuf::new(size).map_err(|e| Error::OutOfMemory(e.to_string()))?;
        reader::read(&self.file, start, &mut buf, at + bytes)?;
        Ok(Weight { kind, rows, buf, at, bytes })
    }
    fn floats(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let t = self.gguf.tensor(name)?;
        if (t.rows, t.cols, t.kind) != (rows, cols, Kind::F32) {
            return Err(Error::Format(format!("{name} is not {rows} x {cols} F32")));
        }
        let mut v = vec![0.0; rows * cols];
        k::dequantize(Kind::F32, self.load(t.kind, rows, t.offset, t.bytes)?.data(), &mut v)?;
        Ok(v)
    }
}

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

impl Model {
    /// The memory below which the model does not run.
    pub fn least(gguf: &Gguf, context: usize) -> u64 {
        let c = gguf.config();
        dense_bytes(gguf) + SCRATCH + kv_bytes(c, context.clamp(1, c.context)) + (c.top_k * c.layers * gguf.slot_bytes()) as u64
    }

    /// The experts a layer that fit with the whole context, so that a long conversation cannot run
    /// out later; or why the model does not fit.
    pub fn plan(gguf: &Gguf, o: &Options) -> Result<usize> {
        let c = gguf.config();
        let context = o.context.clamp(1, c.context);
        let slots = room(gguf, o.ram, context);
        if slots < c.top_k {
            let need = Model::least(gguf, context);
            return Err(Error::OutOfMemory(format!(
                "this model needs {:.2} GB with a context of {context} tokens, and may use {:.2}. --ram gives it more",
                gb(need),
                gb(o.ram)
            )));
        }
        Ok(slots.min(c.experts))
    }

    pub fn load(dir: &Path, o: &Options) -> Result<Model> {
        let gguf = Arc::new(Gguf::open(dir)?);
        let c = gguf.config().clone();
        let (d, heads, kv) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let context = o.context.clamp(1, c.context);

        Model::plan(&gguf, o)?;
        let dense = dense_bytes(&gguf);
        let l = Loader { gguf: &gguf, file: sys::open_direct(gguf.path())? };
        let layers = (0..c.layers)
            .map(|i| {
                let n = |s: &str| format!("blk.{i}.{s}.weight");
                Ok(Layer {
                    attn_norm: l.floats(&n("attn_norm"), 1, d)?,
                    q: l.weight(&n("attn_q"), heads, d)?,
                    k: l.weight(&n("attn_k"), kv, d)?,
                    v: l.weight(&n("attn_v"), kv, d)?,
                    q_norm: l.floats(&n("attn_q_norm"), 1, c.head_dim)?,
                    k_norm: l.floats(&n("attn_k_norm"), 1, c.head_dim)?,
                    out: l.weight(&n("attn_output"), d, heads)?,
                    ffn_norm: l.floats(&n("ffn_norm"), 1, d)?,
                    router: l.floats(&n("ffn_gate_inp"), c.experts, d)?,
                    keys: Vec::new(),
                    values: Vec::new(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let embed = l.weight("token_embd.weight", c.vocab, d)?;
        let norm = l.floats("output_norm.weight", 1, d)?;
        let output = match gguf.tensor("output.weight") {
            Ok(_) => Some(l.weight("output.weight", c.vocab, d)?),
            Err(_) => None,
        };
        let budget = o.ram - dense - SCRATCH;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(o.threads).build().map_err(|e| Error::OutOfMemory(e.to_string()))?;
        let cache = Cache::new(gguf.clone(), Reader::new(gguf.path(), READ_THREADS)?, room(&gguf, o.ram, 0).min(c.experts));
        Ok(Model { c, embed, norm, output, layers, cache, budget, context, chunk: o.chunk.max(1), pool: Arc::new(pool), gguf })
    }

    pub fn config(&self) -> &Config {
        &self.c
    }
    pub fn context(&self) -> usize {
        self.context
    }
    pub fn slots(&self) -> usize {
        self.cache.slots()
    }
    pub fn stats(&self) -> cache::Stats {
        self.cache.stats()
    }

    /// The tokens computed at once.
    pub fn chunk(&self) -> usize {
        self.chunk
    }
    /// A moment, for `used_since`.
    pub fn clock(&self) -> u64 {
        self.cache.clock()
    }
    /// Which experts were used after `clock`, a layer after another.
    pub fn used_since(&self, clock: u64) -> Vec<bool> {
        self.every_expert(|l, e| self.cache.used_since(l, e, clock))
    }
    /// Which experts are in memory, a layer after another.
    pub fn held(&self) -> Vec<bool> {
        self.every_expert(|l, e| self.cache.holds(l, e))
    }
    fn every_expert(&self, f: impl Fn(usize, usize) -> bool) -> Vec<bool> {
        (0..self.c.layers * self.c.experts).map(|i| f(i / self.c.experts, i % self.c.experts)).collect()
    }

    /// Continues the conversation's first `pos` tokens with `ids`. The scores of the next token,
    /// or None if `stop` said so; the first `pos` positions are still good then, and after an error.
    pub fn forward(&mut self, ids: &[u32], pos: usize, stop: &mut (dyn FnMut() -> bool + Send)) -> Result<Option<Vec<f32>>> {
        self.compute(ids, pos, self.chunk, 1, stop)
    }

    /// As `forward`, with the scores after every one of `ids`, which are few.
    pub fn forward_each(&mut self, ids: &[u32], pos: usize, stop: &mut (dyn FnMut() -> bool + Send)) -> Result<Option<Vec<f32>>> {
        self.compute(ids, pos, ids.len().max(1), ids.len(), stop)
    }

    fn compute(
        &mut self,
        ids: &[u32],
        pos: usize,
        chunk: usize,
        rows: usize,
        stop: &mut (dyn FnMut() -> bool + Send),
    ) -> Result<Option<Vec<f32>>> {
        if let Some(id) = ids.iter().find(|&&id| id as usize >= self.c.vocab) {
            return Err(Error::Format(format!("token {id} is not in the vocabulary of {}", self.c.vocab)));
        }
        if ids.is_empty() || pos + ids.len() > self.context {
            return Err(Error::Format(format!("{} tokens after {pos} do not fit a context of {}", ids.len(), self.context)));
        }
        self.reserve(pos + ids.len())?;
        self.pool.clone().install(|| {
            let mut last = None;
            for (i, part) in ids.chunks(chunk).enumerate() {
                let Some(x) = self.layers(part, pos + i * chunk, stop)? else { return Ok(None) };
                last = Some(x);
            }
            Ok(last.map(|x| self.logits(x, rows)))
        })
    }

    /// Room for `len` positions and no more: the experts have the rest of the memory.
    fn reserve(&mut self, len: usize) -> Result<()> {
        let (c, steps) = (&self.c, len.div_ceil(KV_STEP));
        let held = self.layers[0].keys.len();
        let slots = self.budget.saturating_sub(kv_bytes(c, len)) as usize / (self.gguf.slot_bytes() * c.layers);
        let slots = slots.clamp(1, c.experts);
        if steps > held && slots != self.cache.slots() {
            self.cache.resize(slots);
        }
        for l in &mut self.layers {
            for b in [&mut l.keys, &mut l.values] {
                b.truncate(steps);
                while b.len() < steps {
                    let buf = AlignedBuf::new(KV_STEP * c.kv_heads * c.head_dim * 2);
                    b.push(buf.map_err(|e| Error::OutOfMemory(format!("the conversation: {e}")))?);
                }
            }
        }
        if steps < held && slots != self.cache.slots() {
            self.cache.resize(slots);
        }
        Ok(())
    }

    /// The scores of the last `rows` of x.
    fn logits(&self, mut x: Vec<f32>, rows: usize) -> Vec<f32> {
        let x = normed(&x.split_off(x.len() - rows * self.c.hidden), &self.norm, self.c.eps);
        let mut a = Activations::default();
        a.set(&x, self.c.hidden);
        self.output.as_ref().unwrap_or(&self.embed).mul(&a)
    }

    /// Every layer over a chunk: the last one's output.
    fn layers(&mut self, ids: &[u32], pos: usize, stop: &mut (dyn FnMut() -> bool + Send)) -> Result<Option<Vec<f32>>> {
        let d = self.c.hidden;
        let mut x = vec![0.0; ids.len() * d];
        let row = self.embed.bytes / self.embed.rows;
        for (x, &id) in x.chunks_exact_mut(d).zip(ids) {
            k::dequantize(self.embed.kind, &self.embed.data()[id as usize * row..][..row], x)?;
        }
        let mut angles = vec![Vec::new(); ids.len()];
        for (s, a) in angles.iter_mut().enumerate() {
            k::rope_angles(pos + s, self.c.head_dim, self.c.theta, a);
        }
        let mut a = Activations::default();
        for l in 0..self.c.layers {
            if stop() {
                return Ok(None);
            }
            a.set(&normed(&x, &self.layers[l].attn_norm, self.c.eps), d);
            add(&mut x, &self.attention(l, &a, pos, &angles));
            let h = normed(&x, &self.layers[l].ffn_norm, self.c.eps);
            a.set(&h, d);
            self.experts(l, &h, &a, &mut x)?;
        }
        Ok(Some(x))
    }

    fn attention(&mut self, l: usize, a: &Activations, pos: usize, angles: &[Vec<(f32, f32)>]) -> Vec<f32> {
        let (c, layer) = (&self.c, &mut self.layers[l]);
        let (hd, rows, kv) = (c.head_dim, a.rows(), c.kv_heads * c.head_dim);
        let heads = |m: &mut [f32], per_row: usize, norm: &[f32]| {
            m.par_chunks_exact_mut(per_row * hd).with_min_len(16).zip(angles).for_each(|(m, angles)| {
                for h in m.chunks_exact_mut(hd) {
                    k::rms_norm(h, norm, c.eps);
                    k::rope(h, angles);
                }
            })
        };
        let (mut q, mut key, value) = (layer.q.mul(a), layer.k.mul(a), layer.v.mul(a));
        heads(&mut q, c.heads, &layer.q_norm);
        heads(&mut key, c.kv_heads, &layer.k_norm);
        for s in 0..rows {
            let (b, at) = ((pos + s) / KV_STEP, (pos + s) % KV_STEP * kv);
            layer.keys[b].halves_mut()[at..][..kv].convert_from_f32_slice(&key[s * kv..][..kv]);
            layer.values[b].halves_mut()[at..][..kv].convert_from_f32_slice(&value[s * kv..][..kv]);
        }
        // the conversation so far as floats, a head's positions together
        let len = pos + rows;
        let history = |blocks: &[AlignedBuf]| {
            let mut f = vec![0.0; len * kv];
            f.par_chunks_exact_mut(len * hd).enumerate().for_each(|(h, f)| {
                for (t, f) in f.chunks_exact_mut(hd).enumerate() {
                    blocks[t / KV_STEP].halves()[t % KV_STEP * kv + h * hd..][..hd].convert_to_f32_slice(f);
                }
            });
            f
        };
        let (keys, values) = rayon::join(|| history(&layer.keys), || history(&layer.values));
        let mut out = vec![0.0; q.len()];
        let (share, scale) = (c.heads / c.kv_heads, 1.0 / (hd as f32).sqrt());
        out.par_chunks_exact_mut(share * hd).zip(q.par_chunks_exact(share * hd)).enumerate().for_each(|(i, (out, q))| {
            let (s, h) = (i / c.kv_heads, i % c.kv_heads);
            let seen = (pos + s + 1) * hd;
            let (ks, vs) = (&keys[h * len * hd..][..seen], &values[h * len * hd..][..seen]);
            out.par_chunks_mut(4 * hd).zip(q.par_chunks(4 * hd)).for_each(|(out, q)| k::attend(out, q, ks, vs, hd, scale));
        });
        let mut o = Activations::default();
        o.set(&out, c.heads * hd);
        layer.out.mul(&o)
    }

    /// The experts that layer `l` will likely choose, judged by the state `x` before the layer
    /// under it is done. Each layer adds little: four in five of the reads this starts are right.
    fn guess(&self, l: usize, x: &[f32]) -> Option<(usize, Vec<usize>)> {
        let (c, layer) = (&self.c, self.layers.get(l)?);
        // a prompt uses most experts, and its time goes in computing
        if x.len() > 8 * self.c.hidden {
            return None;
        }
        let h = normed(x, &layer.ffn_norm, self.c.eps);
        let tops: Vec<_> = h.par_chunks_exact(c.hidden).map(|h| route(h, &layer.router, c)).collect();
        // the surest of every row first
        let mut ids = Vec::new();
        for rank in 0..self.c.top_k {
            for top in &tops {
                if !ids.contains(&top[rank].0) {
                    ids.push(top[rank].0);
                }
            }
        }
        Some((l, ids))
    }

    /// x += the experts' outputs for `h`, which `a` holds too.
    fn experts(&mut self, l: usize, h: &[f32], a: &Activations, x: &mut [f32]) -> Result<()> {
        let (c, router) = (&self.c, &self.layers[l].router);
        let d = c.hidden;
        let routes: Vec<Vec<(usize, f32)>> = h.par_chunks_exact(d).with_min_len(4).map(|h| route(h, router, c)).collect();
        // expert -> the rows that chose it, and its weight in each
        let mut rows = vec![(Vec::new(), Vec::new()); c.experts];
        for (s, r) in routes.iter().enumerate() {
            for &(e, w) in r {
                rows[e].0.push(s as u32);
                rows[e].1.push(w);
            }
        }
        let ids: Vec<usize> = (0..c.experts).filter(|&e| !rows[e].0.is_empty()).collect();
        let slot = self.gguf.expert(l, 0);
        // added in the experts' order, whatever order the disk gives them in: floats care
        let (mut outs, mut next) = (vec![None; ids.len()], 0);
        let guess = self.guess(l + 1, x);
        self.cache.run(l, &ids, guess.as_ref().map(|(l, ids)| (*l, &ids[..])), |batch| {
            let done: Vec<(usize, Vec<f32>)> = batch.par_iter().map(|&(i, w)| (i, expert(w, &slot, a, &rows[ids[i]].0, c))).collect();
            for (i, y) in done {
                outs[i] = Some(y);
            }
            while let Some(y) = outs.get_mut(next).and_then(Option::take) {
                let (rows, weights) = &rows[ids[next]];
                for ((&s, w), y) in rows.iter().zip(weights).zip(y.chunks_exact(d)) {
                    for (x, y) in x[s as usize * d..][..d].iter_mut().zip(y) {
                        *x += w * y;
                    }
                }
                next += 1;
            }
        })
    }
}

/// down(silu(gate(x)) * up(x)), for the chosen rows of `a`.
fn expert(w: &[u8], slot: &ExpertSlot, a: &Activations, rows: &[u32], c: &Config) -> Vec<f32> {
    let (gate, rest) = w.split_at(slot.parts[0]);
    let (up, down) = rest.split_at(slot.parts[1]);
    let mut some = Activations::default();
    let a = if rows.len() == a.rows() {
        a
    } else {
        some.gather(a, rows);
        &some
    };
    let n = rows.len();
    let (mut g, mut u) = (vec![0.0; n * c.inter], vec![0.0; n * c.inter]);
    rayon::join(|| k::matmul(&mut g, a, gate, slot.kinds[0]), || k::matmul(&mut u, a, up, slot.kinds[1]));
    k::silu_mul(&mut g, &u);
    let mut h = Activations::default();
    h.set(&g, c.inter);
    let mut y = vec![0.0; n * c.hidden];
    k::matmul(&mut y, &h, &down[..slot.parts[2]], slot.kinds[2]);
    y
}

/// The top experts of a row and their weights, which add up to 1.
fn route(h: &[f32], router: &[f32], c: &Config) -> Vec<(usize, f32)> {
    let mut p: Vec<f32> = router.chunks_exact(c.hidden).map(|w| k::dot(h, w)).collect();
    k::softmax(&mut p);
    let mut top: Vec<usize> = (0..c.experts).collect();
    // the lower id first among equals, as colibri
    top.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    top.truncate(c.top_k);
    let sum: f32 = top.iter().map(|&e| p[e]).sum();
    top.into_iter().map(|e| (e, p[e] / sum)).collect()
}

fn normed(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut h = x.to_vec();
    h.par_chunks_exact_mut(w.len()).with_min_len(8).for_each(|h| k::rms_norm(h, w, eps));
    h
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

/// The experts a layer that fit in `ram` beside a conversation of `len` tokens.
fn room(g: &Gguf, ram: u64, len: usize) -> usize {
    let c = g.config();
    (ram.saturating_sub(dense_bytes(g) + SCRATCH + kv_bytes(c, len)) / (g.slot_bytes() * c.layers) as u64) as usize
}

/// Keys and values of `len` positions, in whole steps.
fn kv_bytes(c: &Config, len: usize) -> u64 {
    (len.next_multiple_of(KV_STEP) * c.layers * c.kv_heads * c.head_dim * 4) as u64
}

fn dense_bytes(g: &Gguf) -> u64 {
    let page = crate::gguf::ALIGN as usize;
    g.tensors().map(|t| (t.bytes + page).next_multiple_of(page) as u64).sum()
}
