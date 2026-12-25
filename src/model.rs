//! The models: the dense weights and the conversation in memory, the experts through the cache.

use crate::cache::{self, Cache};
use crate::delta::{self, Gates, State};
use crate::gemma::{self, Gemma};
use crate::gguf::{ALIGN, Config, ExpertSlot, Gguf, Kind, Tensor};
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
pub(crate) const KV_STEP: usize = 256;
/// Prompt tokens computed at once. A longer chunk reads each expert fewer times, and needs about
/// 100 bytes more a token for each value of the hidden state: see `scratch`.
const CHUNK: usize = 1024;
/// Two fill the M1's disk. With more, what was guessed wrong slows what is needed.
pub(crate) const READ_THREADS: usize = 2;

/// The memory that the system keeps for itself, unless told otherwise.
pub const SYSTEM: u64 = 1_200_000_000;

pub(crate) struct Weight {
    pub(crate) kind: Kind,
    pub(crate) rows: usize,
    buf: AlignedBuf,
    at: usize,
    bytes: usize,
    /// Reordered eight rows at a time for the kernels (`kernels::eights`).
    eights: bool,
}

impl Weight {
    /// `bytes` of the file at `offset`, read in whole blocks as direct reads want them.
    fn read(file: &File, kind: Kind, rows: usize, offset: u64, bytes: usize) -> Result<Weight> {
        let start = offset / ALIGN * ALIGN;
        let at = (offset - start) as usize;
        let size = (at + bytes).next_multiple_of(ALIGN as usize);
        let mut buf = AlignedBuf::new(size).map_err(|e| Error::OutOfMemory(e.to_string()))?;
        reader::read(file, start, &mut buf, at + bytes)?;
        Ok(Weight { kind, rows, buf, at, bytes, eights: false })
    }
    pub(crate) fn data(&self) -> &[u8] {
        &self.buf[self.at..][..self.bytes]
    }
    /// Reordered as the kernels take it, where they do: in place, in no more memory.
    fn reordered(mut self) -> Weight {
        let (at, bytes) = (self.at, self.bytes);
        self.eights = k::eights(self.kind, &mut self.buf[at..][..bytes], self.rows);
        self
    }
    /// F32 rows whose values are all BF16 ones, as BF16: the same values, so the same products, in
    /// half the memory and half the bytes read for each. Gemma's are so, from weights trained in
    /// BF16.
    fn narrowed(self) -> Result<Weight> {
        if self.kind != Kind::F32 || self.data().chunks_exact(4).any(|b| b[0] != 0 || b[1] != 0) {
            return Ok(self);
        }
        let bytes = self.bytes / 2;
        let mut buf = AlignedBuf::new(bytes).map_err(|e| Error::OutOfMemory(e.to_string()))?;
        buf.chunks_exact_mut(2).zip(self.data().chunks_exact(4)).for_each(|(h, f)| h.copy_from_slice(&f[2..]));
        Ok(Weight { kind: Kind::Bf16, rows: self.rows, buf, at: 0, bytes, eights: false })
    }
    /// y = x . self, for every row of x
    fn mul(&self, a: &Activations) -> Vec<f32> {
        let mut y = vec![0.0; a.rows() * self.rows];
        self.matmul(&mut y, a);
        y
    }
    /// y[s][r] = row r . activation row s
    pub(crate) fn matmul(&self, y: &mut [f32], a: &Activations) {
        match self.eights {
            true => k::matmul_eights(y, a, self.data(), self.kind),
            false => k::matmul(y, a, self.data(), self.kind),
        }
    }
    /// y[r] = row `first + r` . activation row 0, for as many rows as y holds, on this thread.
    pub(crate) fn rows(&self, y: &mut [f32], a: &Activations, first: usize) {
        match self.eights {
            true => k::rows_eights(y, a, 0..1, self.data(), self.kind, first),
            false => k::rows(y, a, 0..1, self.data(), self.kind, first),
        }
    }
    /// `matmul` of one activation row, and `then` of each part of the outputs, with the row of the
    /// first, as soon as it is made and on the same thread: what follows takes no pass of its own.
    pub(crate) fn matvec_then(&self, y: &mut [f32], a: &Activations, then: impl Fn(usize, &mut [f32]) + Sync) {
        assert_eq!((a.rows(), y.len()), (1, self.rows));
        y.par_chunks_mut(k::GRAIN).enumerate().for_each(|(i, y)| {
            self.rows(y, a, i * k::GRAIN);
            then(i * k::GRAIN, y);
        });
    }
    /// Row `r` as it is in the file, in `buf` if it has to be put back together.
    fn row<'a>(&'a self, r: usize, buf: &'a mut Vec<u8>) -> &'a [u8] {
        let row = self.bytes / self.rows;
        if !self.eights {
            return &self.data()[r * row..][..row];
        }
        buf.resize(row, 0);
        k::eight_row(self.kind, self.data(), self.rows, r, buf);
        buf
    }
}

struct Attention {
    /// With a gate after each head's query where the family has them.
    q: Weight,
    k: Weight,
    v: Weight,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Weight,
    /// Blocks of KV_STEP positions of keys, and of values: f16 [position][kv head][head_dim]
    keys: Vec<AlignedBuf>,
    values: Vec<AlignedBuf>,
}

struct DeltaNet {
    qkv: Weight,
    z: Weight,
    out: Weight,
    gates: Gates,
    state: State,
}

enum Mixer {
    Attention(Attention),
    Delta(DeltaNet),
}

/// down(silu(gate(x)) * up(x))
struct Mlp {
    gate: Weight,
    up: Weight,
    down: Weight,
    /// How much of it a row takes, if the family says: sigmoid(row . share)
    share: Option<Vec<f32>>,
}

struct Layer {
    norm: Vec<f32>,
    mixer: Mixer,
    ffn_norm: Vec<f32>,
    /// Which experts a row goes to. Empty without them.
    router: Vec<f32>,
    mlp: Option<Mlp>,
}

/// Where the DeltaNet layers' memories are. They cannot go back, so a copy is kept.
#[derive(Default)]
struct Memory {
    /// None: halfway through a step, or never filled.
    at: Option<usize>,
    kept: Option<(usize, Vec<State>)>,
}

/// Where the embedding's rows are.
pub(crate) enum Embedding {
    /// In the output's weights, which the model ties to them.
    Output,
    /// In the file: a token needs one row, and those of a large vocabulary take hundreds of MB.
    File { file: File, kind: Kind, offset: u64, row: usize },
}

impl Embedding {
    /// The rows of `ids` as floats, a row of `x` each. `output` holds them if the model ties them.
    pub(crate) fn rows(&self, output: &Weight, ids: &[u32], x: &mut [f32]) -> Result<()> {
        let d = x.len() / ids.len().max(1);
        match self {
            Embedding::Output => {
                let mut buf = Vec::new();
                for (x, &id) in x.chunks_exact_mut(d).zip(ids) {
                    k::dequantize(output.kind, output.row(id as usize, &mut buf), x)?;
                }
                Ok(())
            }
            Embedding::File { file, kind, offset, row } => x.par_chunks_exact_mut(d).zip(ids).try_for_each(|(x, &id)| {
                let w = Weight::read(file, *kind, 1, offset + id as u64 * *row as u64, *row)?;
                k::dequantize(*kind, w.data(), x)
            }),
        }
    }
}

pub struct Model {
    gguf: Arc<Gguf>,
    c: Config,
    embed: Embedding,
    norm: Vec<f32>,
    /// The embedding's weights where the model ties them.
    output: Weight,
    layers: Vec<Layer>,
    memory: Memory,
    /// None without experts.
    cache: Option<Cache>,
    /// Gemma's layers, instead of `layers`.
    gemma: Option<Gemma>,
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

pub(crate) struct Loader<'a> {
    pub(crate) gguf: &'a Gguf,
    file: File,
}

impl Loader<'_> {
    pub(crate) fn tensor(&self, name: &str, rows: usize, cols: usize) -> Result<&Tensor> {
        let t = self.gguf.tensor(name)?;
        if (t.rows, t.cols) != (rows, cols) {
            return Err(Error::Format(format!("{name} is {} x {}, not {rows} x {cols}", t.rows, t.cols)));
        }
        Ok(t)
    }
    pub(crate) fn weight(&self, name: &str, rows: usize, cols: usize) -> Result<Weight> {
        let t = self.tensor(name, rows, cols)?;
        Weight::read(&self.file, t.kind, rows, t.offset, t.bytes)?.reordered().narrowed()
    }
    /// A matrix left in the file, whose rows are read when they are needed.
    pub(crate) fn in_file(&self, name: &str, rows: usize, cols: usize) -> Result<Embedding> {
        let t = self.tensor(name, rows, cols)?;
        Ok(Embedding::File { file: self.file.try_clone()?, kind: t.kind, offset: t.offset, row: t.bytes / rows })
    }
    pub(crate) fn floats(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let t = self.gguf.tensor(name)?;
        // of one row, or of rows of one: some converters write the dimensions the other way
        if (t.rows, t.cols) != (rows, cols) && (rows.min(cols) > 1 || t.rows * t.cols != rows * cols) {
            return Err(Error::Format(format!("{name} is {} x {}, not {rows} x {cols}", t.rows, t.cols)));
        }
        let mut v = vec![0.0; rows * cols];
        let (w, bytes) = (Weight::read(&self.file, t.kind, rows, t.offset, t.bytes)?, t.bytes / t.rows);
        for (v, w) in v.chunks_exact_mut(t.cols).zip(w.data().chunks_exact(bytes)) {
            k::dequantize(t.kind, w, v)?;
        }
        Ok(v)
    }
}

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

impl Model {
    /// The memory below which the model does not run.
    pub fn least(gguf: &Gguf, context: usize, chunk: usize) -> u64 {
        let c = gguf.config();
        let conversation = conversation_bytes(c, context.clamp(1, c.context), chunk);
        dense_bytes(gguf) + scratch(c, chunk) + conversation + c.top_k as u64 * expert_a_layer(gguf)
    }

    /// The experts a layer that fit with the whole context, so that a long conversation cannot run
    /// out later; or why the model does not fit.
    pub fn plan(gguf: &Gguf, o: &Options) -> Result<usize> {
        let c = gguf.config();
        let context = o.context.clamp(1, c.context);
        let (slots, need) = (room(gguf, o.ram, context, o.chunk), Model::least(gguf, context, o.chunk));
        if need > o.ram {
            return Err(Error::OutOfMemory(format!(
                "this model needs {:.2} GB with a context of {context} tokens, and may use {:.2}. --ram gives it more",
                gb(need),
                gb(o.ram)
            )));
        }
        Ok(slots.min(c.experts))
    }

    fn layer(l: &Loader, c: &Config, i: usize) -> Result<Layer> {
        let (d, heads, kv) = (c.hidden, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let n = |s: &str| format!("blk.{i}.{s}.weight");
        let mixer = match &c.delta {
            Some(s) if !c.attends(i) => {
                let (inner, channels) = (s.value_heads * s.value_dim, s.channels());
                let bias = [n("ssm_dt").replace(".weight", ".bias"), format!("blk.{i}.ssm_dt")];
                let bias = if l.gguf.tensor(&bias[0]).is_ok() { &bias[0] } else { &bias[1] };
                let mut taps = vec![0.0; s.conv * channels];
                k::transpose(&mut taps, &l.floats(&n("ssm_conv1d"), channels, s.conv)?, s.conv);
                let gates = Gates {
                    beta: l.floats(&n("ssm_beta"), s.value_heads, d)?,
                    alpha: l.floats(&n("ssm_alpha"), s.value_heads, d)?,
                    decay: l.floats(&format!("blk.{i}.ssm_a"), 1, s.value_heads)?,
                    bias: l.floats(bias, 1, s.value_heads)?,
                    norm: l.floats(&n("ssm_norm"), 1, s.value_dim)?,
                    taps,
                };
                Mixer::Delta(DeltaNet {
                    qkv: l.weight(&n("attn_qkv"), channels, d)?,
                    z: l.weight(&n("attn_gate"), inner, d)?,
                    out: l.weight(&n("ssm_out"), d, inner)?,
                    gates,
                    state: State::new(s),
                })
            }
            _ => Mixer::Attention(Attention {
                q: l.weight(&n("attn_q"), if c.arch.has_delta() { 2 * heads } else { heads }, d)?,
                k: l.weight(&n("attn_k"), kv, d)?,
                v: l.weight(&n("attn_v"), kv, d)?,
                q_norm: l.floats(&n("attn_q_norm"), 1, c.head_dim)?,
                k_norm: l.floats(&n("attn_k_norm"), 1, c.head_dim)?,
                out: l.weight(&n("attn_output"), d, heads)?,
                keys: Vec::new(),
                values: Vec::new(),
            }),
        };
        let experts = c.experts > 0;
        let part = |p: &str, rows, cols| l.weight(&n(&format!("ffn_{p}{}", if experts { "_shexp" } else { "" })), rows, cols);
        let mlp = match c.shared {
            0 => None,
            w => Some(Mlp {
                gate: part("gate", w, d)?,
                up: part("up", w, d)?,
                down: part("down", d, w)?,
                share: if experts { Some(l.floats(&n("ffn_gate_inp_shexp"), 1, d)?) } else { None },
            }),
        };
        Ok(Layer {
            norm: l.floats(&n("attn_norm"), 1, d)?,
            mixer,
            ffn_norm: l.floats(&n(if c.arch.has_delta() { "post_attention_norm" } else { "ffn_norm" }), 1, d)?,
            router: if experts { l.floats(&n("ffn_gate_inp"), c.experts, d)? } else { Vec::new() },
            mlp,
        })
    }

    pub fn load(dir: &Path, o: &Options) -> Result<Model> {
        let gguf = Arc::new(Gguf::open(dir)?);
        let c = gguf.config().clone();
        let (d, context) = (c.hidden, o.context.clamp(1, c.context));
        Model::plan(&gguf, o)?;
        let dense = dense_bytes(&gguf);
        let l = Loader { gguf: &gguf, file: sys::open_direct(gguf.path())? };
        let (layers, gemma) = match c.gemma {
            Some(_) => (Vec::new(), Some(Gemma::load(&l, &c, o.chunk)?)),
            None => ((0..c.layers).map(|i| Model::layer(&l, &c, i)).collect::<Result<Vec<_>>>()?, None),
        };
        let (output, embed) = match gguf.tensor("output.weight") {
            Ok(_) => (l.weight("output.weight", c.vocab, d)?, l.in_file("token_embd.weight", c.vocab, d)?),
            Err(_) => (l.weight("token_embd.weight", c.vocab, d)?, Embedding::Output),
        };
        let norm = l.floats("output_norm.weight", 1, d)?;
        let budget = o.ram - dense - scratch(&c, o.chunk);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(o.threads).build().map_err(|e| Error::OutOfMemory(e.to_string()))?;
        let cache = match c.experts {
            0 => None,
            n => Some(Cache::new(gguf.clone(), Reader::new(gguf.path(), READ_THREADS)?, room(&gguf, o.ram, 0, o.chunk).min(n))),
        };
        let memory = Memory::default();
        let chunk = o.chunk.max(1);
        Ok(Model { c, embed, norm, output, layers, memory, cache, gemma, budget, context, chunk, pool: Arc::new(pool), gguf })
    }

    pub fn config(&self) -> &Config {
        &self.c
    }
    pub fn context(&self) -> usize {
        self.context
    }
    pub fn slots(&self) -> usize {
        self.cache.as_ref().map_or(0, Cache::slots)
    }
    pub fn stats(&self) -> cache::Stats {
        self.cache.as_ref().map(Cache::stats).unwrap_or_default()
    }

    /// The tokens computed at once.
    pub fn chunk(&self) -> usize {
        self.chunk
    }
    /// A moment, for `used_since`.
    pub fn clock(&self) -> u64 {
        self.cache.as_ref().map_or(0, Cache::clock)
    }
    /// Which experts were used after `clock`, a layer after another.
    pub fn used_since(&self, clock: u64) -> Vec<bool> {
        self.every_expert(|cache, l, e| cache.used_since(l, e, clock))
    }
    /// Which experts are in memory, a layer after another.
    pub fn held(&self) -> Vec<bool> {
        self.every_expert(|cache, l, e| cache.holds(l, e))
    }
    fn every_expert(&self, f: impl Fn(&Cache, usize, usize) -> bool) -> Vec<bool> {
        let Some(cache) = &self.cache else { return Vec::new() };
        (0..self.c.layers * self.c.experts).map(|i| f(cache, i / self.c.experts, i % self.c.experts)).collect()
    }

    /// Whether what the model holds of a conversation can only grow.
    pub fn one_way(&self) -> bool {
        self.c.delta.is_some()
    }

    fn states(&mut self) -> impl Iterator<Item = &mut State> {
        self.layers.iter_mut().filter_map(|l| match &mut l.mixer {
            Mixer::Delta(d) => Some(&mut d.state),
            _ => None,
        })
    }

    /// Goes back to the first `len` tokens, or to as many of them as it can. How many those are.
    pub fn rewind(&mut self, len: usize) -> usize {
        if let Some(g) = &mut self.gemma {
            let at = g.rewind(&self.c, len);
            self.memory.at = Some(at);
            return at;
        }
        if !self.one_way() || self.memory.at == Some(len) {
            return len;
        }
        if self.memory.kept.as_ref().is_some_and(|k| k.0 > len) {
            self.memory.kept = None;
        }
        let kept = self.memory.kept.take();
        match &kept {
            Some((_, states)) => self.states().zip(states).for_each(|(s, k)| s.clone_from(k)),
            None => self.states().for_each(State::clear),
        }
        let at = kept.as_ref().map_or(0, |k| k.0);
        self.memory = Memory { at: Some(at), kept };
        at
    }

    /// Keeps a copy of what it holds now, for `rewind`.
    pub fn keep(&mut self) {
        if let (Some(g), Some(at)) = (&mut self.gemma, self.memory.at) {
            return g.keep(&self.c, at);
        }
        if let Some(at) = self.memory.at.filter(|_| self.one_way()) {
            let states = self.states().map(|s| s.clone()).collect();
            self.memory.kept = Some((at, states));
        }
    }

    /// Continues the conversation's first `pos` tokens with `ids`. The scores of the next token,
    /// or None if `stop` said so; `rewind` says what is still good then, and after an error.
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
        if self.one_way() && self.memory.at.unwrap_or(0) != pos {
            return Err(Error::Format(format!("the model holds {:?} tokens and is asked to go on after {pos}", self.memory.at)));
        }
        self.reserve(pos + ids.len())?;
        self.memory.at = None;
        let scores = self.pool.clone().install(|| {
            let mut last = None;
            let parts = ids.len().div_ceil(chunk);
            for (i, part) in ids.chunks(chunk).enumerate() {
                let at = pos + i * chunk;
                let x = match self.gemma.is_some() {
                    // the layers that keep no keys compute the rows of the scores only
                    true => self.gemma_part(part, at, if i + 1 == parts { rows } else { 0 }, stop)?,
                    false => self.layers(part, at, stop)?,
                };
                let Some(x) = x else { return Ok(None) };
                last = Some(x);
            }
            Ok(last.map(|x| self.logits(x, rows)))
        });
        if let Ok(Some(_)) = &scores {
            self.memory.at = Some(pos + ids.len());
        }
        scores
    }

    /// Room for `len` positions and no more: the experts have the rest of the memory.
    fn reserve(&mut self, len: usize) -> Result<()> {
        if let Some(g) = &mut self.gemma {
            return g.reserve(&self.c, len);
        }
        let (c, steps) = (&self.c, len.div_ceil(KV_STEP));
        let kv = |l: &Layer| if let Mixer::Attention(a) = &l.mixer { Some(a.keys.len()) } else { None };
        let held = self.layers.iter().find_map(kv).unwrap_or(steps);
        let slots = match c.experts {
            0 => 0,
            n => ((self.budget.saturating_sub(conversation_bytes(c, len, self.chunk)) / expert_a_layer(&self.gguf).max(1)) as usize)
                .clamp(1, n),
        };
        let mut cache = self.cache.as_mut().filter(|cache| slots != cache.slots());
        if let Some(cache) = cache.as_mut().filter(|_| steps > held) {
            cache.resize(slots);
        }
        for l in &mut self.layers {
            let Mixer::Attention(l) = &mut l.mixer else { continue };
            for b in [&mut l.keys, &mut l.values] {
                b.truncate(steps);
                while b.len() < steps {
                    let buf = AlignedBuf::new(KV_STEP * c.kv_heads * c.head_dim * 2);
                    b.push(buf.map_err(|e| Error::OutOfMemory(format!("the conversation: {e}")))?);
                }
            }
        }
        if let Some(cache) = cache.filter(|_| steps < held) {
            cache.resize(slots);
        }
        Ok(())
    }

    /// The scores of the last `rows` of x.
    fn logits(&self, mut x: Vec<f32>, rows: usize) -> Vec<f32> {
        let (d, softcap) = (self.c.hidden, self.c.gemma.as_ref().map_or(0.0, |g| g.softcap));
        let x = normed(&x.split_off(x.len() - rows * d), &self.norm, self.c.eps);
        let cap = |s: &mut [f32]| s.iter_mut().for_each(|s| *s = (*s * (1.0 / softcap)).tanh() * softcap);
        let mut scores = match self.gemma.is_some() && self.output.kind.is_float() {
            true => {
                let mut y = vec![0.0; rows * self.output.rows];
                k::matmul_floats(&mut y, &x, d, self.output.data(), self.output.kind);
                y
            }
            false => {
                let mut a = Activations::default();
                a.set(&x, d);
                if rows == 1 && softcap > 0.0 {
                    // one row, as in writing: each part of the scores capped as soon as it is made
                    let mut y = vec![0.0; self.output.rows];
                    self.output.matvec_then(&mut y, &a, |_, y| cap(y));
                    return y;
                }
                self.output.mul(&a)
            }
        };
        if softcap > 0.0 {
            scores.par_chunks_mut(4096).for_each(cap);
        }
        scores
    }

    /// Gemma's layers over a part, as `layers`: the last `outputs` rows.
    fn gemma_part(&mut self, ids: &[u32], pos: usize, outputs: usize, stop: &mut (dyn FnMut() -> bool + Send)) -> Result<Option<Vec<f32>>> {
        let mut x = vec![0.0; ids.len() * self.c.hidden];
        self.embed.rows(&self.output, ids, &mut x)?;
        let Some(g) = &mut self.gemma else { unreachable!("a Gemma") };
        g.run(&self.c, &self.output, ids, x, pos, outputs, stop)
    }

    /// Every layer over a chunk: the last one's output.
    fn layers(&mut self, ids: &[u32], pos: usize, stop: &mut (dyn FnMut() -> bool + Send)) -> Result<Option<Vec<f32>>> {
        let d = self.c.hidden;
        let mut x = vec![0.0; ids.len() * d];
        self.embed.rows(&self.output, ids, &mut x)?;
        let mut angles = vec![Vec::new(); ids.len()];
        for (s, a) in angles.iter_mut().enumerate() {
            k::rope_angles(pos + s, self.c.rotary, self.c.theta, a);
        }
        let mut a = Activations::default();
        for l in 0..self.c.layers {
            if stop() {
                return Ok(None);
            }
            let h = normed(&x, &self.layers[l].norm, self.c.eps);
            a.set(&h, d);
            let y = match self.c.attends(l) {
                true => self.attention(l, &a, pos, &angles),
                false => self.delta(l, &h, &a),
            };
            add(&mut x, &y);
            let h = normed(&x, &self.layers[l].ffn_norm, self.c.eps);
            a.set(&h, d);
            if self.cache.is_some() {
                self.experts(l, &h, &a, &mut x)?;
            }
            if let Some(mlp) = &self.layers[l].mlp {
                mlp.add(&h, &a, &mut x);
            }
        }
        Ok(Some(x))
    }

    fn attention(&mut self, l: usize, a: &Activations, pos: usize, angles: &[Vec<(f32, f32)>]) -> Vec<f32> {
        let (c, Mixer::Attention(layer)) = (&self.c, &mut self.layers[l].mixer) else { unreachable!("layer {l} attends") };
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
        let gates = c.arch.has_delta().then(|| {
            // each head's query, and then its gate
            let half = |skip: usize| q.chunks_exact(hd).skip(skip).step_by(2).flatten().copied().collect::<Vec<f32>>();
            let gates = half(1);
            q = half(0);
            gates
        });
        heads(&mut q, c.heads, &layer.q_norm);
        heads(&mut key, c.kv_heads, &layer.k_norm);
        for s in 0..rows {
            let (b, at) = ((pos + s) / KV_STEP, (pos + s) % KV_STEP * kv);
            layer.keys[b].halves_mut()[at..][..kv].convert_from_f32_slice(&key[s * kv..][..kv]);
            layer.values[b].halves_mut()[at..][..kv].convert_from_f32_slice(&value[s * kv..][..kv]);
        }
        let len = pos + rows;
        let keys: Vec<_> = (0..c.kv_heads).map(|h| past(&layer.keys, h, len, kv, hd)).collect();
        let values: Vec<_> = (0..c.kv_heads).map(|h| past(&layer.values, h, len, kv, hd)).collect();
        let mut out = vec![0.0; q.len()];
        let (share, scale) = (c.heads / c.kv_heads, 1.0 / (hd as f32).sqrt());
        out.par_chunks_exact_mut(share * hd).zip(q.par_chunks_exact(share * hd)).enumerate().for_each(|(i, (out, q))| {
            let (s, h) = (i / c.kv_heads, i % c.kv_heads);
            let (ks, vs) = (&keys[h][..pos + s + 1], &values[h][..pos + s + 1]);
            // reading a prompt, the heads that share keys go together so that each key is loaded once
            // for all of them; a token at a time, fours leave the threads more to share
            let per = if rows > 1 { share } else { 4 };
            out.par_chunks_mut(per * hd).zip(q.par_chunks(per * hd)).for_each(|(out, q)| k::attend(out, q, ks, vs, hd, scale));
        });
        if let Some(gates) = gates {
            out.iter_mut().zip(gates).for_each(|(o, g)| *o *= sigmoid(g));
        }
        let mut o = Activations::default();
        o.set(&out, c.heads * hd);
        layer.out.mul(&o)
    }

    fn delta(&mut self, l: usize, h: &[f32], a: &Activations) -> Vec<f32> {
        let (Some(shape), Mixer::Delta(layer)) = (&self.c.delta, &mut self.layers[l].mixer) else {
            unreachable!("layer {l} does not attend")
        };
        let (qkv, z) = (layer.qkv.mul(a), layer.z.mul(a));
        layer.out.mul(&delta::step(shape, &layer.gates, &mut layer.state, h, &qkv, &z))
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
        let Some(cache) = &mut self.cache else { return Ok(()) };
        cache.run(l, &ids, guess.as_ref().map(|(l, ids)| (*l, &ids[..])), |batch| {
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

/// A head's keys or values so far: a row of halves a position, where the conversation keeps them.
fn past(blocks: &[AlignedBuf], h: usize, len: usize, kv: usize, hd: usize) -> Vec<&[half::f16]> {
    (0..len).map(|t| &blocks[t / KV_STEP].halves()[t % KV_STEP * kv + h * hd..][..hd]).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + k::exp(-x))
}

impl Mlp {
    /// x += its output for `h`, which `a` holds too.
    fn add(&self, h: &[f32], a: &Activations, x: &mut [f32]) {
        let (mut g, u) = rayon::join(|| self.gate.mul(a), || self.up.mul(a));
        k::silu_mul(&mut g, &u);
        let mut inner = Activations::default();
        inner.set(&g, self.gate.rows);
        let y = self.down.mul(&inner);
        let d = self.down.rows;
        for ((x, y), h) in x.chunks_exact_mut(d).zip(y.chunks_exact(d)).zip(h.chunks_exact(d)) {
            let share = self.share.as_ref().map_or(1.0, |s| sigmoid(k::dot(h, s)));
            x.iter_mut().zip(y).for_each(|(x, y)| *x += share * y);
        }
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

pub(crate) fn normed(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut h = x.to_vec();
    h.par_chunks_exact_mut(w.len()).with_min_len(8).for_each(|h| k::rms_norm(h, w, eps));
    h
}

pub(crate) fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

/// The experts a layer that fit in `ram` beside a conversation of `len` tokens, read in chunks.
fn room(g: &Gguf, ram: u64, len: usize, chunk: usize) -> usize {
    let c = g.config();
    let left = ram.saturating_sub(dense_bytes(g) + scratch(c, chunk) + conversation_bytes(c, len, chunk));
    (left / expert_a_layer(g).max(1)) as usize
}

/// What one more expert a layer takes: a slot in each, as big as that layer's experts.
fn expert_a_layer(g: &Gguf) -> u64 {
    (0..g.config().layers).map(|l| g.layer_slot_bytes(l) as u64).sum()
}

/// Keys and values of `len` positions, in whole steps, and the other layers' memories and their copy;
/// for Gemma, of the global layers that keep theirs, and the local layers' rings, which a longer
/// `chunk` makes longer, with a copy of their window.
fn conversation_bytes(c: &Config, len: usize, chunk: usize) -> u64 {
    if let Some(g) = &c.gemma {
        let (len, ring) = (len.next_multiple_of(KV_STEP), gemma::ring(g, chunk) + g.window - 1);
        let kept = |l: usize| if g.local[l] { ring } else { len } * c.kv_heads * c.head_dim_of(l) * 4;
        return (0..g.own_kv).map(kept).sum::<usize>() as u64;
    }
    let kv = (len.next_multiple_of(KV_STEP) * c.attending() * c.kv_heads * c.head_dim * 4) as u64;
    kv + c.delta.as_ref().map_or(0, |d| 2 * State::bytes(d) * (c.layers - c.attending()) as u64)
}

/// What the program holds besides the weights, the conversation and the experts while it reads a
/// prompt `rows` tokens at a time: the tokenizer, with what loading it leaves to the allocator, the
/// server, and a chunk's buffers, with what the allocator keeps of them. Measured on macOS:
/// tokenizers of 145 and 170 MB for Qwen3's 151,936 tokens and Qwen3.6's 248,320, chunks of 1024
/// taking up to 211 MB in both models, whose hidden state is 2048 wide, and some 25 MB more serving.
/// Gemma 4 takes the rows of its FFN, 10240 wide in E4B, a block of them at a time.
// shortcut: fitted to two models of 8 experts a token and to gemma-4-E4B-it; measure again a family of another shape
fn scratch(c: &Config, rows: usize) -> u64 {
    let text = 115_000_000 + 260 * c.vocab as u64;
    // code, threads, the server, and what a chunk needs whatever its length
    let rest = 64_000_000;
    // gate and up, what their products are turned around in, and down's rows as int8
    let block = c.gemma.as_ref().map_or(0, |_| 24 * (rows.clamp(1, gemma::BLOCK) * c.shared) as u64);
    text + rest + 96 * (rows.max(1) * c.hidden) as u64 + block
}

fn dense_bytes(g: &Gguf) -> u64 {
    let size = |t: &Tensor| (t.bytes + ALIGN as usize).next_multiple_of(ALIGN as usize) as u64;
    // with an output of its own, the embedding stays in the file, as Gemma's for every layer does
    let in_file = g.tensor("output.weight").and(g.tensor("token_embd.weight")).map_or(0, size);
    let per_layer = g.tensor("per_layer_token_embd.weight").map_or(0, size);
    // Gemma's layers that use others' keys load none of their own
    let c = g.config();
    let shared = c.gemma.as_ref().map_or(c.layers, |gemma| gemma.own_kv)..c.layers;
    let names = shared.flat_map(|l| ["attn_k", "attn_v", "attn_k_norm"].map(|t| format!("blk.{l}.{t}.weight")));
    let unused: u64 = names.filter_map(|n| g.tensor(&n).ok().map(size)).sum();
    g.tensors().map(size).sum::<u64>() - in_file - per_layer - unused
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A weight of F32 rows with the bytes given.
    fn f32_weight(values: &[f32], rows: usize) -> Weight {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut buf = AlignedBuf::new(bytes.len()).unwrap();
        buf.copy_from_slice(&bytes);
        Weight { kind: Kind::F32, rows, buf, at: 0, bytes: bytes.len(), eights: false }
    }

    #[test]
    fn f32_rows_of_bf16_values_become_bf16() {
        let (rows, cols) = (37, 48);
        // BF16 values from about 0.1 to 8, a third of them negative
        let bf16 = |i: usize| (0x3d80 + (i * 7919 % 0x0800) as u32) | if i % 3 == 0 { 0x8000 } else { 0 };
        let values: Vec<f32> = (0..rows * cols).map(|i| f32::from_bits(bf16(i) << 16)).collect();
        assert!(values.iter().all(|v| v.to_bits() & 0xffff == 0));
        let (wide, narrow) = (f32_weight(&values, rows), f32_weight(&values, rows).narrowed().unwrap());
        assert_eq!((narrow.kind, narrow.data().len()), (Kind::Bf16, wide.data().len() / 2));
        // the same products to the bit, for one row of x and for several
        for n in [1, 5] {
            let x: Vec<f32> = (0..n * cols).map(|i| (i % 13) as f32 / 6.0 - 1.0).collect();
            let (mut a, mut b) = (vec![0.0; n * rows], vec![0.0; n * rows]);
            k::matmul_floats(&mut a, &x, cols, wide.data(), wide.kind);
            k::matmul_floats(&mut b, &x, cols, narrow.data(), narrow.kind);
            assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()), "{n} rows");
        }
        // one value with bits past BF16's keeps the rows as they are
        let mut other = values.clone();
        other[100] = f32::from_bits(other[100].to_bits() | 1);
        assert_eq!(f32_weight(&other, rows).narrowed().unwrap().kind, Kind::F32);
    }

    #[test]
    fn one_row_with_what_follows_each_part() {
        // `matvec_then` gives `matmul`'s outputs to the bit, and each part to `then` once, where it is
        let gguf = Gguf::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixture")).unwrap();
        let (vocab, d) = (gguf.config().vocab, gguf.config().hidden);
        let l = Loader { gguf: &gguf, file: sys::open_direct(gguf.path()).unwrap() };
        let w = l.weight("token_embd.weight", vocab, d).unwrap();
        let mut a = Activations::default();
        a.set(&(0..d).map(|i| (i % 7) as f32 - 3.0).collect::<Vec<_>>(), d);
        let (mut want, mut got) = (vec![0.0; vocab], vec![0.0; vocab]);
        w.matmul(&mut want, &a);
        let seen = std::sync::Mutex::new(vec![0; vocab]);
        w.matvec_then(&mut got, &a, |first, y| {
            let mut seen = seen.lock().unwrap();
            for (r, y) in y.iter_mut().enumerate() {
                seen[first + r] += 1;
                *y *= 2.0;
            }
        });
        assert!(want.iter().zip(&got).all(|(w, g)| (2.0 * w).to_bits() == g.to_bits()));
        assert!(seen.into_inner().unwrap().iter().all(|&n| n == 1));
    }

    #[test]
    fn rows_read_from_the_file_are_those_in_memory() {
        let gguf = Gguf::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixture")).unwrap();
        let (vocab, d) = (gguf.config().vocab, gguf.config().hidden);
        let l = Loader { gguf: &gguf, file: sys::open_direct(gguf.path()).unwrap() };
        let held = l.weight("token_embd.weight", vocab, d).unwrap();
        let ids: Vec<u32> = (0..vocab as u32).rev().collect();
        let (mut want, mut got) = (vec![0.0; vocab * d], vec![0.0; vocab * d]);
        Embedding::Output.rows(&held, &ids, &mut want).unwrap();
        l.in_file("token_embd.weight", vocab, d).unwrap().rows(&held, &ids, &mut got).unwrap();
        assert_eq!(got, want);
    }

    /// What reading a 2338-token prompt in chunks of 1024 held besides the weights, the
    /// conversation and the experts, at its peak on macOS (2026-12-23): the tokenizer, and the
    /// chunk's buffers with what the allocator kept of them.
    #[test]
    fn scratch_holds_what_the_real_models_needed() {
        use crate::gguf::{Arch, Delta};
        let coder = Config {
            arch: Arch::Qwen3Moe,
            layers: 48,
            hidden: 2048,
            heads: 32,
            kv_heads: 4,
            head_dim: 128,
            rotary: 128,
            experts: 128,
            top_k: 8,
            inter: 768,
            shared: 0,
            vocab: 151_936,
            context: 262_144,
            theta: 1e7,
            eps: 1e-6,
            delta: None,
            attention_every: 1,
            gemma: None,
        };
        let delta = Delta { key_heads: 16, value_heads: 32, key_dim: 128, value_dim: 128, conv: 4, eps: 1e-6 };
        let qwen36 = Config {
            arch: Arch::Qwen35Moe,
            layers: 40,
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            rotary: 64,
            experts: 256,
            inter: 512,
            shared: 512,
            vocab: 248_320,
            delta: Some(delta),
            attention_every: 4,
            ..coder.clone()
        };
        // Qwen3-Coder-30B-A3B: 145.1 MB and 211.2; Qwen3.6-35B-A3B: 170.5 and 207.4
        for (c, needed) in [(coder, 356_300_000), (qwen36, 377_900_000)] {
            assert!(scratch(&c, 1024) >= needed, "{:?}: {} < {needed}", c.arch, scratch(&c, 1024));
        }
    }

    /// gemma-4-E4B-it's configuration, as tests/gguf.rs reads it from its header.
    fn gemma_e4b() -> Config {
        use crate::gguf::{Arch, Gemma};
        let local = (0..42).map(|l| l % 6 != 5).collect();
        let gemma = Gemma { window: 512, local, own_kv: 24, head_dim_local: 256, theta_local: 1e4, per_layer: 256, softcap: 30.0 };
        Config {
            arch: Arch::Gemma4,
            layers: 42,
            hidden: 2560,
            heads: 8,
            kv_heads: 2,
            head_dim: 512,
            rotary: 512,
            experts: 0,
            top_k: 0,
            inter: 0,
            shared: 10240,
            vocab: 262_144,
            context: 131_072,
            theta: 1e6,
            eps: 1e-6,
            delta: None,
            attention_every: 1,
            gemma: Some(gemma),
        }
    }

    /// What gemma-4-E4B-it held besides its weights (2,992,418,816 bytes) and the conversation, at
    /// its peak on macOS (2026-12-23): `run` with a prompt of 2431 tokens in parts of 256, 512 and
    /// 1024, and `serve` with three turns up to 7384 tokens in parts of 1024.
    #[test]
    fn scratch_holds_what_gemma_needed() {
        let c = gemma_e4b();
        for (rows, needed) in [(256, 351_900_000), (512, 354_500_000), (1024, 452_600_000)] {
            assert!(scratch(&c, rows) >= needed, "in parts of {rows}: {} < {needed}", scratch(&c, rows));
        }
        // the 4 global layers that keep keys and values, 2 heads of 512 halves each for both; and the
        // 20 local ones, rings of 512 + 1024 + 256 positions of 2 heads of 256, and a copy of 511
        assert_eq!(conversation_bytes(&c, 8192, 1024), (4 * 8192 * 2 * 2 * 512 * 2 + 20 * (1792 + 511) * 2 * 2 * 256 * 2) as u64);
    }
}
