//! The models: the dense weights and the conversation in memory, the experts through the cache.

use crate::cache::{self, Cache};
use crate::delta::{self, Gates, State};
use crate::draft::{self, Draft};
use crate::gemma::{self, Drafter, Gemma};
use crate::gguf::{ALIGN, Config, ExpertSlot, Gguf, Kind, Tensor};
use crate::kernels::{self as k, Activations, Store};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use crate::metal;
use crate::reader::{self, Reader};
use crate::sys::{self, AlignedBuf, Number, Room};
use crate::{Error, Result};
use half::f16;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Positions the conversation's memory grows by.
pub(crate) const KV_STEP: usize = 256;
/// The largest pages of the systems it runs on: a block takes whole ones.
const PAGE: usize = 1 << 14;
/// Prompt tokens computed at once. A longer chunk reads each expert fewer times, and needs about
/// 100 bytes more a token for each value of the hidden state: see `scratch`.
const CHUNK: usize = 1024;
/// Rows of scores made at once: those that the GPU takes (`metal`), and 50 MB with Gemma 4's vocabulary.
const SCORED: usize = 48;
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
    pub(crate) eights: bool,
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
    /// Rows of Q8_0, that `set_row` gives.
    pub(crate) fn q8(rows: usize, cols: usize) -> Result<Weight> {
        let row = Kind::Q8_0.row_bytes(cols).ok_or_else(|| Error::Format(format!("rows of {cols} values are not whole blocks")))?;
        let buf = AlignedBuf::new(rows * row).map_err(|e| Error::OutOfMemory(e.to_string()))?;
        Ok(Weight { kind: Kind::Q8_0, rows, buf, at: 0, bytes: rows * row, eights: false })
    }
    /// Row `r` = `x`, rounded.
    pub(crate) fn set_row(&mut self, r: usize, x: &[f32]) {
        let row = self.bytes / self.rows;
        k::q8(x, &mut self.buf[r * row..][..row]);
    }
    /// `bytes` as a file has them.
    #[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
    pub(crate) fn of(kind: Kind, rows: usize, bytes: &[u8]) -> Weight {
        let mut buf = AlignedBuf::new(bytes.len()).unwrap();
        buf.copy_from_slice(bytes);
        Weight { kind, rows, buf, at: 0, bytes: bytes.len(), eights: false }.reordered()
    }
    pub(crate) fn data(&self) -> &[u8] {
        &self.buf[self.at..][..self.bytes]
    }
    /// The scale that it wants what it multiplies rounded with, if it is of whole numbers.
    pub(crate) fn input(&self) -> Option<f32> {
        self.kind.is_whole().then(|| k::input_scale(self.data()))
    }
    /// That of its outputs.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn output(&self) -> f32 {
        k::output_scale(self.data())
    }
    /// What `kernels::gated` takes.
    pub(crate) fn parts(&self) -> (&[u8], Kind) {
        (self.data(), self.kind)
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
    /// As Q6_K, rounded again.
    fn slimmed(self, cols: usize) -> Result<Weight> {
        let (row, six) = (self.bytes / self.rows, Kind::Q6K.row_bytes(cols).expect("whole blocks, as `held` says"));
        let mut buf = AlignedBuf::new(self.rows * six).map_err(|e| Error::OutOfMemory(e.to_string()))?;
        let rows = buf.par_chunks_exact_mut(six).zip(self.data().par_chunks_exact(row));
        rows.try_for_each_init(
            || vec![0.0; cols],
            |x, (six, row)| {
                k::dequantize(self.kind, row, x)?;
                k::q6k(x, six);
                Ok::<_, Error>(())
            },
        )?;
        Ok(Weight { kind: Kind::Q6K, rows: self.rows, buf, at: 0, bytes: self.rows * six, eights: false })
    }
    /// y = x . self, for every row of x
    fn mul(&self, a: &Activations) -> Room {
        products(&[self], a).remove(0)
    }
    /// The memory that holds it, and where it starts there.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn pages(&self) -> (&AlignedBuf, usize) {
        (&self.buf, self.at)
    }
    /// y[s][r] = row r . activation row s
    pub(crate) fn matmul(&self, y: &mut [f32], a: &Activations) {
        match self.eights {
            true => k::matmul_eights(y, a, self.data(), self.kind),
            false => k::matmul(y, a, self.data(), self.kind),
        }
    }
    /// A part of `matmul`: `kernels::matmul_part`.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn matmul_part(&self, y: Vec<&mut [f32]>, a: &Activations, from: usize, first: usize) {
        k::matmul_part(y, a, from, self.data(), self.kind, self.eights, first);
    }
    /// y[r * a.rows() + s] = row `first + r` . activation row s, for as many rows as y holds, on this
    /// thread.
    pub(crate) fn rows(&self, y: &mut [f32], a: &Activations, first: usize) {
        match self.eights {
            true => k::rows_eights(y, a, 0..a.rows(), self.data(), self.kind, first),
            false => k::rows(y, a, 0..a.rows(), self.data(), self.kind, first),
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

/// y[i][s][r] = row r of `ws[i]` . activation row s: all at once, so that the threads done with one
/// weight take on the others, and the GPU of a Mac its part of a long prompt's.
pub(crate) fn products(ws: &[&Weight], a: &Activations) -> Vec<Room> {
    let mut y: Vec<_> = ws.iter().map(|w| Room::new(a.rows() * w.rows)).collect();
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if metal::products(ws, metal::By::Codes(a), &mut y) {
        return y;
    }
    y.par_iter_mut().zip(ws).for_each(|(y, w)| w.matmul(y, a));
    y
}

/// `kernels::gated` of every row of `a`, of which the GPU of a Mac takes some through the whole FFN.
pub(crate) fn gated(ws: [&Weight; 3], a: &Activations, inner: &mut Activations) -> Room {
    let mut y = Room::new(a.rows() * ws[2].rows);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if metal::gated(ws, a, &mut y, inner) {
        return y;
    }
    k::gated(&mut y, a, 0, ws.map(Weight::parts), inner);
    y
}

/// `products` for a weight of floats, and x's rows of `cols` as they are.
pub(crate) fn float_products(w: &Weight, x: &[f32], cols: usize) -> Room {
    let mut y = Room::new(x.len() / cols * w.rows);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if metal::products(&[w], metal::By::Floats(x, cols), std::slice::from_mut(&mut y)) {
        return y;
    }
    k::matmul_floats(&mut y, x, cols, w.data(), w.kind);
    y
}

fn products_of<const N: usize>(ws: [&Weight; N], a: &Activations) -> [Room; N] {
    products(&ws, a).try_into().unwrap_or_else(|_| unreachable!("as many as weights"))
}

struct Attention {
    /// With a gate after each head's query where the family has them.
    q: Weight,
    k: Weight,
    v: Weight,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Weight,
    /// Blocks of KV_STEP positions of keys, and of values: `Store` [position][kv head][head_dim]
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
    /// Which experts a row goes to: a row of floats for each of them. None without them.
    router: Option<Weight>,
    mlp: Option<Mlp>,
}

/// Where the DeltaNet layers' memories are. They cannot go back, so a copy is kept.
#[derive(Default)]
struct Memory {
    /// None: halfway through a step, or never filled.
    at: Option<usize>,
    /// The guesses of the last step, which come after that: the layers hold them apart.
    guessed: usize,
    /// Where the copy was made, if it is still good.
    kept: Option<usize>,
    /// Its room is used again, so that there are never more than two: the limit counts on it.
    copy: Vec<State>,
}

/// How far back a conversation can go, which `Model::reach` tells.
#[derive(Clone, Copy, Debug, Default)]
pub struct Place {
    /// The tokens it has.
    at: usize,
    /// Where the copy is, for what cannot go back.
    kept: Option<usize>,
    /// The oldest position that Gemma's local layers have.
    low: usize,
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
    ahead: Ahead,
    /// Gemma's layers, instead of `layers`.
    gemma: Option<Gemma>,
    drafter: Option<Drafter>,
    /// The memory that the drafter beside the model lacks; none if there is no drafter.
    lacks: Option<u64>,
    /// The state after each row of the last scores, that the drafter starts from.
    states: Vec<f32>,
    /// Memory for all but the weights that are always there.
    budget: u64,
    context: usize,
    chunk: usize,
    pool: Arc<rayon::ThreadPool>,
    /// The threads that read a prompt; `pool`, if there are as many.
    readers: Arc<rayon::ThreadPool>,
}

/// What a run may use. `ram` is for the whole process.
pub struct Options {
    pub ram: u64,
    pub context: usize,
    pub chunk: usize,
    pub threads: usize,
    /// The threads to read prompts with, more than a few tokens at once.
    pub readers: usize,
}

impl Default for Options {
    fn default() -> Self {
        // what a 4 GB machine can spare its engine; a bigger one has more to give
        let ram = sys::physical_memory().saturating_sub(SYSTEM).min(sys::available_memory());
        Options { ram, context: 4096, chunk: CHUNK, threads: sys::fast_cores(), readers: sys::reading_cores() }
    }
}

pub(crate) struct Loader<'a> {
    pub(crate) gguf: &'a Gguf,
    file: File,
}

impl Loader<'_> {
    /// The weights of the norms of a layer's queries and of its keys, evened where these are kept in int8.
    fn head_norms(&self, layer: &str, c: &Config) -> Result<[Vec<f32>; 2]> {
        let norm = |of: &str| self.floats(&format!("{layer}.attn_{of}_norm.weight"), 1, c.head_dim);
        let [mut q, mut k] = [norm("q")?, norm("k")?];
        if c.codes() {
            even(&mut q, &mut k, c.rotary / 2);
        }
        Ok([q, k])
    }

    pub(crate) fn tensor(&self, name: &str, rows: usize, cols: usize) -> Result<&Tensor> {
        let t = self.gguf.tensor(name)?;
        if (t.rows, t.cols) != (rows, cols) {
            return Err(Error::Format(format!("{name} is {} x {}, not {rows} x {cols}", t.rows, t.cols)));
        }
        Ok(t)
    }
    pub(crate) fn weight(&self, name: &str, rows: usize, cols: usize) -> Result<Weight> {
        let t = self.tensor(name, rows, cols)?;
        let mut w = Weight::read(&self.file, t.kind, rows, t.offset, t.bytes)?;
        if held(t, self.gguf.config()).0 != t.kind {
            w = w.slimmed(cols)?;
        }
        w.reordered().narrowed()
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
            _ => {
                let [q_norm, k_norm] = l.head_norms(&format!("blk.{i}"), c)?;
                Mixer::Attention(Attention {
                    q: l.weight(&n("attn_q"), if c.arch.has_delta() { 2 * heads } else { heads }, d)?,
                    k: l.weight(&n("attn_k"), kv, d)?,
                    v: l.weight(&n("attn_v"), kv, d)?,
                    q_norm,
                    k_norm,
                    out: l.weight(&n("attn_output"), d, heads)?,
                    keys: Vec::new(),
                    values: Vec::new(),
                })
            }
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
        let router = if experts { Some(l.weight(&n("ffn_gate_inp"), c.experts, d)?) } else { None };
        if let Some(w) = router.as_ref().filter(|w| !w.kind.is_float()) {
            return Err(Error::Unsupported(format!("routers of {:?}", w.kind)));
        }
        Ok(Layer {
            norm: l.floats(&n("attn_norm"), 1, d)?,
            mixer,
            ffn_norm: l.floats(&n(if c.arch.has_delta() { "post_attention_norm" } else { "ffn_norm" }), 1, d)?,
            router,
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
        // routers that are not of BF16 values take twice what `dense_bytes` counts: the experts have that much less
        let wide = layers.iter().filter_map(|l| l.router.as_ref()).filter(|r| r.kind == Kind::F32).map(|r| r.bytes as u64 / 2);
        let budget = (o.ram - dense).saturating_sub(wide.sum());
        let team = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().map_err(|e| Error::OutOfMemory(e.to_string()));
        let pool = Arc::new(team(o.threads)?);
        let readers = if o.readers == o.threads { pool.clone() } else { Arc::new(team(o.readers)?) };
        let cache = match c.experts {
            0 => None,
            n => Some(Cache::new(gguf.clone(), Reader::new(gguf.path(), READ_THREADS)?, room(&gguf, o.ram, 0, o.chunk).min(n))),
        };
        let memory = Memory::default();
        let chunk = o.chunk.max(1);
        let lacks = Model::drafter_lacks(&gguf, o);
        let drafter = lacks.filter(|&n| n == 0).map(|_| Drafter::load(&gguf)).transpose()?;
        let states = Vec::new();
        Ok(Model {
            ahead: Ahead::default(),
            c,
            embed,
            norm,
            output,
            layers,
            memory,
            cache,
            gemma,
            drafter,
            lacks,
            states,
            budget,
            context,
            chunk,
            pool,
            readers,
            gguf,
        })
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

    /// Whether what the model holds of a conversation can only grow, but for the guesses of the last step.
    pub fn one_way(&self) -> bool {
        self.c.delta.is_some()
    }

    /// The memory that Gemma's drafter takes, if there is one beside the model; 0 if not.
    pub fn drafter_bytes(gguf: &Gguf) -> u64 {
        gguf.config().gemma.as_ref().map_or(0, |_| gemma::drafter_bytes(gguf.path()))
    }

    /// The memory that the drafter beside the model would need besides `o.ram`, 0 if it fits: it goes
    /// after all the rest, and is left out if it does not. None if there is no drafter.
    pub fn drafter_lacks(gguf: &Gguf, o: &Options) -> Option<u64> {
        let bytes = Some(Model::drafter_bytes(gguf)).filter(|&n| n > 0)?;
        Some((Model::least(gguf, o.context, o.chunk) + bytes).saturating_sub(o.ram))
    }

    /// What `drafter_lacks` said when the model was loaded.
    pub fn drafter(&self) -> Option<u64> {
        self.lacks
    }

    /// What to compute to write `left` tokens more after those of `draft`, and after how many: its
    /// last token, and guesses at what follows, from the text itself or the drafter's. They go no further
    /// than one of `stops`, as nothing is written after it.
    pub fn step(&self, draft: &Draft, left: usize, stops: &[u32]) -> (Vec<u32>, usize) {
        let (mut ids, pos) = draft.step(
            left,
            match (&self.drafter, self.c.experts) {
                (Some(_), _) => draft::WITH_DRAFTER,
                (None, 0) => draft::IN_MEMORY,
                (None, _) => draft::WITH_EXPERTS,
            },
        );
        if let (Some(g), Some(drafter), Some(&last)) = (&self.gemma, &self.drafter, ids.first()) {
            let (c, embed, copy) = (&self.c, (&self.embed, &self.output), ids.split_off(1));
            let h = &self.states[draft.row() * c.hidden..][..c.hidden];
            let guess = if c.codes() { Drafter::guess::<i8> } else { Drafter::guess::<f16> };
            ids.extend(self.pool.install(|| guess(drafter, c, g, embed, h, last, pos, left.saturating_sub(1), &copy)));
        }
        if let Some(guesses) = ids.iter().skip(1).position(|id| stops.contains(id)) {
            ids.truncate(1 + guesses);
        }
        (ids, pos)
    }

    fn states(&mut self) -> impl Iterator<Item = &mut State> {
        self.layers.iter_mut().filter_map(|l| match &mut l.mixer {
            Mixer::Delta(d) => Some(&mut d.state),
            _ => None,
        })
    }

    /// Whether it can go back to any place of a conversation.
    pub fn goes_back(&self) -> bool {
        !self.one_way() && self.gemma.is_none()
    }

    /// Of the conversation that it holds, of `len` tokens.
    pub fn place(&self, len: usize) -> Place {
        let (kept, low) = self.gemma.as_ref().map_or((self.memory.kept, 0), Gemma::place);
        Place { at: len, kept, low }
    }

    /// Where `rewind(len)` would go in a conversation at `place`.
    pub fn reach(&self, place: &Place, len: usize) -> usize {
        let there = match &self.c.gemma {
            Some(g) => len.saturating_sub(g.window - 1) >= place.low,
            None => !self.one_way() || len == place.at,
        };
        if there { len } else { place.kept.filter(|&at| at <= len).unwrap_or(0) }
    }

    /// Runs `f` with the model's threads.
    pub(crate) fn with_threads<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.pool.install(f)
    }

    /// Where a block of KV_STEP positions is in a conversation's file. What every token changes is
    /// before them all.
    fn block_at(&self, block: usize) -> u64 {
        let bytes = |len| conversation_bytes(&self.c, len, self.chunk);
        // as large as the pages of any system, for the disk to take the memory as it is
        bytes(0).next_multiple_of(1 << 16) + block as u64 * (bytes(KV_STEP) - bytes(0))
    }

    /// The size of the file of a conversation of `len` tokens.
    pub fn file_bytes(&self, len: usize) -> u64 {
        self.block_at(len.div_ceil(KV_STEP))
    }

    /// The memory of the conversation, piece by piece, and where each goes in its file; without the
    /// blocks before `from`.
    fn pieces(&mut self, from: usize) -> Vec<(u64, &mut [u8])> {
        let (base, step) = (self.block_at(0), self.block_at(1) - self.block_at(0));
        let (mut states, mut blocks) = (Vec::new(), Vec::new());
        for l in &mut self.layers {
            match &mut l.mixer {
                Mixer::Attention(a) => blocks.extend([&mut a.keys[..], &mut a.values[..]]),
                Mixer::Delta(d) => states.extend(d.state.parts().map(sys::bytes_mut)),
            }
        }
        if self.memory.kept.is_some() {
            states.extend(self.memory.copy.iter_mut().flat_map(State::parts).map(sys::bytes_mut));
        }
        if let Some(g) = &mut self.gemma {
            g.memory(&self.c, &mut states, &mut blocks);
        }
        let mut at = 0;
        let mut place = |b: &[u8]| {
            at += b.len() as u64;
            at - b.len() as u64
        };
        let mut all: Vec<_> = states.into_iter().map(|b| (place(b), b)).collect();
        let mut at = base;
        for layer in blocks {
            let size = layer.first().map_or(0, |b| b.len() as u64);
            all.extend(layer.iter_mut().enumerate().skip(from).map(|(i, b)| (at + i as u64 * step, &mut b[..])));
            at += size;
        }
        all
    }

    /// Writes the conversation to its file, but for the blocks before `from`, which are there.
    pub fn save(&mut self, file: &File, from: usize) -> Result<()> {
        let pool = self.pool.clone();
        let pieces = self.pieces(from);
        Ok(pool.install(|| pieces.into_par_iter().try_for_each(|(at, b)| sys::write_at(file, b, at)))?)
    }

    /// Takes up the first `len` tokens of the conversation that was at `place` when it was saved, or
    /// what `rewind(len)` gives of them. The blocks before `from` are the same as those it holds.
    pub fn restore(&mut self, file: &File, place: &Place, len: usize, from: usize) -> Result<()> {
        (self.memory.at, self.memory.guessed) = (None, 0);
        self.reserve(len, self.chunk)?;
        if let Some(g) = &mut self.gemma {
            g.set_place(&self.c, (place.kept, place.low));
        } else if place.kept.is_some() {
            self.copy_states();
        }
        self.memory.kept = place.kept;
        let pool = self.pool.clone();
        let pieces = self.pieces(from);
        pool.install(|| pieces.into_par_iter().try_for_each(|(at, b)| reader::read(file, at, b, b.len())))?;
        self.memory.at = Some(place.at);
        Ok(())
    }

    /// Goes back to the first `len` tokens, or to as many of them as it can. How many those are.
    pub fn rewind(&mut self, len: usize) -> usize {
        if let Some(g) = &mut self.gemma {
            let at = g.rewind(&self.c, len);
            self.memory.at = Some(at);
            return at;
        }
        if !self.one_way() {
            return len;
        }
        let guessed = std::mem::take(&mut self.memory.guessed);
        if let Some(right) = self.memory.at.and_then(|at| len.checked_sub(at)).filter(|&right| right <= guessed) {
            if guessed > 0 {
                self.take_up(right);
            }
            self.memory.at = Some(len);
            return len;
        }
        self.memory.kept = self.memory.kept.filter(|&at| at <= len);
        let copy = std::mem::take(&mut self.memory.copy);
        match self.memory.kept {
            Some(_) => self.states().zip(&copy).for_each(|(s, k)| s.clone_from(k)),
            None => self.states().for_each(State::clear),
        }
        self.memory.copy = copy;
        let at = self.memory.kept.unwrap_or(0);
        self.memory.at = Some(at);
        at
    }

    /// The first `right` of the last step's guesses go into the memories, and the others are forgotten.
    fn take_up(&mut self, right: usize) {
        let (Some(shape), pool) = (&self.c.delta, &self.pool) else { return };
        for l in &mut self.layers {
            let Mixer::Delta(d) = &mut l.mixer else { continue };
            pool.install(|| delta::step(shape, &d.gates, &mut d.state, &[], [&[], &[]], (right, 0)));
        }
    }

    fn copy_states(&mut self) {
        let mut copy = std::mem::take(&mut self.memory.copy);
        if copy.is_empty() {
            copy.extend(self.states().map(|s| s.clone()));
        } else {
            copy.iter_mut().zip(self.states()).for_each(|(k, s)| k.clone_from(s));
        }
        self.memory.copy = copy;
    }

    /// Keeps a copy of what it holds now, for `rewind`.
    pub fn keep(&mut self) {
        if let (Some(g), Some(at)) = (&mut self.gemma, self.memory.at) {
            return g.keep(&self.c, at);
        }
        if self.memory.at.is_some() && self.one_way() {
            self.copy_states();
            self.memory.kept = self.memory.at;
        }
    }

    /// Continues the conversation's first `pos` tokens with `ids`. The scores of the next token,
    /// or None if `stop` said so; `rewind` says what is still good then, and after an error.
    pub fn forward(&mut self, ids: &[u32], pos: usize, stop: &mut (dyn FnMut() -> bool + Send)) -> Result<Option<Vec<f32>>> {
        self.compute(ids, pos, self.chunk, 1, stop)
    }

    /// As `forward`, with the scores after every one of `ids`, for `scores` to give them.
    pub fn forward_each(&mut self, ids: &[u32], pos: usize, stop: &mut (dyn FnMut() -> bool + Send)) -> Result<Option<Vec<f32>>> {
        self.compute(ids, pos, ids.len().max(1), ids.len(), stop)
    }

    /// The scores after the `row`-th of the tokens that `forward_each` computed, each row in its turn and
    /// once. `batch` is what it gave, the scores after the first `SCORED`: those after the next ones take its
    /// place when the first of them is asked for.
    pub fn scores<'a>(&self, batch: &'a mut Vec<f32>, row: usize) -> &'a mut [f32] {
        let (c, output, i) = (&self.c, &self.output, row % SCORED);
        if row > 0 && i == 0 {
            drop(std::mem::take(batch));
            let states = &self.states[row * c.hidden..];
            *batch = self.readers.install(|| logits(c, output, states));
            sys::clear_rooms();
        }
        let scores = &mut batch[i * c.vocab..][..c.vocab];
        if i > 0 && c.gemma.is_some() {
            // now, as those after a guess that was wrong are never asked for
            self.pool.install(|| scores.par_chunks_mut(4096).for_each(|y| cap(c, y)));
        }
        scores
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
        // of the last step's guesses, those that were right
        let right = pos.wrapping_sub(self.memory.at.unwrap_or(0));
        if self.one_way() && right > self.memory.guessed {
            return Err(Error::Format(format!("the model holds {:?} tokens and is asked to go on after {pos}", self.memory.at)));
        }
        let sure = ids.len() + 1 - rows;
        self.reserve(pos + ids.len(), ids.len().min(chunk))?;
        (self.memory.at, self.memory.guessed) = (None, 0);
        // a few tokens at once, as in writing, wait for one another at every product
        let pool = if ids.len() > k::FEW { &self.readers } else { &self.pool }.clone();
        let scores = pool.install(|| {
            let mut last = None;
            let parts = ids.len().div_ceil(chunk);
            for (i, part) in ids.chunks(chunk).enumerate() {
                let at = pos + i * chunk;
                let x = match self.gemma.is_some() {
                    // the layers that keep no keys compute the rows of the scores only
                    true => self.gemma_part(part, at, if i + 1 == parts { rows } else { 0 }, stop)?,
                    // with the scores of every row, the first is sure and the others may be wrong
                    false => self.layers(part, at, (if i == 0 { right } else { 0 }, part.len().min(sure)), stop)?,
                };
                let Some(x) = x else { return Ok(None) };
                last = Some(x);
            }
            Ok(last.map(|mut x| {
                self.states = normed(&x.split_off(x.len() - rows * self.c.hidden), &self.norm, self.c.eps).to_vec();
                logits(&self.c, &self.output, &self.states)
            }))
        });
        if ids.len() > k::FEW {
            sys::clear_rooms();
        }
        if let Ok(Some(_)) = &scores {
            (self.memory.at, self.memory.guessed) = (Some(pos + sure), ids.len() - sure);
        }
        scores
    }

    /// Room for `len` positions, to compute `rows` at a time, and no more: the experts have the rest of the
    /// memory, and so more of it to write than to read a prompt.
    fn reserve(&mut self, len: usize, rows: usize) -> Result<()> {
        if let Some(g) = &mut self.gemma {
            return g.reserve(&self.c, len);
        }
        let (c, steps) = (&self.c, len.div_ceil(KV_STEP));
        let slots = match c.experts {
            0 => 0,
            n => {
                // the most that writing takes at once, for the cache to keep its size from step to step
                let most = 1 + draft::WITH_EXPERTS.most;
                let guesses = if rows <= most { guesses_bytes(c) } else { 0 };
                let taken = scratch(c, rows.max(most)) + guesses + conversation_bytes(c, len, self.chunk);
                ((self.budget.saturating_sub(taken) / expert_a_layer(&self.gguf).max(1)) as usize).clamp(1, n)
            }
        };
        let mut cache = self.cache.as_mut().filter(|cache| slots != cache.slots());
        let fewer = cache.as_ref().is_some_and(|cache| slots < cache.slots());
        if let Some(cache) = cache.as_mut().filter(|_| fewer) {
            cache.resize(slots);
        }
        for l in &mut self.layers {
            let Mixer::Attention(l) = &mut l.mixer else { continue };
            for (b, position) in [&mut l.keys, &mut l.values].into_iter().zip(position_bytes(c, 0)) {
                b.truncate(steps);
                while b.len() < steps {
                    let buf = AlignedBuf::new(KV_STEP * position);
                    b.push(buf.map_err(|e| Error::OutOfMemory(format!("the conversation: {e}")))?);
                }
            }
        }
        if let Some(cache) = cache.filter(|_| !fewer) {
            cache.resize(slots);
        }
        Ok(())
    }

    /// Gemma's layers over a part, as `layers`: the last `outputs` rows.
    fn gemma_part(&mut self, ids: &[u32], pos: usize, outputs: usize, stop: &mut (dyn FnMut() -> bool + Send)) -> Result<Option<Vec<f32>>> {
        let mut x = vec![0.0; ids.len() * self.c.hidden];
        self.embed.rows(&self.output, ids, &mut x)?;
        let Some(g) = &mut self.gemma else { unreachable!("a Gemma") };
        let run = if self.c.codes() { Gemma::run::<i8> } else { Gemma::run::<f16> };
        run(g, &self.c, &self.output, ids, x, pos, outputs, stop)
    }

    /// Every layer over a chunk: the last one's output. `known` are how many of the last step's guesses were right,
    /// and how many of `ids` are sure.
    fn layers(
        &mut self,
        ids: &[u32],
        pos: usize,
        known: (usize, usize),
        stop: &mut (dyn FnMut() -> bool + Send),
    ) -> Result<Option<Vec<f32>>> {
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
                true if self.c.codes() => self.attention::<i8>(l, &a, pos, &angles),
                true => self.attention::<f16>(l, &a, pos, &angles),
                false => self.delta(l, &h, &a, known),
            };
            add(&mut x, &y);
            let h = normed(&x, &self.layers[l].ffn_norm, self.c.eps);
            a.set(&h, d);
            if self.cache.is_some() {
                self.experts(l, &h, &a, &mut x)?;
            } else if let Some(mlp) = &self.layers[l].mlp {
                add(&mut x, &mlp.of(&h, &a));
            }
        }
        Ok(Some(x))
    }

    fn attention<T: Store>(&mut self, l: usize, a: &Activations, pos: usize, angles: &[Vec<(f32, f32)>]) -> Room {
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
        let [mut q, mut key, value] = products_of([&layer.q, &layer.k, &layer.v], a);
        let gates = c.arch.has_delta().then(|| {
            // each head's query, and then its gate
            let gates: Vec<f32> = q.chunks_exact(hd).skip(1).step_by(2).flatten().copied().collect();
            for h in 1..q.len() / hd / 2 {
                q.copy_within(2 * h * hd..(2 * h + 1) * hd, h * hd);
            }
            gates
        });
        // the queries alone, where there were gates
        let q = &mut q[..rows * c.heads * hd];
        heads(q, c.heads, &layer.q_norm);
        heads(&mut key, c.kv_heads, &layer.k_norm);
        let [keys, values] = widths::<T>(c, l);
        for (t, (key, value)) in (pos..).zip(key.chunks_exact(kv).zip(value.chunks_exact(kv))) {
            let (b, t) = (t / KV_STEP, t % KV_STEP);
            let kept = (&mut layer.keys[b].numbers_mut()[t * keys..][..keys], &mut layer.values[b].numbers_mut()[t * values..][..values]);
            keep::<T>(key, value, hd, kept.0, kept.1);
        }
        let len = pos + rows;
        let keys: Vec<_> = (0..c.kv_heads).map(|h| past::<T>(&layer.keys, h, len, keys, T::key(hd))).collect();
        let values: Vec<_> = (0..c.kv_heads).map(|h| past::<T>(&layer.values, h, len, values, hd)).collect();
        let mut out = k::attention(q, &keys, &values, 1.0 / (hd as f32).sqrt(), rows, usize::MAX);
        if let Some(gates) = gates {
            out.iter_mut().zip(gates).for_each(|(o, g)| *o *= sigmoid(g));
        }
        let mut o = Activations::default();
        o.set(&out, c.heads * hd);
        layer.out.mul(&o)
    }

    fn delta(&mut self, l: usize, h: &[f32], a: &Activations, known: (usize, usize)) -> Room {
        let (Some(shape), Mixer::Delta(layer)) = (&self.c.delta, &mut self.layers[l].mixer) else {
            unreachable!("layer {l} does not attend")
        };
        let [qkv, z] = products_of([&layer.qkv, &layer.z], a);
        layer.out.mul(&delta::step(shape, &layer.gates, &mut layer.state, h, [&qkv, &z], known))
    }

    /// x += the outputs for `h`, which `a` holds too, of the experts and of the one that all share.
    fn experts(&mut self, l: usize, h: &[f32], a: &Activations, x: &mut [f32]) -> Result<()> {
        let (c, Layer { router: Some(router), mlp, .. }) = (&self.c, &self.layers[l]) else { unreachable!("layer {l} has experts") };
        let d = c.hidden;
        let routes = routes(h, router, c);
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
        let (mut outs, mut next): (Vec<Option<Room>>, _) = (ids.iter().map(|_| None).collect(), 0);
        self.ahead.arrived(l, x);
        let (Some(cache), ahead) = (&mut self.cache, &mut self.ahead) else { return Ok(()) };
        // a prompt uses most experts, and its time goes in computing
        let mut above = self.layers.get(l + 1).filter(|_| x.len() <= 16 * d);
        // with nothing to read for this layer the disk would wait
        let idle = ids.iter().all(|&id| cache.holds(l, id));
        let soon = above.take_if(|_| idle).map(|above| (l + 1, ahead.guess(l + 1, above, false, x.to_vec(), c)));
        let mut shared = None;
        cache.run(l, &ids, soon, |batch| {
            let shared = shared.get_or_insert_with(|| mlp.as_ref().map(|mlp| mlp.of(h, a)));
            let done: Vec<(usize, Room)> = batch.par_iter().map(|&(i, w)| (i, expert(w, &slot, a, &rows[ids[i]].0, c))).collect();
            for (i, y) in done {
                outs[i] = Some(y);
            }
            while let Some(y) = outs.get_mut(next).and_then(Option::take) {
                mix(x, &rows[ids[next]], &y);
                next += 1;
            }
            // while the disk reads what this layer lacks: from all that is known of the state above it
            let above = above.take()?;
            let mut known = x.to_vec();
            shared.iter().for_each(|y| add(&mut known, y));
            outs.iter().zip(&ids).for_each(|(y, &e)| y.iter().for_each(|y| mix(&mut known, &rows[e], y)));
            Some((l + 1, ahead.guess(l + 1, above, true, known, c)))
        })?;
        shared.iter().flatten().for_each(|y| add(x, y));
        Ok(())
    }
}

/// x += an expert's outputs for some of its rows, each times its weight there.
fn mix(x: &mut [f32], (rows, weights): &(Vec<u32>, Vec<f32>), y: &[f32]) {
    let d = y.len() / rows.len();
    for ((&s, w), y) in rows.iter().zip(weights).zip(y.chunks_exact(d)) {
        x[s as usize * d..][..d].iter_mut().zip(y).for_each(|(x, y)| *x += w * y);
    }
}

/// Tells which experts a layer will likely choose before the one under it is done.
#[derive(Default)]
struct Ahead {
    /// What a layer's state lacked when it was judged by, on average: what its attention adds, and, if none of the
    /// experts under it was done (false), what those do.
    lacked: HashMap<(usize, bool), Vec<f32>>,
    /// The last row of the state that the last guess was judged by.
    last: Option<((usize, bool), Vec<f32>)>,
}

impl Ahead {
    /// `x` is the state that layer `l` chooses its experts by.
    fn arrived(&mut self, l: usize, x: &[f32]) {
        let Some((judged, known)) = self.last.take().filter(|last| last.0.0 == l) else { return };
        let lacked = x[x.len() - known.len()..].iter().zip(&known).map(|(x, known)| x - known);
        match self.lacked.get_mut(&judged) {
            None => drop(self.lacked.insert(judged, lacked.collect())),
            Some(mean) => mean.iter_mut().zip(lacked).for_each(|(mean, new)| *mean += 0.1 * (new - *mean)),
        }
    }

    /// The experts that `layer`, the `l`-th, will likely choose, the surest of every row first. `x` is what is known
    /// of its state, with or without what the experts under it add.
    fn guess(&mut self, l: usize, layer: &Layer, experts: bool, mut x: Vec<f32>, c: &Config) -> Vec<usize> {
        self.last = Some(((l, experts), x[x.len() - c.hidden..].to_vec()));
        if let Some(lacked) = self.lacked.get(&(l, experts)) {
            x.chunks_exact_mut(c.hidden).for_each(|x| add(x, lacked));
        }
        let router = layer.router.as_ref().expect("a layer with experts");
        let tops = routes(&normed(&x, &layer.ffn_norm, c.eps), router, c);
        let mut ids = Vec::new();
        for rank in 0..c.top_k {
            for top in &tops {
                if !ids.contains(&top[rank].0) {
                    ids.push(top[rank].0);
                }
            }
        }
        ids
    }
}

/// Shares what stands out in a head's keys with its queries, through the weights of their norms, as in int8 the
/// largest number sets the step of them all. Each dimension of the keys is divided by what multiplies the
/// queries', the same in the two of each of the `turned` pairs that `rope` mixes: their products stay.
fn even(q_norm: &mut [f32], k_norm: &mut [f32], turned: usize) {
    for i in 0..turned {
        let peak = |norm: &[f32]| norm[i].abs().max(norm[i + turned].abs());
        let by = (peak(k_norm) / peak(q_norm)).sqrt();
        for i in [i, i + turned].into_iter().filter(|_| by.is_normal()) {
            q_norm[i] *= by;
            k_norm[i] /= by;
        }
    }
}

/// The bytes that a position's keys take in layer `l`, and those of its values.
pub(crate) fn position_bytes(c: &Config, l: usize) -> [usize; 2] {
    if c.codes() { widths::<i8>(c, l) } else { widths::<f16>(c, l).map(|halves| 2 * halves) }
}

/// How many `T` a position's keys take in layer `l`, and its values.
pub(crate) fn widths<T: Store>(c: &Config, l: usize) -> [usize; 2] {
    let d = c.head_dim_of(l);
    [T::key(d), d].map(|head| c.kv_heads * head)
}

/// Some positions' keys and values, a head of `d` values after another, as a conversation keeps them.
pub(crate) fn keep<T: Store>(key: &[f32], value: &[f32], d: usize, keys: &mut [T], values: &mut [T]) {
    let to = keys.chunks_exact_mut(T::key(d)).zip(values.chunks_exact_mut(d));
    key.chunks_exact(d).zip(value.chunks_exact(d)).zip(to).for_each(|((key, value), (k, v))| T::keep(key, value, k, v));
}

/// A head's keys or values so far, `hd` numbers at each position, where the conversation keeps `kv` of it.
fn past<T: Number>(blocks: &[AlignedBuf], h: usize, len: usize, kv: usize, hd: usize) -> Vec<&[T]> {
    (0..len).map(|t| &blocks[t / KV_STEP].numbers()[t % KV_STEP * kv + h * hd..][..hd]).collect()
}

/// The scores after each of these states of the last layer, or after the first `SCORED`; those after the
/// first one capped.
fn logits(c: &Config, output: &Weight, states: &[f32]) -> Vec<f32> {
    let d = c.hidden;
    let x = &states[..states.len().min(SCORED * d)];
    let mut scores = match c.gemma.is_some() && output.kind.is_float() {
        true => float_products(output, x, d).to_vec(),
        false => {
            let mut a = Activations::default();
            a.set(x, d);
            if a.rows() == 1 {
                // one row, as in writing: each part of the scores capped as soon as it is made
                let mut y = vec![0.0; output.rows];
                output.matvec_then(&mut y, &a, |_, y| cap(c, y));
                return y;
            }
            output.mul(&a).to_vec()
        }
    };
    scores[..output.rows].par_chunks_mut(4096).for_each(|y| cap(c, y));
    scores
}

/// What Gemma does to its scores last.
fn cap(c: &Config, scores: &mut [f32]) {
    if let Some(cap) = c.gemma.as_ref().map(|g| g.softcap).filter(|&cap| cap > 0.0) {
        scores.iter_mut().for_each(|s| *s = (*s * (1.0 / cap)).tanh() * cap);
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + k::exp(-x))
}

impl Mlp {
    /// Its output for `h`, which `a` holds too.
    fn of(&self, h: &[f32], a: &Activations) -> Room {
        let [mut g, u] = products_of([&self.gate, &self.up], a);
        k::silu_mul(&mut g, &u);
        let mut inner = Activations::default();
        inner.set(&g, self.gate.rows);
        let mut y = self.down.mul(&inner);
        let d = self.down.rows;
        if let Some(share) = &self.share {
            for (y, h) in y.chunks_exact_mut(d).zip(h.chunks_exact(d)) {
                let share = sigmoid(k::dot(h, share));
                y.iter_mut().for_each(|y| *y *= share);
            }
        }
        y
    }
}

/// down(silu(gate(x)) * up(x)), for the chosen rows of `a`.
fn expert(w: &[u8], slot: &ExpertSlot, a: &Activations, rows: &[u32], c: &Config) -> Room {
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
    let (mut g, mut u) = (Room::new(n * c.inter), Room::new(n * c.inter));
    rayon::join(|| k::matmul(&mut g, a, gate, slot.kinds[0]), || k::matmul(&mut u, a, up, slot.kinds[1]));
    k::silu_mul(&mut g, &u);
    let mut h = Activations::default();
    h.set(&g, c.inter);
    let mut y = Room::new(n * c.hidden);
    k::matmul(&mut y, &h, &down[..slot.parts[2]], slot.kinds[2]);
    y
}

/// The top experts of every row of `h` and their weights in it, which add up to 1.
fn routes(h: &[f32], router: &Weight, c: &Config) -> Vec<Vec<(usize, f32)>> {
    let mut scores = float_products(router, h, c.hidden);
    let route = |p: &mut [f32]| {
        k::softmax(p);
        // the lower id first among equals, as colibri
        let order = |a: &usize, b: &usize| p[*b].total_cmp(&p[*a]).then(a.cmp(b));
        let mut top: Vec<usize> = (0..c.experts).collect();
        // the others do not need to be in order
        top.select_nth_unstable_by(c.top_k - 1, order);
        top.truncate(c.top_k);
        top.sort_unstable_by(order);
        let sum: f32 = top.iter().map(|&e| p[e]).sum();
        top.into_iter().map(|e| (e, p[e] / sum)).collect()
    };
    scores.par_chunks_exact_mut(c.experts).with_min_len(16).map(route).collect()
}

pub(crate) fn normed(x: &[f32], w: &[f32], eps: f32) -> Room {
    let mut h = Room::new(x.len());
    h.par_chunks_exact_mut(w.len()).zip(x.par_chunks_exact(w.len())).with_min_len(8).for_each(|(h, x)| {
        h.copy_from_slice(x);
        k::rms_norm(h, w, eps);
    });
    h
}

pub(crate) fn add(x: &mut [f32], y: &[f32]) {
    x.par_iter_mut().zip(y).with_min_len(1 << 15).for_each(|(x, y)| *x += y);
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
        let kept = |l: usize| if g.local[l] { ring } else { len } * position_bytes(c, l).iter().sum::<usize>();
        return (0..g.own_kv).map(kept).sum::<usize>() as u64;
    }
    let block: usize = position_bytes(c, 0).map(|position| (KV_STEP * position).next_multiple_of(PAGE)).iter().sum();
    let kv = (len.div_ceil(KV_STEP) * c.attending() * block) as u64;
    kv + c.delta.as_ref().map_or(0, |d| 2 * State::bytes(d) * (c.layers - c.attending()) as u64)
}

/// What linear attention holds of a step's guesses until they are known to be right.
fn guesses_bytes(c: &Config) -> u64 {
    let of_one = c.delta.as_ref().map_or(0, |d| State::guess_bytes(d, c.hidden));
    (draft::WITH_EXPERTS.most * (c.layers - c.attending())) as u64 * of_one
}

/// What the program holds besides the weights, the conversation and the experts while it computes `rows`
/// tokens at a time: the tokenizer, the server, what the system's allocator keeps, and a chunk's buffers. What
/// each model was measured to need, in the tests, and some 30 MB to spare.
// shortcut: fitted to two models of 8 experts a token and to gemma-4-E4B-it; measure again a family of another shape
fn scratch(c: &Config, rows: usize) -> u64 {
    let text = 165_000_000 + 100 * c.vocab as u64;
    // Gemma 4 takes the rows of its FFN a block of them at a time, and linear attention adds buffers of its own
    let a_row = c.hidden
        * match (&c.gemma, &c.delta) {
            (Some(_), _) => 50,
            (_, Some(_)) => 80,
            _ => 60,
        };
    text + (rows.max(1) * a_row) as u64
}

/// The kind that a matrix of the file has in memory, and its bytes. With experts, one of Q8_0 takes Q6_K: every token
/// uses it, and what it frees keeps more experts from the disk.
fn held(t: &Tensor, c: &Config) -> (Kind, usize) {
    match Kind::Q6K.row_bytes(t.cols) {
        Some(row) if t.kind == Kind::Q8_0 && c.experts > 0 => (Kind::Q6K, t.rows * row),
        _ => (t.kind, t.bytes),
    }
}

fn dense_bytes(g: &Gguf) -> u64 {
    let c = g.config();
    let size = |t: &Tensor| (held(t, c).1 + ALIGN as usize).next_multiple_of(ALIGN as usize) as u64;
    // with an output of its own, the embedding stays in the file, as Gemma's for every layer does
    let in_file = g.tensor("output.weight").and(g.tensor("token_embd.weight")).map_or(0, size);
    let per_layer = g.tensor("per_layer_token_embd.weight").map_or(0, size);
    // Gemma's layers that use others' keys load none of their own
    let shared = c.gemma.as_ref().map_or(c.layers, |gemma| gemma.own_kv)..c.layers;
    let names = shared.flat_map(|l| ["attn_k", "attn_v", "attn_k_norm"].map(|t| format!("blk.{l}.{t}.weight")));
    let unused: u64 = names.filter_map(|n| g.tensor(&n).ok().map(size)).sum();
    // routers are published as F32 rows of BF16 values, and `narrowed` keeps those in half
    let routers = (0..c.layers).filter_map(|l| g.tensor(&format!("blk.{l}.ffn_gate_inp.weight")).ok());
    let halves: u64 = routers.filter(|t| t.kind == Kind::F32).map(|t| t.bytes as u64 / 2).sum();
    g.tensors().map(size).sum::<u64>() - in_file - per_layer - unused - halves
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A weight of F32 rows with the bytes given.
    fn f32_weight(values: &[f32], rows: usize) -> Weight {
        Weight::of(Kind::F32, rows, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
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

    /// Of every score, sorted, as the routes were first made: the same experts in the same order, and their weights to
    /// the bit, whether the router's floats take 32 bits or 16.
    #[test]
    fn routes_are_the_first_of_every_score_sorted() {
        let gguf = Gguf::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixture")).unwrap();
        let (experts, d) = (37, 64);
        let mut w: Vec<f32> = (0..experts * d).map(|i| ((i * 7919 % 255) as f32 - 127.0) / 32.0).collect();
        // two alike, of which the lower goes first
        w.copy_within(3 * d..4 * d, 30 * d);
        let half = f32_weight(&w, experts).narrowed().unwrap();
        assert_eq!(half.kind, Kind::Bf16);
        for (top_k, n) in [(1, 1), (5, 1), (5, 3), (5, 70), (experts, 2)] {
            let c = Config { experts, hidden: d, top_k, ..gguf.config().clone() };
            let mut h: Vec<f32> = (0..n * d).map(|i| (i * 31 % 17) as f32 / 90.0 - 0.08).collect();
            h[..d].iter_mut().zip(&w[3 * d..]).for_each(|(h, w)| *h = w / 50.0);
            let sorted = |h: &[f32]| {
                let mut p: Vec<f32> = w.chunks_exact(d).map(|w| k::dot(h, w)).collect();
                k::softmax(&mut p);
                let mut all: Vec<usize> = (0..experts).collect();
                all.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
                let sum: f32 = all[..top_k].iter().map(|&e| p[e]).sum();
                all[..top_k].iter().map(|&e| (e, (p[e] / sum).to_bits())).collect::<Vec<_>>()
            };
            let want: Vec<_> = h.chunks_exact(d).map(sorted).collect();
            assert_eq!(want[0][0].0, 3);
            for router in [&f32_weight(&w, experts), &half] {
                let got = routes(&h, router, &c).into_iter().map(|r| r.into_iter().map(|(e, w)| (e, w.to_bits())).collect::<Vec<_>>());
                assert_eq!(got.collect::<Vec<_>>(), want, "{top_k} of {n} rows, {:?}", router.kind);
            }
        }
    }

    /// The routers of published models are F32 rows of BF16 values. They are held in half and counted so, and those
    /// that are not leave the experts that much less.
    #[test]
    fn routers_count_what_they_hold() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixture");
        let dir = std::env::temp_dir().join(format!("phoenix-{}-routers", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for e in std::fs::read_dir(&fixture).unwrap() {
            let p = e.unwrap().path();
            std::fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
        }
        let gguf = Gguf::open(&fixture).unwrap();
        let routers = [0, 1].map(|l| gguf.tensor(&format!("blk.{l}.ffn_gate_inp.weight")).unwrap());
        let mut file = std::fs::read(gguf.path()).unwrap();
        for t in routers {
            file[t.offset as usize..][..t.bytes].chunks_exact_mut(4).for_each(|v| v[..2].fill(0));
        }
        std::fs::write(dir.join("model.colibri.gguf"), file).unwrap();
        let half = routers.iter().map(|t| t.bytes as u64 / 2).sum::<u64>();
        let size = |t: &Tensor| (t.bytes + 4096).next_multiple_of(4096) as u64;
        let whole = gguf.tensors().map(size).sum::<u64>() - size(gguf.tensor("token_embd.weight").unwrap());
        assert_eq!(dense_bytes(&gguf), whole - half);
        let o = Options { ram: 1 << 30, context: 600, chunk: 1024, threads: 1, readers: 1 };
        for (dir, kind, missing) in [(&dir, Kind::Bf16, 0), (&fixture, Kind::F32, half)] {
            let m = Model::load(dir, &o).unwrap();
            assert!(m.layers.iter().all(|l| l.router.as_ref().is_some_and(|r| r.kind == kind)));
            assert_eq!(m.budget, o.ram - (whole - half) - missing, "{kind:?}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// With experts, a matrix of eight bits is held in six and counted so, if its rows are whole blocks of them.
    #[test]
    fn eight_bits_are_held_in_six() {
        let family = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/families/qwen35moe.gguf");
        let dir = std::env::temp_dir().join(format!("phoenix-{}-six", std::process::id()));
        crate::import::import(&family, &dir, |_, _| ()).unwrap();
        let before = Gguf::open(&dir).unwrap();
        // the same values in rows of 256: after its name and how many they are, its dimensions
        let (name, mut file) = ("blk.0.attn_qkv.weight", std::fs::read(before.path()).unwrap());
        let at = file.windows(name.len()).position(|w| w == name.as_bytes()).unwrap() + name.len() + 4;
        file[at..][..16].copy_from_slice(&[256u64, 32].map(u64::to_le_bytes).concat());
        std::fs::write(before.path(), &file).unwrap();
        let gguf = Gguf::open(&dir).unwrap();
        let (t, l) = (gguf.tensor(name).unwrap(), Loader { gguf: &gguf, file: sys::open_direct(gguf.path()).unwrap() });
        let w = l.weight(name, 32, 256).unwrap();
        assert_eq!((w.kind, w.data().len()), (Kind::Q6K, 32 * 210));
        let (mut x, mut six, mut buf) = ([0.0; 256], [0; 210], Vec::new());
        for (r, row) in file[t.offset as usize..][..t.bytes].chunks_exact(272).enumerate() {
            k::dequantize(Kind::Q8_0, row, &mut x).unwrap();
            k::q6k(&x, &mut six);
            assert_eq!(w.row(r, &mut buf), six, "row {r}");
        }
        assert_eq!(held(t, gguf.config()), (w.kind, w.data().len()));
        // 8704 bytes of the file and 6720 in memory, with a page to spare and up to a whole one
        assert_eq!(dense_bytes(&before) - dense_bytes(&gguf), 4096);
        // without experts to make room for, as it is
        assert_eq!(held(t, &Config { experts: 0, ..gguf.config().clone() }), (Kind::Q8_0, t.bytes));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What a layer's state lacked when its experts were guessed is counted on the next time.
    #[test]
    fn a_guess_counts_on_what_the_last_one_lacked() {
        let family = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/families/qwen35moe.gguf");
        let dir = std::env::temp_dir().join(format!("phoenix-{}-ahead", std::process::id()));
        crate::import::import(&family, &dir, |_, _| ()).unwrap();
        let m = Model::load(&dir, &Options { ram: 1 << 30, context: 256, ..Options::default() }).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let (c, layer) = (&m.c, &m.layers[1]);
        let known: Vec<f32> = (0..c.hidden).map(|i| (i * 7919 % 101) as f32 / 50.0 - 1.0).collect();
        let whole: Vec<f32> = known.iter().enumerate().map(|(i, x)| x + (i * 104_729 % 97) as f32 / 24.0 - 2.0).collect();
        let router = layer.router.as_ref().unwrap();
        let chosen: Vec<usize> = routes(&normed(&whole, &layer.ffn_norm, c.eps), router, c)[0].iter().map(|e| e.0).collect();

        let mut ahead = Ahead::default();
        assert_ne!(ahead.guess(1, layer, true, known.clone(), c), chosen);
        ahead.arrived(1, &whole);
        assert_eq!(ahead.guess(1, layer, true, known.clone(), c), chosen);
        // without the experts under it something else is lacking
        assert_ne!(ahead.guess(1, layer, false, known.clone(), c), chosen);
        // and what a new pass brings to the layer has nothing to do with a guess of one that stopped
        ahead.guess(1, layer, true, known.clone(), c);
        for l in [0, 1] {
            ahead.arrived(l, &vec![1e6; c.hidden]);
        }
        assert_eq!(ahead.guess(1, layer, true, known, c), chosen);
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

    /// As in Qwen3-Coder's layers, a dimension of the keys stands out. Once it is shared with the queries, a
    /// query at a position has the same product with a key at another.
    #[test]
    fn evened_norms_keep_the_products() {
        let mut norms = [vec![1.5; 128], vec![2.0; 128]];
        norms[1][53] = 8.64;
        let product = |[q_norm, k_norm]: &[Vec<f32>; 2]| -> f32 {
            let head = |norm: &[f32], pos: usize| {
                let mut head: Vec<f32> = (0..128).map(|i| (i * pos % 13) as f32 - 5.0).collect();
                let mut angles = Vec::new();
                k::rope_angles(pos, 128, 1e4, &mut angles);
                k::rms_norm(&mut head, norm, 1e-6);
                k::rope(&mut head, &angles);
                head
            };
            head(q_norm, 900).iter().zip(head(k_norm, 7)).map(|(q, k)| q * k).sum()
        };
        let (before, [q_norm, k_norm]) = (product(&norms), &mut norms);
        even(q_norm, k_norm, 64);
        let largest = |norm: &[f32]| norm.iter().copied().fold(0.0, f32::max);
        assert_eq!([largest(q_norm), largest(k_norm)].map(|w| (100.0 * w).round()), [360.0; 2]);
        let after = product(&norms);
        assert!((after - before).abs() < 1e-5 * before.abs(), "{before} and {after}");
        // nothing to share where a norm is zero
        let mut none = [vec![0.0; 128], vec![2.0; 128]];
        let [q_norm, k_norm] = &mut none;
        even(q_norm, k_norm, 64);
        assert_eq!(none, [vec![0.0; 128], vec![2.0; 128]]);
    }

    #[test]
    fn the_norms_of_a_conversation_in_int8_are_evened() {
        let gguf = Gguf::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixture")).unwrap();
        let (c, l) = (gguf.config(), Loader { gguf: &gguf, file: sys::open_direct(gguf.path()).unwrap() });
        for i in 0..c.layers {
            let [q, k] = l.head_norms(&format!("blk.{i}"), c).unwrap();
            let half = c.rotary / 2;
            let peak = |norm: &[f32], j: usize| norm[j].abs().max(norm[j + half].abs());
            assert!((0..half).all(|j| (peak(&q, j) / peak(&k, j) - 1.0).abs() < 1e-5), "layer {i}: {q:?} and {k:?}");
        }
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

    /// Enough for what was `needed`, and not so much more that the experts miss it.
    fn assert_fits(c: &Config, rows: usize, needed: u64, spare: u64) {
        let aside = scratch(c, rows);
        assert!((needed..needed + spare).contains(&aside), "{:?} in parts of {rows}: {aside} for {needed}", c.arch);
    }

    /// What `serve` held besides the weights, the conversation and the experts, at its peak on macOS
    /// (2026-12-27): nine prompts of 206 to 4571 tokens, while it wrote and while it read in parts of 1024.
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
        for (c, rows, needed) in
            [(&coder, 1, 153_000_000), (&coder, 1024, 270_000_000), (&qwen36, 1, 175_000_000), (&qwen36, 1024, 325_000_000)]
        {
            assert_fits(c, rows, needed, 80_000_000);
        }
        // Qwen3-Coder's keys and values in int8, with two scales a head, in blocks of whole pages; Qwen3.6's in f16
        let (keys, values) = (256 * 4 * (128 + 8), 256 * 4 * 128);
        assert_eq!((keys, values), (17 << 13, 8 << 14));
        assert_eq!(conversation_bytes(&coder, 8192, 1024), 48 * 32 * ((9 << 14) + (8 << 14)));
        let states = conversation_bytes(&qwen36, 0, 1024);
        assert_eq!(conversation_bytes(&qwen36, 8192, 1024) - states, 10 * 8192 * 2 * 2 * 256 * 2);
    }

    /// gemma-4-E4B-it's configuration, as tests/gguf.rs reads it from its header.
    fn gemma_e4b() -> Config {
        use crate::gguf::{Arch, Gemma};
        let local = (0..42).map(|l| l % 6 != 5).collect();
        let gemma =
            Gemma { window: 512, local, own_kv: 24, head_dim_local: 256, theta_local: 1e4, per_layer: 256, softcap: 30.0, codes: false };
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

    /// The same for gemma-4-E4B-it's mobile version, twenty prompts of 151 to 4729 tokens; and 5.5 MB that it keeps
    /// since then of the last tokens (`gemma::Known`).
    #[test]
    fn scratch_holds_what_gemma_needed() {
        let mut c = gemma_e4b();
        for (rows, needed) in [(1, 172_000_000), (1024, 272_000_000)] {
            assert_fits(&c, rows, needed, 80_000_000);
        }
        // the 4 global layers that keep keys and values, 2 heads of 512 halves each for both; and the
        // 20 local ones, rings of 512 + 1024 + 256 positions of 2 heads of 256, and a copy of 511
        assert_eq!(conversation_bytes(&c, 8192, 1024), (4 * 8192 * 2 * 2 * 512 * 2 + 20 * (1792 + 511) * 2 * 2 * 256 * 2) as u64);
        // in int8, a byte for each value, and two scales a head
        c.gemma.as_mut().unwrap().codes = true;
        assert_eq!(conversation_bytes(&c, 8192, 1024), (4 * 8192 * 2 * (2 * 512 + 8) + 20 * (1792 + 511) * 2 * (2 * 256 + 8)) as u64);
    }
}
