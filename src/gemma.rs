//! Gemma 4's layers, as llama.cpp b13660 computes them (src/models/gemma4.cpp). Most attend to the
//! last positions only, and keep those in a ring; a few attend to all of them. The last layers keep
//! no keys of their own and use those of the last layer of their kind that does, so they compute
//! only the rows whose scores are asked for. Each token has an embedding of its own for every
//! layer, which the layer's output takes in, and the scores are capped.

mod drafter;
pub(crate) use drafter::{Drafter, bytes as drafter_bytes};

use crate::gguf::{Config, Kind};
use crate::kernels::{self as k, Activations};
use crate::model::{Embedding, KV_STEP, Loader, Weight, add, float_products, normed};
use crate::sys::{AlignedBuf, Room, bytes_mut};
use crate::team::{Member, Slots, team};
use crate::{Error, Result};
use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::ops::Range;

/// The rows that go through the FFN and the embedding of each layer at once. Their buffers are four
/// times as wide as the hidden state, and a block of rows uses the weights as well as a whole part. A
/// multiple of the 48 rows that the GPU takes (`metal`).
pub(crate) const BLOCK: usize = 288;
/// Values that are not worth the other threads' time.
const SMALL: usize = 1 << 14;
/// The tokens whose own embeddings are kept: 54 % of those that it writes are among so many (`Known`).
const KNOWN: usize = 128;

struct Layer {
    norm: Vec<f32>,
    q: Weight,
    /// The keys, and the values if they are not the keys; none in a layer that uses another's.
    kv: Option<(Weight, Option<Weight>)>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Weight,
    post_attention: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Weight,
    up: Weight,
    down: Weight,
    post_ffw: Vec<f32>,
    /// The layer's own embedding goes in through these.
    inp_gate: Weight,
    proj: Weight,
    post_norm: Vec<f32>,
    scale: f32,
    /// f16 [position][kv head][head_dim]: blocks of KV_STEP positions in a global layer, one ring of
    /// positions in a local one.
    keys: Vec<AlignedBuf>,
    values: Vec<AlignedBuf>,
}

pub(crate) struct Gemma {
    layers: Vec<Layer>,
    /// Each token's embeddings for every layer, a row a token, left in the file.
    per_layer: Embedding,
    model_proj: Weight,
    /// per_layer_proj_norm / sqrt(2)
    proj_norm: Vec<f32>,
    /// How much slower each pair of a global head turns.
    rope_freqs: Vec<f32>,
    /// The positions a local layer keeps.
    ring: usize,
    /// The oldest position that the rings still hold.
    low: usize,
    kept: Option<Kept>,
    /// Whether a weight is Q2_K or Q3_K, whose kernels take the activations rounded by 256 too.
    wide: bool,
    known: Known,
}

/// The embeddings that the tokens asked for last have of their own for every layer, a row a token. Nothing
/// else changes them.
struct Known {
    /// The token of each row, and when it was asked for.
    tokens: Vec<(u32, u64)>,
    rows: Vec<f32>,
    asked: u64,
}

impl Known {
    fn new(rows: usize, cols: usize) -> Known {
        Known { tokens: vec![(u32::MAX, 0); rows], rows: vec![0.0; rows * cols], asked: 0 }
    }

    /// The rows of `ids`, no more than it holds: `make` gives those that it does not know, by their places
    /// in `ids`, which take the room of the ones asked for longest ago.
    fn rows(&mut self, ids: &[u32], make: impl FnOnce(&[usize]) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        let cols = self.rows.len() / self.tokens.len();
        let (mut out, mut new) = (vec![0.0; ids.len() * cols], Vec::new());
        self.asked += 1;
        for (i, (id, out)) in ids.iter().zip(out.chunks_exact_mut(cols)).enumerate() {
            match self.tokens.iter().position(|t| t.0 == *id) {
                Some(at) => {
                    self.tokens[at].1 = self.asked;
                    out.copy_from_slice(&self.rows[at * cols..][..cols]);
                }
                None => new.push(i),
            }
        }
        if !new.is_empty() {
            for (&i, made) in new.iter().zip(make(&new)?.chunks_exact(cols)) {
                let oldest = (0..self.tokens.len()).min_by_key(|&at| self.tokens[at].1).expect("some rows");
                self.tokens[oldest] = (ids[i], self.asked);
                self.rows[oldest * cols..][..cols].copy_from_slice(made);
                out[i * cols..][..cols].copy_from_slice(made);
            }
        }
        Ok(out)
    }
}

/// What the local layers that keep their keys held of the window before `at`, which an answer longer
/// than their rings takes from them: keys and values, f16 [position][kv head][head_dim], a layer.
#[derive(Default)]
struct Kept {
    at: usize,
    layers: Vec<(Vec<f16>, Vec<f16>)>,
}

/// Where each different token of `ids` is first, and which of them each one of `ids` is.
fn once(ids: &[u32]) -> (Vec<usize>, Vec<usize>) {
    let (mut seen, mut places) = (HashMap::new(), Vec::new());
    let mut which = Vec::with_capacity(ids.len());
    for (s, id) in ids.iter().enumerate() {
        which.push(*seen.entry(id).or_insert(places.len()));
        if which[s] == places.len() {
            places.push(s);
        }
    }
    (places, which)
}

/// The positions a local layer keeps: its window and a part of the prompt, and some more to go back.
pub(crate) fn ring(g: &crate::gguf::Gemma, chunk: usize) -> usize {
    g.window + chunk.max(1) + KV_STEP
}

/// Where position `t` is in a layer's keys and values, a position `kv` halves: its buffer, and where
/// in it. A local layer has one ring of `ring` positions.
fn place(ring: usize, local: bool, t: usize, kv: usize) -> (usize, usize) {
    match local {
        true => (0, t % ring * kv),
        false => (t / KV_STEP, t % KV_STEP * kv),
    }
}

/// The halves `part` of every position in `positions`, wherever a layer keeps them.
fn head(bufs: &[AlignedBuf], ring: usize, local: bool, kv: usize, part: Range<usize>, positions: Range<usize>) -> Vec<&[f16]> {
    positions
        .map(|t| {
            let (b, at) = place(ring, local, t, kv);
            &bufs[b].halves()[at..][part.clone()]
        })
        .collect()
}

/// `0..n` in parts of about `some`, and of whole 32s but for the last.
fn in_parts(n: usize, some: usize) -> Vec<Range<usize>> {
    let part = n.div_ceil(((n + some / 2) / some).max(1)).next_multiple_of(32);
    (0..n).step_by(part).map(|t| t..n.min(t + part)).collect()
}

/// Rows of `cols` floats, and the same rows as int8 for the weights that are not of floats.
#[derive(Default)]
struct Input<'a> {
    x: Cow<'a, [f32]>,
    rows: usize,
    cols: usize,
    a: Option<Activations>,
}

/// The few rows that some weights multiply next, as the members of a team write them.
struct Shared {
    floats: Slots,
    codes: k::Rounded,
    /// As `Gemma::wide`: the rounding by 256 is for each member to make, of the floats.
    wide: bool,
}

impl Shared {
    fn new(values: usize, wide: bool) -> Shared {
        Shared { floats: Slots::new(values), codes: k::Rounded::new(values), wide }
    }
    /// Whether the members have to share the floats, for these weights, and whether the codes.
    fn kinds(&self, ws: &[(&Weight, usize)]) -> (bool, bool) {
        let floats = |(w, _): &(&Weight, usize)| w.kind.is_float();
        (self.wide || ws.iter().any(floats), !self.wide && !ws.iter().all(floats))
    }
    /// The values from `at` on, one row after another: whole 32s for weights that are not of floats.
    fn put(&self, ws: &[(&Weight, usize)], at: usize, x: &[f32]) {
        let (floats, codes) = self.kinds(ws);
        if floats {
            self.floats.put(at, x);
        }
        if codes {
            self.codes.put(at, x, ws[0].0.input());
        }
    }
}

impl<'a> Input<'a> {
    /// `x` for the weights `ws`: as int8 too if one of them takes it so, made here and not when it
    /// is first wanted, as products that share it go at once, and one of them that made it while
    /// another waited for it could end up waiting for itself. `wide` as `Gemma::wide`.
    fn new(x: &'a [f32], cols: usize, wide: bool, ws: &[&Weight]) -> Input<'a> {
        let a = ws.iter().any(|w| !w.kind.is_float()).then(|| {
            let mut a = Activations::default();
            match ws[0].input() {
                Some(scale) => a.set_fixed(x, cols, scale),
                None => a.set_with(x, cols, wide),
            }
            a
        });
        Input { x: Cow::Borrowed(x), rows: x.len() / cols, cols, a }
    }
    /// The rows that the members wrote in `from` for the weights `ws`, and all of them have, in the room of
    /// the rows before.
    fn take(&mut self, from: &Shared, rows: usize, cols: usize, ws: &[(&Weight, usize)]) {
        (self.rows, self.cols) = (rows, cols);
        let (floats, codes) = from.kinds(ws);
        let a = self.a.get_or_insert_default();
        if floats {
            let x = self.x.to_mut();
            x.resize(rows * cols, 0.0);
            from.floats.get(0, x);
            if from.wide && ws.iter().any(|(w, _)| !w.kind.is_float()) {
                a.set_with(x, cols, true);
            }
        }
        if codes {
            from.codes.get(rows, cols, ws[0].0.input().is_some(), a);
        }
    }
    /// Rows of w from `first` . every row of x, each row's products together, on this thread: those
    /// of `mul`.
    fn part(&self, w: &Weight, first: usize, y: &mut [f32]) {
        match &self.a {
            _ if w.kind.is_float() => k::floats_rows(y, &self.x, self.cols, w.data(), w.kind, first),
            Some(a) => w.rows(y, a, first),
            None => unreachable!("an input made for weights of floats only"),
        }
    }
    /// y = x . w, for every row of x
    fn mul(&self, w: &Weight) -> Room {
        self.mul_all(&[w]).remove(0)
    }
    /// `mul` for each of some weights, at once: threads done with one take on the others
    fn mul_all(&self, ws: &[&Weight]) -> Vec<Room> {
        match &self.a {
            Some(a) if !ws.iter().any(|w| w.kind.is_float()) => crate::model::products(ws, a),
            _ if ws.len() > 1 => ws.par_iter().map(|w| self.mul(w)).collect(),
            _ => vec![float_products(ws[0], &self.x, self.cols)],
        }
    }
}

/// A few rows' keys and values in a layer, in f16 as the conversation keeps them.
type NewKv = (Vec<f16>, Vec<f16>);

/// The rows of each weight of `ws` . the few rows of `input`, one of these after another from the
/// weight's place in `into`: in parts of `k::GRAIN` rows that the team shares.
fn products(m: &Member, input: &Input, ws: &[(&Weight, usize)], into: &Slots) {
    let n = input.rows;
    let parts: Vec<usize> = ws.iter().map(|(w, _)| w.rows.div_ceil(k::GRAIN)).collect();
    let mut y = [0.0; k::FEW * k::GRAIN];
    m.share(parts.iter().sum(), |mut t| {
        let mut i = 0;
        while t >= parts[i] {
            t -= parts[i];
            i += 1;
        }
        let ((w, at), first) = (ws[i], t * k::GRAIN);
        let y = &mut y[..n * k::GRAIN.min(w.rows - first)];
        input.part(w, first, y);
        into.put_rows(at + first, w.rows, y, n);
    });
}

impl Gemma {
    pub(crate) fn load(l: &Loader, c: &Config, chunk: usize) -> Result<Gemma> {
        let g = c.gemma.as_ref().expect("a Gemma");
        let (d, p) = (c.hidden, g.per_layer);
        let some = |name: &str| l.gguf.tensor(name).is_ok();
        let layer = |i: usize| -> Result<Layer> {
            let n = |s: &str| format!("blk.{i}.{s}.weight");
            let (hd, own) = (c.head_dim_of(i), i < g.own_kv);
            let (heads, kv) = (c.heads * hd, c.kv_heads * hd);
            let keys = match own {
                false => None,
                true => Some((l.weight(&n("attn_k"), kv, d)?, some(&n("attn_v")).then(|| l.weight(&n("attn_v"), kv, d)).transpose()?)),
            };
            // as wide as the file says, which may differ between layers
            let ffn = l.gguf.tensor(&n("ffn_gate"))?.rows;
            Ok(Layer {
                norm: l.floats(&n("attn_norm"), 1, d)?,
                q: l.weight(&n("attn_q"), heads, d)?,
                kv: keys,
                q_norm: l.floats(&n("attn_q_norm"), 1, hd)?,
                k_norm: if own { l.floats(&n("attn_k_norm"), 1, hd)? } else { Vec::new() },
                out: l.weight(&n("attn_output"), d, heads)?,
                post_attention: l.floats(&n("post_attention_norm"), 1, d)?,
                ffn_norm: l.floats(&n("ffn_norm"), 1, d)?,
                gate: l.weight(&n("ffn_gate"), ffn, d)?,
                up: l.weight(&n("ffn_up"), ffn, d)?,
                down: l.weight(&n("ffn_down"), d, ffn)?,
                post_ffw: l.floats(&n("post_ffw_norm"), 1, d)?,
                inp_gate: l.weight(&n("inp_gate"), p, d)?,
                proj: l.weight(&n("proj"), d, p)?,
                post_norm: l.floats(&n("post_norm"), 1, d)?,
                scale: if some(&n("layer_output_scale")) { l.floats(&n("layer_output_scale"), 1, 1)?[0] } else { 1.0 },
                keys: Vec::new(),
                values: Vec::new(),
            })
        };
        let layers = (0..c.layers).map(layer).collect::<Result<Vec<_>>>()?;
        let mut proj_norm = l.floats("per_layer_proj_norm.weight", 1, p)?;
        proj_norm.iter_mut().for_each(|w| *w *= 1.0 / 2f32.sqrt());
        let rope_freqs = if some("rope_freqs.weight") { l.floats("rope_freqs.weight", 1, c.rotary / 2)? } else { Vec::new() };
        let model_proj = l.weight("per_layer_model_proj.weight", c.layers * p, d)?;
        // the weights that multiply the same rows round them once for all
        let alike = |ws: &[Option<&Weight>]| ws.iter().flatten().all(|w| ws[0].is_some_and(|first| first.input() == w.input()));
        for (i, l) in layers.iter().enumerate() {
            let (key, value) = l.kv.as_ref().map_or((None, None), |(k, v)| (Some(k), v.as_ref()));
            if !alike(&[Some(&l.q), key, value]) || !alike(&[Some(&l.gate), Some(&l.up)]) {
                return Err(Error::Unsupported(format!("layer {i}: weights that round the same input otherwise")));
            }
        }
        let q23 = |w: &Weight| matches!(w.kind, Kind::Q2K | Kind::Q3K);
        let wide = q23(&model_proj)
            || layers.iter().any(|l| {
                let kv = l.kv.iter().flat_map(|(k, v)| std::iter::once(k).chain(v));
                [&l.q, &l.out, &l.gate, &l.up, &l.down, &l.inp_gate, &l.proj].into_iter().chain(kv).any(q23)
            });
        Ok(Gemma {
            layers,
            per_layer: l.in_file("per_layer_token_embd.weight", c.vocab, c.layers * p)?,
            model_proj,
            proj_norm,
            rope_freqs,
            ring: ring(g, chunk),
            low: 0,
            kept: None,
            wide,
            known: Known::new(KNOWN, c.layers * p),
        })
    }

    /// Room for `len` positions in the global layers; the local ones have their rings.
    pub(crate) fn reserve(&mut self, c: &Config, len: usize) -> Result<()> {
        let g = c.gemma.as_ref().expect("a Gemma");
        let steps = len.div_ceil(KV_STEP);
        for (i, layer) in self.layers.iter_mut().enumerate().take(g.own_kv) {
            let position = c.kv_heads * c.head_dim_of(i) * 2;
            let (blocks, bytes) = if g.local[i] { (1, self.ring * position) } else { (steps, KV_STEP * position) };
            for b in [&mut layer.keys, &mut layer.values] {
                b.truncate(blocks);
                while b.len() < blocks {
                    b.push(AlignedBuf::new(bytes).map_err(|e| Error::OutOfMemory(format!("the conversation: {e}")))?);
                }
            }
        }
        Ok(())
    }

    /// Copies the local layers' keys and values of the window before `at`, for `rewind` to go back
    /// there once a longer answer has taken them from the rings.
    pub(crate) fn keep(&mut self, c: &Config, at: usize) {
        let g = c.gemma.as_ref().expect("a Gemma");
        let from = at.saturating_sub(g.window - 1);
        let mut kept = self.kept.take().unwrap_or_default();
        let locals: Vec<_> = self.layers.iter().enumerate().take(g.own_kv).filter(|&(i, _)| g.local[i]).collect();
        kept.layers.resize_with(locals.len(), Default::default);
        for ((i, layer), (keys, values)) in locals.into_iter().zip(&mut kept.layers) {
            let kv = c.kv_heads * c.head_dim_of(i);
            for (copy, bufs) in [(keys, &layer.keys), (values, &layer.values)] {
                copy.clear();
                copy.reserve_exact((at - from) * kv);
                head(bufs, self.ring, true, kv, 0..kv, from..at).into_iter().for_each(|h| copy.extend_from_slice(h));
            }
        }
        kept.at = at;
        self.kept = Some(kept);
    }

    /// Where the copy that `keep` made is, and the oldest position in the rings.
    pub(crate) fn place(&self) -> (Option<usize>, usize) {
        (self.kept.as_ref().map(|k| k.at), self.low)
    }

    /// What `place` gave, for a conversation to be put here, and the room for its copy.
    pub(crate) fn set_place(&mut self, c: &Config, (kept, low): (Option<usize>, usize)) {
        let g = c.gemma.as_ref().expect("a Gemma");
        self.low = low;
        let mut copy = self.kept.take().unwrap_or_default();
        copy.layers.resize_with((0..g.own_kv).filter(|&i| g.local[i]).count(), Default::default);
        self.kept = kept.map(|at| {
            copy.at = at;
            for (i, (keys, values)) in (0..g.own_kv).filter(|&i| g.local[i]).zip(&mut copy.layers) {
                let len = at.min(g.window - 1) * c.kv_heads * c.head_dim_of(i);
                for copy in [keys, values] {
                    copy.resize(len, f16::ZERO);
                }
            }
            copy
        });
    }

    /// The memory of the conversation: that of the rings and their copy, and the blocks of the
    /// global layers.
    pub(crate) fn memory<'a>(&'a mut self, c: &Config, rings: &mut Vec<&'a mut [u8]>, blocks: &mut Vec<&'a mut [AlignedBuf]>) {
        let g = c.gemma.as_ref().expect("a Gemma");
        for (i, layer) in self.layers.iter_mut().enumerate().take(g.own_kv) {
            for bufs in [&mut layer.keys, &mut layer.values] {
                if g.local[i] {
                    rings.extend(bufs.iter_mut().map(|b| &mut b[..]));
                } else {
                    blocks.push(bufs);
                }
            }
        }
        for (keys, values) in self.kept.iter_mut().flat_map(|k| &mut k.layers) {
            rings.extend([bytes_mut(keys), bytes_mut(values)]);
        }
    }

    /// Goes back to the first `len` positions if the rings still hold the window before them; to
    /// where `keep` copied it, if that is not after them; to the start if not. Where it went.
    pub(crate) fn rewind(&mut self, c: &Config, len: usize) -> usize {
        let g = c.gemma.as_ref().expect("a Gemma");
        if len.saturating_sub(g.window - 1) >= self.low {
            return len;
        }
        let Some(kept) = self.kept.as_ref().filter(|k| k.at <= len) else {
            self.low = 0;
            return 0;
        };
        let from = kept.at.saturating_sub(g.window - 1);
        let locals = self.layers.iter_mut().enumerate().take(g.own_kv).filter(|(i, _)| g.local[*i]);
        for ((i, layer), (keys, values)) in locals.zip(&kept.layers) {
            let kv = c.kv_heads * c.head_dim_of(i);
            for (copy, bufs) in [(keys, &mut layer.keys), (values, &mut layer.values)] {
                for (t, h) in (from..kept.at).zip(copy.chunks_exact(kv)) {
                    let (b, at) = place(self.ring, true, t, kv);
                    bufs[b].halves_mut()[at..][..kv].copy_from_slice(h);
                }
            }
        }
        self.low = from;
        kept.at
    }

    /// The angles that position `t` turns the heads of the local layers by, or of the global ones.
    fn angles(&self, c: &Config, local: bool, t: usize) -> Vec<(f32, f32)> {
        let (g, mut a) = (c.gemma.as_ref().expect("a Gemma"), Vec::new());
        match local {
            true => k::rope_angles_with(t, g.head_dim_local, g.theta_local, &[], &mut a),
            false => k::rope_angles_with(t, c.rotary, c.theta, &self.rope_freqs, &mut a),
        }
        a
    }

    /// The layers over a part of a conversation: `ids` after `pos` tokens, with `x` their rows of
    /// the embedding; `output` holds it, for `Embedding::rows`. What the last layer gives for the
    /// last `outputs` rows, or None if `stop` said so.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &mut self,
        c: &Config,
        output: &Weight,
        ids: &[u32],
        mut x: Vec<f32>,
        pos: usize,
        outputs: usize,
        stop: &mut (dyn FnMut() -> bool + Send),
    ) -> Result<Option<Vec<f32>>> {
        let g = c.gemma.as_ref().expect("a Gemma");
        let (d, p, rows, all, wide) = (c.hidden, g.per_layer, ids.len(), c.layers * g.per_layer, self.wide);
        if pos.saturating_sub(g.window - 1) < self.low {
            return Err(Error::Format(format!("the local layers no longer hold the positions before {pos}")));
        }
        // the part's keys must not overwrite those that its first row attends to
        if rows > self.ring - g.window + 1 {
            return Err(Error::Format(format!("{rows} tokens at once do not fit beside the local layers' window")));
        }
        self.low = self.low.max((pos + rows).saturating_sub(self.ring));
        // the positions it copied may get other tokens
        if self.kept.as_ref().is_some_and(|k| pos < k.at) {
            self.kept = None;
        }
        let scale = (d as f32).sqrt();
        // a row alone, as in writing, is less work than handing it to the other threads
        x.par_iter_mut().with_min_len(SMALL).for_each(|v| *v *= scale);

        // what the tokens at these places have of their own for every layer, a block at a time: the
        // table's rows, and x's projected. A token has the same wherever it is
        let (table, s) = ((p as f32).sqrt() / 2f32.sqrt(), 1.0 / (d as f32).sqrt());
        let own = |places: &[usize]| -> Result<Vec<f32>> {
            let (mut ple, tokens) = (vec![0.0; places.len() * all], places.iter().map(|&s| ids[s]).collect::<Vec<_>>());
            let project = |places: &[usize]| {
                let mut some = Vec::with_capacity(places.len() * d);
                places.iter().for_each(|&s| some.extend_from_slice(&x[s * d..][..d]));
                let mut projected = Input::new(&some, d, wide, &[&self.model_proj]).mul(&self.model_proj);
                projected.par_chunks_exact_mut(p).with_min_len(SMALL / p).for_each(|q| k::rms_norm(q, &self.proj_norm, c.eps / (s * s)));
                projected
            };
            // the table's rows come from the disk while the first block is projected: a row alone, as
            // in writing, waits for the disk otherwise
            let first = || project(&places[..places.len().min(BLOCK)]);
            let (read, first) = rayon::join(|| self.per_layer.rows(output, &tokens, &mut ple), first);
            read?;
            let mut first = Some(first);
            for (ple, places) in ple.chunks_mut(BLOCK * all).zip(places.chunks(BLOCK)) {
                let projected = first.take().unwrap_or_else(|| project(places));
                ple.par_iter_mut().zip(&*projected).with_min_len(SMALL).for_each(|(e, q)| *e = q + *e * table);
            }
            Ok(ple)
        };
        // in writing, those of the tokens of late are kept; a text has most of its tokens several times
        let (ple, which) = match rows <= k::FEW {
            true => (self.known.rows(ids, own)?, Vec::new()),
            false => {
                let (places, which) = once(ids);
                (own(&places)?, which)
            }
        };

        // the angles of each row's position, in the local layers and in the global ones
        let angles = |local: bool| -> Vec<Vec<(f32, f32)>> { (pos..pos + rows).map(|t| self.angles(c, local, t)).collect() };
        let (local_angles, global_angles) = (angles(true), angles(false));

        if rows <= k::FEW {
            if stop() {
                return Ok(None);
            }
            let (x, new) = self.few(c, x, &ple, outputs, pos, [&global_angles, &local_angles]);
            for (l, (keys, values)) in new.into_iter().enumerate().filter_map(|(l, kv)| kv.map(|kv| (l, kv))) {
                let kv = c.kv_heads * c.head_dim_of(l);
                for (t, (key, value)) in (pos..).zip(keys.chunks_exact(kv).zip(values.chunks_exact(kv))) {
                    let (b, at) = place(self.ring, g.local[l], t, kv);
                    self.layers[l].keys[b].halves_mut()[at..][..kv].copy_from_slice(key);
                    self.layers[l].values[b].halves_mut()[at..][..kv].copy_from_slice(value);
                }
            }
            return Ok(Some(if outputs == 0 { Vec::new() } else { x }));
        }

        // x's rows are the last of the part from here on, all but in the layers that keep no keys
        let (mut first, ring) = (0, self.ring);
        for l in 0..c.layers {
            if stop() {
                return Ok(None);
            }
            if l == g.own_kv {
                if outputs == 0 {
                    return Ok(Some(Vec::new()));
                }
                first = rows - outputs.min(rows);
                x.drain(..first * d);
            }
            let (hd, local, n) = (c.head_dim_of(l), g.local[l], rows - first);
            let angles = if local { &local_angles[first..] } else { &global_angles[first..] };
            let layer = &mut self.layers[l];
            let ws: Vec<&Weight> =
                std::iter::once(&layer.q).chain(layer.kv.iter().flat_map(|(k, v)| std::iter::once(k).chain(v))).collect();
            let heads = |m: &mut [f32], per_row: usize, norm: &[f32]| {
                m.par_chunks_exact_mut(per_row * hd).with_min_len(16).zip(angles).for_each(|(m, angles)| {
                    for h in m.chunks_exact_mut(hd) {
                        k::rms_norm(h, norm, c.eps);
                        k::rope(h, angles);
                    }
                })
            };
            // the queries, and the keys and values of the layers that have theirs; from here on, each
            // thing goes as soon as it has been used, as they are large
            let mut made = Input::new(&normed(&x, &layer.norm, c.eps), d, wide, &ws).mul_all(&ws).into_iter();
            let mut q = made.next().expect("the queries");
            heads(&mut q, c.heads, &layer.q_norm);
            if let Some(mut key) = made.next() {
                // the keys' projection, before their norm and turn, if there are no values
                let mut value = made.next().unwrap_or_else(|| {
                    let mut value = Room::new(key.len());
                    value.copy_from_slice(&key);
                    value
                });
                heads(&mut key, c.kv_heads, &layer.k_norm);
                let ones = vec![1.0; hd];
                value.par_chunks_exact_mut(hd).with_min_len(SMALL / hd).for_each(|v| k::rms_norm(v, &ones, c.eps));
                let kv = c.kv_heads * hd;
                for s in 0..n {
                    let (b, at) = place(ring, local, pos + first + s, kv);
                    layer.keys[b].halves_mut()[at..][..kv].convert_from_f32_slice(&key[s * kv..][..kv]);
                    layer.values[b].halves_mut()[at..][..kv].convert_from_f32_slice(&value[s * kv..][..kv]);
                }
            }
            let attended = self.attend(c, l, &q, pos + first, n);
            drop(q);
            let layer = &self.layers[l];
            let o = Input::new(&attended, c.heads * hd, wide, &[&layer.out]).mul(&layer.out);
            drop(attended);
            add(&mut x, &normed(&o, &layer.post_attention, c.eps));
            drop(o);

            for (b, x) in x.chunks_mut(BLOCK * d).enumerate() {
                let f = normed(x, &layer.ffn_norm, c.eps);
                let input = Input::new(&f, d, wide, &[&layer.gate, &layer.up]);
                let ints = !layer.gate.kind.is_float() && !layer.up.kind.is_float();
                let inner: Room = match &input.a {
                    // one row, as in writing: each part of gate's outputs, of up's and their product
                    // at once, with no pass over them and no wait between them
                    Some(a) if f.len() == d && ints => {
                        let mut inner = Room::new(layer.gate.rows);
                        layer.gate.matvec_then(&mut inner, a, |first, g| {
                            let mut u = [0.0; k::GRAIN];
                            layer.up.rows(&mut u[..g.len()], a, first);
                            k::gelu_mul(g, &u[..g.len()]);
                        });
                        inner
                    }
                    _ => {
                        let mut made = input.mul_all(&[&layer.gate, &layer.up]);
                        let (up, mut inner) = (made.remove(1), made.remove(0));
                        inner.par_chunks_mut(1024).zip(up.par_chunks(1024)).for_each(|(g, u)| k::gelu_mul(g, u));
                        inner
                    }
                };
                drop(input);
                drop(f);
                let y = Input::new(&inner, layer.gate.rows, wide, &[&layer.down]).mul(&layer.down);
                drop(inner);
                add(x, &normed(&y, &layer.post_ffw, c.eps));

                let (mut e, at) = (Input::new(x, d, wide, &[&layer.inp_gate]).mul(&layer.inp_gate), first + b * BLOCK);
                e.par_chunks_exact_mut(p).enumerate().for_each(|(s, e)| {
                    k::gelu(e);
                    e.iter_mut().zip(&ple[which[at + s] * all + l * p..][..p]).for_each(|(e, t)| *e *= t);
                });
                let y = Input::new(&e, p, wide, &[&layer.proj]).mul(&layer.proj);
                add(x, &normed(&y, &layer.post_norm, c.eps));
                x.par_iter_mut().with_min_len(SMALL).for_each(|v| *v *= layer.scale);
            }
        }
        Ok(Some(x))
    }

    /// `run`'s layers over up to `k::FEW` rows from `pos`, as in writing, by a team of the pool's
    /// threads: each takes parts of every product as it is free, and does on its own what is between
    /// products, which is little, so that none waits for one doing it. The rows' keys and values, in
    /// f16, are not written in the conversation but given back, a layer that keeps them each;
    /// attention takes them after the positions before. `angles`: each row's in the global layers,
    /// and in the local ones. The same bits as the layers over a part.
    fn few(
        &self,
        c: &Config,
        x: Vec<f32>,
        ple: &[f32],
        outputs: usize,
        pos: usize,
        angles: [&[Vec<(f32, f32)>]; 2],
    ) -> (Vec<f32>, Vec<Option<NewKv>>) {
        let g = c.gemma.as_ref().expect("a Gemma");
        let (d, p, wide, ring) = (c.hidden, g.per_layer, self.wide, self.ring);
        let (rows, all) = (x.len() / d, c.layers * p);
        let widest = (0..c.layers).map(|l| c.head_dim_of(l)).max().unwrap_or(0);
        let inner_rows = self.layers.iter().map(|l| l.gate.rows).max().unwrap_or(0);
        let longest = d.max(p).max(c.heads * widest);
        // what the members write in parts and read whole: queries, keys and values; the products as wide
        // as x; and the rows that the weights multiply next, those inside the FFN and the layer's own
        // embedding apart, as some still read the ones before when others write them
        let qkv = Slots::new(rows * (c.heads + 2 * c.kv_heads) * widest);
        let wide_x = Slots::new(rows * d);
        let (next, inner) = (Shared::new(rows * longest, wide), Shared::new(rows * inner_rows.max(p), wide));
        // of so few rows that the members share each one's attention
        let some = rows.min((rayon::current_num_threads() - 1) / c.kv_heads);
        let scores = Slots::new(some * c.heads * (pos + rows));
        // the layers that keep no keys are left out if no scores are asked for
        let layers = if outputs == 0 { g.own_kv } else { c.layers };
        let mut done = team(|m| {
            // of x's rows, only this member's go on from layer to layer: the steps of each row by itself,
            // its norms, its sums and its rounding, are one member's
            let mut x = x.clone();
            let mut new: Vec<Option<NewKv>> = vec![None; c.layers];
            // made once for the step and not for each layer: four threads making and dropping them
            // layer after layer left the allocator holding 100 MB more
            let (mut q, mut h) = (vec![0.0; rows * c.heads.next_multiple_of(4) * widest], vec![0.0; longest]);
            let (mut input, mut held, mut mixed) = (Input::default(), Vec::new(), Vec::new());
            let (mut gated, mut upped) = ([0.0; k::FEW * k::GRAIN], [0.0; k::FEW * k::GRAIN]);
            // the rows that go on are the last `n`: all but in the layers that keep no keys
            let mut n = rows;
            for (l, layer) in self.layers.iter().enumerate().take(layers) {
                if l == g.own_kv {
                    n = outputs.min(rows);
                    x.drain(..(rows - n) * d);
                }
                let (hd, local, skip) = (c.head_dim_of(l), g.local[l], rows - n);
                let (angles, qn, kv) = (&angles[local as usize][skip..], c.heads * hd, c.kv_heads * hd);
                let heads = |m: &mut [f32], norm: &[f32]| {
                    for (m, angles) in m.chunks_exact_mut(m.len() / n).zip(angles) {
                        for h in m.chunks_exact_mut(hd) {
                            k::rms_norm(h, norm, c.eps);
                            k::rope(h, angles);
                        }
                    }
                };
                let mine = || m.mine(rows).filter_map(|s| s.checked_sub(skip));
                // adds row s of the last product to x's, after its norm
                let add = |x: &mut [f32], h: &mut [f32], s: usize, norm: &[f32]| {
                    wide_x.get(s * d, h);
                    k::rms_norm(h, norm, c.eps);
                    x.iter_mut().zip(h).for_each(|(x, h)| *x += *h);
                };

                let mut ws = vec![(&layer.q, 0)];
                if let Some((wk, wv)) = &layer.kv {
                    ws.push((wk, n * qn));
                    ws.extend(wv.as_ref().map(|w| (w, n * (qn + kv))));
                }
                for s in mine() {
                    let h = &mut h[..d];
                    h.copy_from_slice(&x[s * d..][..d]);
                    k::rms_norm(h, &layer.norm, c.eps);
                    next.put(&ws, s * d, h);
                }
                m.wait();
                input.take(&next, n, d, &ws);
                products(m, &input, &ws, &qkv);
                if let Some((_, wv)) = &layer.kv {
                    let (mut key, mut value) = (vec![0.0; n * kv], vec![0.0; n * kv]);
                    qkv.get(n * qn, &mut key);
                    // the keys' projection, before their norm and turn, if there are no values
                    match wv {
                        Some(_) => qkv.get(n * (qn + kv), &mut value),
                        None => value.copy_from_slice(&key),
                    }
                    heads(&mut key, &layer.k_norm);
                    let ones = vec![1.0; hd];
                    value.chunks_exact_mut(hd).for_each(|v| k::rms_norm(v, &ones, c.eps));
                    let half = |v: &[f32]| {
                        let mut h = vec![f16::ZERO; v.len()];
                        h.convert_from_f32_slice(v);
                        h
                    };
                    new[l] = Some((half(&key), half(&value)));
                }

                let src = c.kv_source(l);
                let (keys, values) = new[src].as_ref().expect("the keys of this layer or one before");
                let sees = |s: usize| if local { (pos + s + 1).saturating_sub(g.window) } else { 0 }..pos + s + 1;
                // `part` of the keys, or of the values, at the positions `t`
                let view = |of_keys: bool, part: Range<usize>, t: Range<usize>| {
                    let (bufs, new) = if of_keys { (&self.layers[src].keys, keys) } else { (&self.layers[src].values, values) };
                    let mut seen = head(bufs, ring, local, kv, part.clone(), t.start.min(pos)..t.end.min(pos));
                    seen.extend((t.start.max(pos)..t.end.max(pos)).map(|t| &new[(t - pos) * kv..][part.clone()]));
                    seen
                };
                // attention: a part is a row's queries that share keys, with one member from their norm to the
                // rounding of what they give. If there are fewer than members, the positions that each sees go
                // in parts, and then the values' columns
                let (per, parts, ws) = (c.heads / c.kv_heads, n * c.kv_heads, [(&layer.out, 0)]);
                let fours = per.next_multiple_of(4);
                // the scores of part `i` at the positions `t`, the queries filled up to whole fours
                let score = |i: usize, t: Range<usize>, q: &mut [f32], held: &mut Vec<f32>| {
                    let (h, s, q) = (i / n, i % n, &mut q[..fours * hd]);
                    let (asked, rest) = q.split_at_mut(per * hd);
                    qkv.get((s * c.kv_heads + h) * per * hd, asked);
                    for q in asked.chunks_exact_mut(hd) {
                        k::rms_norm(q, &layer.q_norm, c.eps);
                        k::rope(q, &angles[s]);
                    }
                    rest.fill(0.0);
                    held.resize(fours * t.len(), 0.0);
                    k::score4(held, q, &view(true, h * hd..h * hd + hd, t), hd, 1.0);
                };
                // what its scores, which `held` has, give of the columns `r`
                let give = |i: usize, r: Range<usize>, held: &mut [f32], mixed: &mut Vec<f32>| {
                    let (h, s, some) = (i / n, i % n, r.len());
                    let see = sees(skip + s);
                    held.chunks_exact_mut(see.len()).for_each(k::softmax);
                    mixed.resize(fours * some, 0.0);
                    k::mix4(mixed, held, &view(false, h * hd + r.start..h * hd + r.end, see), some);
                    let at = (s * c.kv_heads + h) * per * hd + r.start;
                    match some == hd {
                        true => next.put(&ws, at, &mixed[..per * hd]),
                        false => mixed.chunks_exact(some).take(per).enumerate().for_each(|(i, o)| next.put(&ws, at + i * hd, o)),
                    }
                };
                if parts >= m.members() {
                    m.share(parts, |i| {
                        score(i, sees(skip + i % n), &mut q, &mut held);
                        give(i, 0..hd, &mut held, &mut mixed);
                    });
                } else {
                    let longest = sees(rows - 1).len();
                    let (some, columns) = (in_parts(longest, 256).len(), in_parts(hd, 128));
                    m.share(parts * some, |t| {
                        let (i, t, see) = (t / some, t % some, sees(skip + t / some % n));
                        if let Some(t) = in_parts(see.len(), 256).get(t) {
                            score(i, see.start + t.start..see.start + t.end, &mut q, &mut held);
                            for (q, s) in held.chunks_exact(t.len()).take(per).enumerate() {
                                scores.put((i * per + q) * longest + t.start, s);
                            }
                        }
                    });
                    m.share(parts * columns.len(), |t| {
                        let (i, r) = (t / columns.len(), columns[t % columns.len()].clone());
                        let len = sees(skip + i % n).len();
                        held.clear();
                        held.resize(fours * len, 0.0);
                        for (q, s) in held.chunks_exact_mut(len).take(per).enumerate() {
                            scores.get((i * per + q) * longest, s);
                        }
                        give(i, r, &mut held, &mut mixed);
                    });
                }
                input.take(&next, n, qn, &ws);
                products(m, &input, &ws, &wide_x);

                // the FFN: each part of gate's outputs, of up's, their product and its rounding at once
                let (ws, down, wr) = ([(&layer.gate, 0), (&layer.up, 0)], [(&layer.down, 0)], layer.gate.rows);
                for s in mine() {
                    let (x, h) = (&mut x[s * d..][..d], &mut h[..d]);
                    add(x, h, s, &layer.post_attention);
                    h.copy_from_slice(x);
                    k::rms_norm(h, &layer.ffn_norm, c.eps);
                    next.put(&ws, s * d, h);
                }
                m.wait();
                input.take(&next, n, d, &ws);
                m.share(wr.div_ceil(k::GRAIN), |t| {
                    let first = t * k::GRAIN;
                    let part = k::GRAIN.min(wr - first);
                    let (g, u) = (&mut gated[..n * part], &mut upped[..n * part]);
                    input.part(&layer.gate, first, g);
                    input.part(&layer.up, first, u);
                    k::gelu_mul(g, u);
                    for s in 0..n {
                        let row: [f32; k::GRAIN] = std::array::from_fn(|i| g[i * n + s]);
                        inner.put(&down, s * wr + first, &row[..part]);
                    }
                });
                input.take(&inner, n, wr, &down);
                products(m, &input, &down, &wide_x);

                // the layer's own embedding
                let (ws, proj) = ([(&layer.inp_gate, 0)], [(&layer.proj, 0)]);
                for s in mine() {
                    let x = &mut x[s * d..][..d];
                    add(x, &mut h[..d], s, &layer.post_ffw);
                    next.put(&ws, s * d, x);
                }
                m.wait();
                input.take(&next, n, d, &ws);
                m.share(p.div_ceil(k::GRAIN), |t| {
                    let first = t * k::GRAIN;
                    let part = k::GRAIN.min(p - first);
                    let g = &mut gated[..n * part];
                    input.part(&layer.inp_gate, first, g);
                    for s in 0..n {
                        let mut row: [f32; k::GRAIN] = std::array::from_fn(|i| if i < part { g[i * n + s] } else { 0.0 });
                        k::gelu(&mut row);
                        row.iter_mut().zip(&ple[(skip + s) * all + l * p + first..][..part]).for_each(|(t, w)| *t *= w);
                        inner.put(&proj, s * p + first, &row[..part]);
                    }
                });
                input.take(&inner, n, p, &proj);
                products(m, &input, &proj, &wide_x);
                for s in mine() {
                    let x = &mut x[s * d..][..d];
                    add(x, &mut h[..d], s, &layer.post_norm);
                    x.iter_mut().for_each(|v| *v *= layer.scale);
                }
            }
            (x, new)
        });
        // each row from its member
        let skip = rows - done[0].0.len() / d;
        let x = (skip..rows).flat_map(|s| &done[s % done.len()].0[(s - skip) * d..][..d]).copied().collect();
        (x, done.swap_remove(0).1)
    }

    /// Layer `l`'s queries `q`, of the `n` positions from `first`, over the keys and values that it
    /// uses: its own, or another's. The scale is 1: the norms of queries and keys do its work.
    fn attend(&self, c: &Config, l: usize, q: &[f32], first: usize, n: usize) -> Vec<f32> {
        let g = c.gemma.as_ref().expect("a Gemma");
        let (hd, local, src) = (c.head_dim_of(l), g.local[l], &self.layers[c.kv_source(l)]);
        // a local layer sees its window: the 511 positions before, and its own
        let window = if local { g.window } else { usize::MAX };
        let positions = (first + 1).saturating_sub(window)..first + n;
        let view = |bufs, h| head(bufs, self.ring, local, c.kv_heads * hd, h * hd..h * hd + hd, positions.clone());
        let keys: Vec<_> = (0..c.kv_heads).map(|h| view(&src.keys, h)).collect();
        let values: Vec<_> = (0..c.kv_heads).map(|h| view(&src.values, h)).collect();
        k::attention(q, &keys, &values, 1.0, n, window)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_token_once() {
        assert_eq!(once(&[7, 3, 7, 7, 9, 3]), (vec![0, 1, 4], vec![0, 1, 0, 0, 2, 1]));
        assert_eq!(once(&[]), (vec![], vec![]));
    }

    /// The rows of the tokens asked for last are not made again, and each token gets its own.
    #[test]
    fn the_last_tokens_are_known() {
        let mut known = Known::new(3, 2);
        let mut made = |ids: &[u32]| {
            let mut made = Vec::new();
            let row = |id: u32| [id as f32, 0.5 - id as f32];
            let rows = known.rows(ids, |new| {
                made.extend(new.iter().map(|&s| ids[s]));
                Ok(made.iter().flat_map(|&id| row(id)).collect())
            });
            assert_eq!(rows.unwrap(), ids.iter().flat_map(|&id| row(id)).collect::<Vec<_>>());
            made
        };
        assert_eq!(made(&[7, 0]), [7, 0]);
        assert_eq!(made(&[0, 5, 7]), [5]);
        // 0 and 7 were asked for before 9 took the place of 5
        assert!(made(&[7, 0]).is_empty());
        assert_eq!(made(&[9]), [9]);
        assert!(made(&[0, 7, 9]).is_empty());
        assert_eq!(made(&[5, 5, 9]), [5, 5]);
        assert!(made(&[9, 5]).is_empty());
        // what could not be made is not known
        assert!(known.rows(&[1], |_| Err(Error::Format("no disk".into()))).is_err());
        assert_eq!(known.rows(&[1], |_| Ok(vec![1.0, 2.0])).unwrap(), [1.0, 2.0]);
    }

    /// The rows that the members write in parts give the products of the same rows made whole: for
    /// weights of floats, of int8, of both kinds at once, and for those that take the rounding by 256;
    /// and as well in the room of other rows, wider or fewer.
    #[test]
    fn rows_written_in_parts_are_those_rows() {
        let mut seed = 7u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 * 1e-6 - 8.0
        };
        let mut weight = |kind: Kind, cols: usize| {
            let mut bytes: Vec<u8> = (0..32 * kind.row_bytes(cols).unwrap()).map(|_| random().to_bits() as u8).collect();
            if kind.is_float() {
                bytes.chunks_exact_mut(4).for_each(|b| b.copy_from_slice(&random().to_le_bytes()));
            }
            Weight::of(kind, 32, &bytes)
        };
        use Kind::*;
        let cases: [(&[Kind], usize); 7] =
            [(&[F32], 8), (&[Q4K, Q6K], 512), (&[Q8_0], 96), (&[Q8_0], 64), (&[Q4K, F32], 256), (&[Q3K, Q4K], 512), (&[Q3K, F32], 256)];
        let cases = cases.map(|(kinds, cols)| (kinds.iter().map(|&kind| weight(kind, cols)).collect::<Vec<_>>(), cols));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        for wide in [false, true] {
            let cases: Vec<_> = cases.iter().filter(|(ws, _)| wide || ws.iter().all(|w| w.kind != Q3K)).collect();
            let shared = Shared::new(8 * 512, wide);
            pool.install(|| {
                team(|m| {
                    let mut input = Input::default();
                    for (i, (ws, cols)) in cases.iter().enumerate() {
                        for n in [4, 1, 8] {
                            let x: Vec<f32> = (0..n * cols).map(|j| ((i * n + j) * 7919 % 2001) as f32 * 1e-3 - 1.0).collect();
                            let ws: Vec<(&Weight, usize)> = ws.iter().map(|w| (w, 0)).collect();
                            let part = 32.min(*cols);
                            m.share(n * cols / part, |t| shared.put(&ws, t * part, &x[t * part..][..part]));
                            input.take(&shared, n, *cols, &ws);
                            let whole = Input::new(&x, *cols, wide, &ws.iter().map(|w| w.0).collect::<Vec<_>>());
                            for (w, _) in &ws {
                                let (mut got, mut want) = (vec![1.0; 32 * n], vec![0.0; 32 * n]);
                                input.part(w, 0, &mut got);
                                whole.part(w, 0, &mut want);
                                let bits = |y: Vec<f32>| y.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                                assert_eq!(bits(got), bits(want), "{:?}, {n} rows of {cols}, wide: {wide}", w.kind);
                            }
                            m.wait();
                        }
                    }
                })
            });
        }
    }
}
