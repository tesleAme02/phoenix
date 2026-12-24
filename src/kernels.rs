//! The arithmetic: weight rows times int8 activations, and the few float loops.
//!
//! An activation row is rounded to int8 in blocks of 32 with a float scale each, as colibri's
//! integer kernels do. Weights are 256 values at a time in 16 groups with a scale each, so their
//! products are exact integers per group and only the 16 group sums become floats. Q2_K and Q3_K
//! go further, as llama.cpp's K kernels do: their scales are small integers too, so with the row
//! rounded again in blocks of 256 a block's whole sum is an exact integer, which becomes a float
//! once. The NEON, the AVX2 and the scalar kernels do the same float operations in the same order:
//! same bits.
#![allow(unsafe_code)]

use crate::formats::{Block, Kind, for_kind, small_k, unpack};
use crate::{Error, Result};
use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

/// Whole weight rows a thread takes at a time.
const GRAIN: usize = 32;

/// The weights as floats. `src` is a whole row, or several of whole blocks of 256.
pub fn dequantize(kind: Kind, src: &[u8], out: &mut [f32]) -> Result<()> {
    if kind.row_bytes(out.len()) != Some(src.len()) {
        return Err(Error::Format(format!("{} bytes of {kind:?} are not {} values", src.len(), out.len())));
    }
    if kind.is_float() {
        floats(kind, src, out);
        return Ok(());
    }
    let mut u = Block::ZERO;
    for (y, b) in out.chunks_mut(256).zip(src.chunks(kind.span())) {
        unpack(kind, b, &mut u);
        for (i, y) in y.iter_mut().enumerate() {
            *y = u.scales[i / 16] * u.codes[i] as i8 as f32 - u.mins[i / 16];
        }
    }
    Ok(())
}

fn floats(kind: Kind, src: &[u8], out: &mut [f32]) {
    match kind {
        Kind::F32 => out.iter_mut().zip(src.chunks_exact(4)).for_each(|(y, b)| *y = f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        Kind::F16 => {
            let mut half = [half::f16::ZERO; 256];
            for (y, b) in out.chunks_mut(256).zip(src.chunks(512)) {
                let half = &mut half[..y.len()];
                half.iter_mut().zip(b.chunks_exact(2)).for_each(|(h, b)| *h = half::f16::from_le_bytes([b[0], b[1]]));
                half.convert_to_f32_slice(y);
            }
        }
        _ => {
            out.iter_mut().zip(src.chunks_exact(2)).for_each(|(y, b)| *y = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
        }
    }
}

/// Activation rows as int8. The sums and scales are kept per 16 values, the weights' groups.
#[derive(Default)]
pub struct Activations {
    cols: usize,
    /// `cols` filled up with zeros to whole blocks of 256.
    stride: usize,
    /// In blocks of 32 with a scale each, as colibri rounds them.
    codes: Vec<i8>,
    scale: Vec<f32>,
    sum: Vec<i32>,
    /// scale * sum: what a weight group's min multiplies.
    offset: Vec<f32>,
    /// The same rows in blocks of 256 with a scale each, for Q2_K and Q3_K, whose sums over a
    /// block are then exact integers, as llama.cpp rounds them for its K kinds. Sums per 16.
    wide: Vec<i8>,
    wide_scale: Vec<f32>,
    wide_sum: Vec<i32>,
    /// For the ARM Q2_K kernel, which multiplies four rows' sums by a block's mins at once: per
    /// four rows and block of 256, each sum split as 128 * high + low and the halves in bytes,
    /// four of a row's sums in each lane of 4 bytes; 64 high bytes, then 64 low.
    fours: Vec<i8>,
    /// `codes` for the ARM kernels of two rows or more, each 64 as four vectors: the k-th has
    /// bytes 4k..4k + 4 of each of the four groups, so that sdot sums each group in its own lane.
    mixed: Vec<i8>,
}

impl Activations {
    /// `x` is whole rows of `cols`, a multiple of 32.
    pub fn set(&mut self, x: &[f32], cols: usize) {
        assert!(cols > 0 && cols % 32 == 0 && x.len() % cols == 0);
        let stride = cols.next_multiple_of(256);
        if (self.cols, self.stride) != (cols, stride) {
            // what is past the end of the rows has to be zero
            *self = Activations { cols, stride, ..Default::default() };
        }
        let (n, g) = (x.len() / cols * stride, stride / 16);
        for v in [&mut self.codes, &mut self.wide] {
            v.resize(n, 0);
        }
        for v in [&mut self.scale, &mut self.offset] {
            v.resize(n / 16, 0.0);
        }
        for v in [&mut self.sum, &mut self.wide_sum] {
            v.resize(n / 16, 0);
        }
        self.wide_scale.resize(n / 256, 0.0);
        let rows = (x.par_chunks_exact(cols), self.codes.par_chunks_exact_mut(stride), self.scale.par_chunks_exact_mut(g));
        let sums = (self.sum.par_chunks_exact_mut(g), self.offset.par_chunks_exact_mut(g));
        let wide = (
            self.wide.par_chunks_exact_mut(stride),
            self.wide_scale.par_chunks_exact_mut(stride / 256),
            self.wide_sum.par_chunks_exact_mut(g),
        );
        (rows, sums, wide).into_par_iter().with_min_len(8).for_each(
            |((x, codes, scales), (sums, offsets), (wide, wide_scale, wide_sum))| {
                for (b, (x, codes)) in x.chunks_exact(32).zip(codes.chunks_exact_mut(32)).enumerate() {
                    let s = &mut sums[2 * b..][..2];
                    let scale = quantize(x, codes, s);
                    scales[2 * b..][..2].fill(scale);
                    offsets[2 * b] = scale * s[0] as f32;
                    offsets[2 * b + 1] = scale * s[1] as f32;
                }
                for (b, (wide, scale)) in wide.chunks_exact_mut(256).zip(wide_scale).enumerate() {
                    let (x, sums) = (&x[256 * b..x.len().min(256 * b + 256)], &mut wide_sum[16 * b..][..16]);
                    *scale = if x.len() == 256 {
                        quantize(x, wide, sums)
                    } else {
                        // the end of a row, and zeros after it
                        let mut whole = [0.0; 256];
                        whole[..x.len()].copy_from_slice(x);
                        quantize(&whole, wide, sums)
                    };
                }
            },
        );
        self.split_sums();
        self.mix();
    }

    /// `mixed` from `codes`.
    fn mix(&mut self) {
        self.mixed.clear();
        #[cfg(target_arch = "aarch64")]
        if self.rows() > 1 {
            self.mixed.resize(self.codes.len(), 0);
            let rows = self.mixed.par_chunks_exact_mut(self.stride).zip(self.codes.par_chunks_exact(self.stride));
            rows.for_each(|(m, c)| neon::mix_codes(c, m));
        }
    }

    /// `fours` from `wide_sum`.
    fn split_sums(&mut self) {
        let (blocks, g, rows) = (self.stride / 256, self.stride / 16, self.rows());
        self.fours.clear();
        if !cfg!(target_arch = "aarch64") || rows == 0 {
            return;
        }
        self.fours.resize(rows.div_ceil(4) * blocks * 128, 0);
        let sums = &self.wide_sum;
        self.fours.par_chunks_exact_mut(blocks * 128).enumerate().for_each(|(q, out)| {
            for r in 4 * q..rows.min(4 * q + 4) {
                for (b, out) in out.chunks_exact_mut(128).enumerate() {
                    for (k, &v) in sums[r * g + 16 * b..][..16].iter().enumerate() {
                        // within -2032..=2032, as 16 codes are: both halves fit a byte
                        let low = ((v + 64) & 127) - 64;
                        let at = 16 * (k / 4) + 4 * (r % 4) + k % 4;
                        (out[at], out[64 + at]) = (((v - low) >> 7) as i8, low as i8);
                    }
                }
            }
        });
    }
    /// The chosen rows of `src`, in order.
    pub fn gather(&mut self, src: &Activations, rows: &[u32]) {
        let (c, g) = (src.stride, src.stride / 16);
        (self.cols, self.stride) = (src.cols, src.stride);
        for v in [&mut self.codes, &mut self.wide] {
            v.clear();
        }
        for v in [&mut self.scale, &mut self.offset, &mut self.wide_scale] {
            v.clear();
        }
        for v in [&mut self.sum, &mut self.wide_sum] {
            v.clear();
        }
        for &r in rows {
            let r = r as usize;
            self.codes.extend_from_slice(&src.codes[r * c..][..c]);
            self.scale.extend_from_slice(&src.scale[r * g..][..g]);
            self.sum.extend_from_slice(&src.sum[r * g..][..g]);
            self.offset.extend_from_slice(&src.offset[r * g..][..g]);
            self.wide.extend_from_slice(&src.wide[r * c..][..c]);
            self.wide_scale.extend_from_slice(&src.wide_scale[r * c / 256..][..c / 256]);
            self.wide_sum.extend_from_slice(&src.wide_sum[r * g..][..g]);
        }
        self.split_sums();
        self.mix();
    }
    pub fn rows(&self) -> usize {
        self.codes.len().checked_div(self.stride).unwrap_or(0)
    }
}

#[cfg(not(target_arch = "aarch64"))]
use quantize_scalar as quantize;

/// `x` as int8 with one scale, which it returns, and the sums of each 16 codes.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn quantize_scalar(x: &[f32], codes: &mut [i8], sums: &mut [i32]) -> f32 {
    let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
    for ((x, codes), sum) in x.chunks_exact(16).zip(codes.chunks_exact_mut(16)).zip(sums) {
        *sum = 0;
        for (x, c) in x.iter().zip(codes) {
            *c = ((x * inv).round_ties_even() as i32).clamp(-127, 127) as i8;
            *sum += *c as i32;
        }
    }
    max / 127.0
}

/// `out[r * rows + s]` = weight row `first + r` . activation row `s`, for as many weight rows as
/// `out` holds. One thread.
pub fn rows(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind, first: usize) {
    let n = from.len();
    assert!(from.end <= a.rows() && n > 0 && out.len() % n == 0);
    let rb = kind.row_bytes(a.cols).expect("rows of whole blocks");
    let w = &w[first * rb..][..out.len() / n * rb];
    if kind.is_float() {
        return rows_float(out, a, from, w, kind);
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the CPU has dotprod, and the slices above bound every row read.
        return unsafe { neon::rows(out, a, from, w, kind) };
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    return avx2::rows(out, a, from, w, kind);
    #[allow(unreachable_code)]
    rows_scalar(out, a, from, w, kind);
}

fn rows_float(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
    let (n, cols) = (from.len(), a.cols);
    let mut x = vec![0.0; n * cols];
    for (x, s) in x.chunks_exact_mut(cols).zip(from) {
        for (i, x) in x.iter_mut().enumerate() {
            let at = s * a.stride + i;
            *x = a.codes[at] as f32 * a.scale[at / 16];
        }
    }
    let mut row = vec![0.0; cols];
    let bytes = kind.row_bytes(cols).expect("any row of floats is whole");
    for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(bytes)) {
        floats(kind, w, &mut row);
        y.iter_mut().zip(x.chunks_exact(cols)).for_each(|(y, x)| *y = dot(&row, x));
    }
}

/// Unpacks a row. All of it before it is used: a block read back while it is still being written
/// makes the processor wait.
#[inline(always)]
fn unpack_row(kind: Kind, row: &[u8], blocks: &mut Vec<Block>) {
    blocks.resize(row.len().div_ceil(kind.span()), Block::ZERO);
    for (u, b) in blocks.iter_mut().zip(row.chunks(kind.span())) {
        unpack(kind, b, u);
    }
}

/// The sum of the 16 groups, in the order that all the kernels add them.
#[inline(always)]
fn total(t: &[f32; 16]) -> f32 {
    let lane = |l: usize| (t[l] + t[4 + l]) + (t[8 + l] + t[12 + l]);
    (lane(0) + lane(1)) + (lane(2) + lane(3))
}

/// A block of Q2_K or Q3_K times 256 activations, from the exact sums of scale x code x activation
/// (`s1`) and of min x activation (`s2`): the only roundings, in f64, far below a f32's.
#[inline(always)]
fn block_sum(d: f32, dmin: f32, s1: i32, s2: i32, scale: f32) -> f64 {
    (d as f64 * s1 as f64 - dmin as f64 * s2 as f64) * scale as f64
}

/// The reference for `rows`: the same operations, a lane at a time.
#[doc(hidden)]
pub fn rows_scalar(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
    if kind.is_float() {
        return rows_float(out, a, from, w, kind);
    }
    let n = from.len();
    if matches!(kind, Kind::Q2K | Kind::Q3K) {
        let mut blocks = Vec::new();
        for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(kind.row_bytes(a.cols).unwrap())) {
            unpack_row(kind, w, &mut blocks);
            for (y, r) in y.iter_mut().zip(from.clone()) {
                let mut acc = 0f64;
                for (b, (u, raw)) in blocks.iter().zip(w.chunks_exact(kind.span())).enumerate() {
                    let (d, dmin, scales, mins) = small_k(kind, raw);
                    let at = r * a.stride + 256 * b;
                    let (x, g) = (&a.wide[at..][..256], at / 16);
                    let group = |k: usize| (16 * k..16 * k + 16).map(|i| u.codes[i] as i8 as i32 * x[i] as i32).sum::<i32>();
                    let s1 = (0..16).map(|k| scales[k] * group(k)).sum();
                    let s2 = (0..16).map(|k| mins[k] * a.wide_sum[g + k]).sum();
                    acc += block_sum(d, dmin, s1, s2, a.wide_scale[at / 256]);
                }
                *y = acc as f32;
            }
        }
        return;
    }
    let (mut acc, mut blocks) = (vec![[0f32; 16]; n], Vec::new());
    for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(kind.row_bytes(a.cols).unwrap())) {
        acc.fill([0.0; 16]);
        unpack_row(kind, w, &mut blocks);
        for (b, u) in blocks.iter().enumerate() {
            for (acc, s) in acc.iter_mut().zip(from.clone()) {
                let at = s * a.stride + 256 * b;
                let x = &a.codes[at..][..256];
                for g in 0..16 {
                    let dot: i32 = (16 * g..16 * g + 16).map(|i| u.codes[i] as i8 as i32 * x[i] as i32).sum();
                    let v = dot as f32 * a.scale[at / 16 + g];
                    acc[g] = v.mul_add(u.scales[g], acc[g]);
                    if kind.has_min() {
                        acc[g] = (-u.mins[g]).mul_add(a.offset[at / 16 + g], acc[g]);
                    }
                }
            }
        }
        y.iter_mut().zip(&acc).for_each(|(y, acc)| *y = total(acc));
    }
}

/// y[s][r] = weight row r . activation row s, on every thread.
pub fn matmul(y: &mut [f32], a: &Activations, w: &[u8], kind: Kind) {
    let n = a.rows();
    if n == 1 {
        return y.par_chunks_mut(GRAIN).enumerate().for_each(|(i, y)| rows(y, a, 0..1, w, kind, i * GRAIN));
    }
    let mut t = vec![0.0; y.len()];
    t.par_chunks_mut(GRAIN * n).enumerate().for_each(|(i, t)| {
        // 32 activation rows at a time stay in the first-level cache
        let mut part = [0.0; GRAIN * 32];
        let wr = t.len() / n;
        for s in (0..n).step_by(32) {
            let m = (n - s).min(32);
            let part = &mut part[..wr * m];
            rows(part, a, s..s + m, w, kind, i * GRAIN);
            for r in 0..wr {
                t[r * n + s..][..m].copy_from_slice(&part[r * m..][..m]);
            }
        }
    });
    transpose(y, &t, n);
}

/// y[s][r] = weight row r . x row s, on every thread, for weights of floats and rows of `cols`
/// floats as they are: no rounding to int8, and any width.
pub fn matmul_floats(y: &mut [f32], x: &[f32], cols: usize, w: &[u8], kind: Kind) {
    let n = x.len() / cols.max(1);
    let bytes = kind.row_bytes(cols).filter(|_| kind.is_float()).expect("rows of floats");
    assert!(n > 0 && x.len() == n * cols && y.len() % n == 0 && w.len() == y.len() / n * bytes);
    // GRAIN weight rows as floats, each x row taken once for all of them
    let each = |t: &mut [f32], w: &[u8]| {
        let wr = t.len() / n;
        let mut rows = vec![0.0; wr * cols];
        rows.chunks_exact_mut(cols).zip(w.chunks_exact(bytes)).for_each(|(r, w)| floats(kind, w, r));
        for (s, x) in x.chunks_exact(cols).enumerate() {
            for (r, row) in rows.chunks_exact(cols).enumerate() {
                t[r * n + s] = dot(row, x);
            }
        }
    };
    if n == 1 {
        return y.par_chunks_mut(GRAIN).zip(w.par_chunks(GRAIN * bytes)).for_each(|(y, w)| each(y, w));
    }
    let mut t = vec![0.0; y.len()];
    t.par_chunks_mut(GRAIN * n).zip(w.par_chunks(GRAIN * bytes)).for_each(|(t, w)| each(t, w));
    transpose(y, &t, n);
}

/// y[s][r] = t[r][s], with rows of `n` in `t`.
pub fn transpose(y: &mut [f32], t: &[f32], n: usize) {
    let rows = t.len() / n;
    y.par_chunks_mut(rows * 8).enumerate().for_each(|(i, y)| {
        for (r0, t) in t.chunks(16 * n).enumerate() {
            for (k, y) in y.chunks_exact_mut(rows).enumerate() {
                for (r, t) in t.chunks_exact(n).enumerate() {
                    y[r0 * 16 + r] = t[i * 8 + k];
                }
            }
        }
    });
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

pub fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let r = 1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt();
    for (x, w) in x.iter_mut().zip(w) {
        *x *= r * w;
    }
}

/// e^x within 2 ulp or so; written so that the compiler vectorises the loops that use it.
#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    // the rounded quotient is in the low bits of z
    let z = x * std::f32::consts::LOG2_E + 12_582_912.0;
    let n = z - 12_582_912.0;
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.987_569_1e-4 * r + 1.398_2e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 0.166_666_66;
    let p = p * r + 0.5;
    let p = p * r * r + r + 1.0;
    p * f32::from_bits((z.to_bits() << 23).wrapping_add(127 << 23))
}

pub fn softmax(x: &mut [f32]) {
    // eight lanes that stay in vectors; the largest is the same in any order. The last few fill
    // eight lanes too: a shorter loop can become masked loads, which QEMU faults on past the end of
    // memory.
    let (whole, rest) = x.as_chunks_mut::<8>();
    let mut tail = [f32::MIN; 8];
    tail[..rest.len()].copy_from_slice(rest);
    let mut m = [f32::MIN; 8];
    whole.iter().chain([&tail]).for_each(|c| {
        for i in 0..8 {
            m[i] = if c[i] > m[i] { c[i] } else { m[i] };
        }
    });
    let max = m.iter().fold(f32::MIN, |m, &v| if v > m { v } else { m });
    let mut acc = [0f32; 8];
    for c in whole.iter_mut() {
        for i in 0..8 {
            c[i] = exp(c[i] - max);
            acc[i] += c[i];
        }
    }
    for i in 0..8 {
        tail[i] = exp(tail[i] - max);
        // the lanes past the end add nothing
        acc[i] += if i < rest.len() { tail[i] } else { 0.0 };
    }
    rest.copy_from_slice(&tail[..rest.len()]);
    let inv = 1.0 / acc.iter().sum::<f32>();
    x.iter_mut().for_each(|x| *x *= inv);
}

/// g = silu(g) * u
pub fn silu_mul(g: &mut [f32], u: &[f32]) {
    for (g, u) in g.iter_mut().zip(u) {
        *g = *g / (1.0 + exp(-*g)) * u;
    }
}

/// GELU as ggml writes it, with tanh: x/2 (1 + tanh(z)), z = sqrt(2/pi) (x + 0.044715 x^3), which
/// is x / (1 + e^-2z), for the exp that vectorises. ggml rounds x and the result to f16 on the CPU;
/// this does not.
#[inline(always)]
fn gelu1(x: f32) -> f32 {
    let z = 0.797_884_6 * x * (1.0 + 0.044_715 * x * x);
    x / (1.0 + exp(-2.0 * z))
}

pub fn gelu(x: &mut [f32]) {
    x.iter_mut().for_each(|x| *x = gelu1(*x));
}

/// g = gelu(g) * u
pub fn gelu_mul(g: &mut [f32], u: &[f32]) {
    g.iter_mut().zip(u).for_each(|(g, u)| *g = gelu1(*g) * u);
}

/// The cosines and sines of a position, for `rope`.
pub fn rope_angles(pos: usize, head_dim: usize, theta: f32, out: &mut Vec<(f32, f32)>) {
    rope_angles_with(pos, head_dim, theta, &[], out);
}

/// The same for the first `n_rot` values of a head, each angle divided by its factor, as llama.cpp's
/// `rope_freqs`: none means all 1.
pub fn rope_angles_with(pos: usize, n_rot: usize, theta: f32, factors: &[f32], out: &mut Vec<(f32, f32)>) {
    assert!(factors.is_empty() || factors.len() >= n_rot / 2);
    out.clear();
    out.extend((0..n_rot / 2).map(|j| {
        let angle = pos as f32 * theta.powf(-2.0 * j as f32 / n_rot as f32) / factors.get(j).copied().unwrap_or(1.0);
        (angle.cos(), angle.sin())
    }));
}

/// Rotates the pairs (j, j + half) of as much of the head as there are angles for.
pub fn rope(head: &mut [f32], angles: &[(f32, f32)]) {
    let (lo, hi) = head[..2 * angles.len()].split_at_mut(angles.len());
    for ((a, b), (cos, sin)) in lo.iter_mut().zip(hi).zip(angles) {
        (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
    }
}

/// Attention of queries over the same keys: `out` = softmax(q . k * scale) . v. Queries and outputs
/// are rows of `d`, a multiple of 4; the keys and values are a row of `d` halves each, wherever the
/// conversation keeps them, and become floats as they are loaded. Each key and value is loaded once
/// for every four queries or more.
pub fn attend(out: &mut [f32], q: &[f32], k: &[&[f16]], v: &[&[f16]], d: usize, scale: f32) {
    let len = k.len();
    assert!(d > 0 && d % 4 == 0 && q.len() % d == 0 && out.len() == q.len() && v.len() == len);
    if q.len() % (4 * d) != 0 {
        let mut q4 = q.to_vec();
        q4.resize(q.len().next_multiple_of(4 * d), 0.0);
        let mut o4 = vec![0.0; q4.len()];
        attend(&mut o4, &q4, k, v, d, scale);
        return out.copy_from_slice(&o4[..q.len()]);
    }
    let mut scores = vec![0.0; q.len() / d * len];
    score4(&mut scores, q, k, d, scale);
    for s in scores.chunks_exact_mut(len) {
        softmax(s);
    }
    mix4(out, &scores, v, d);
}

#[cfg(not(target_arch = "aarch64"))]
fn score4(scores: &mut [f32], q: &[f32], k: &[&[f16]], d: usize, scale: f32) {
    let (len, mut key) = (k.len(), vec![0.0; d]);
    // a key converted once for all the queries
    for (t, k) in k.iter().enumerate() {
        k.convert_to_f32_slice(&mut key);
        for (h, q) in q.chunks_exact(d).enumerate() {
            scores[h * len + t] = dot(q, &key) * scale;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn mix4(out: &mut [f32], scores: &[f32], v: &[&[f16]], d: usize) {
    let (len, mut value) = (v.len(), vec![0.0; d]);
    out.fill(0.0);
    // each output's sum over the keys in their order, a value converted once for all of them
    for (t, v) in v.iter().enumerate() {
        v.convert_to_f32_slice(&mut value);
        for (h, o) in out.chunks_exact_mut(d).enumerate() {
            let s = scores[h * len + t];
            for (o, v) in o.iter_mut().zip(&value) {
                *o += s * v;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
use neon::{mix4, quantize, score4};

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use crate::formats::six_bits;
    use std::arch::aarch64::*;

    pub fn quantize(x: &[f32], codes: &mut [i8], sums: &mut [i32]) -> f32 {
        assert!(x.len() == codes.len() && x.len() == 16 * sums.len());
        // SAFETY: NEON is part of aarch64; every load and store is inside the slices, whose
        // lengths are checked above.
        unsafe {
            let ld = |i: usize| vld1q_f32(x.as_ptr().add(4 * i));
            let mut m = [vdupq_n_f32(0.0); 4];
            for i in 0..x.len() / 4 {
                m[i % 4] = vmaxnmq_f32(m[i % 4], vabsq_f32(ld(i)));
            }
            let max = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m[0], m[1]), vmaxnmq_f32(m[2], m[3])));
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            for (h, sum) in sums.iter_mut().enumerate() {
                let q: [int32x4_t; 4] = std::array::from_fn(|i| vcvtnq_s32_f32(vmulq_n_f32(ld(4 * h + i), inv)));
                let n = |i: usize| vcombine_s16(vqmovn_s32(q[i]), vqmovn_s32(q[i + 1]));
                let b = vcombine_s8(vqmovn_s16(n(0)), vqmovn_s16(n(2)));
                let b = vmaxq_s8(b, vdupq_n_s8(-127));
                vst1q_s8(codes.as_mut_ptr().add(16 * h), b);
                *sum = vaddlvq_s8(b) as i32;
            }
            max / 127.0
        }
    }

    const Q2: u8 = 2;
    const Q3: u8 = 3;
    const Q4: u8 = 4;
    const Q5: u8 = 5;
    const Q6: u8 = 6;
    /// Unpacked, without a min and with one.
    const ANY: u8 = 0;
    const ANY_MIN: u8 = 1;

    /// 64 of the block's codes, a vector per group.
    #[inline(always)]
    unsafe fn quad<const K: u8, const Q: usize>(b: *const u8) -> [int8x16_t; 4] {
        unsafe {
            let ld = |at: usize| vld1q_u8(b.add(at));
            let (m3, m4) = (vdupq_n_u8(3), vdupq_n_u8(15));
            let c = Q / 2;
            let r = match K {
                Q2 | Q3 => {
                    let at = if K == Q2 { 16 } else { 32 } + 32 * c;
                    let v = [ld(at), ld(at + 16)];
                    let mut r = if Q % 2 == 0 {
                        [vandq_u8(v[0], m3), vandq_u8(v[1], m3), vandq_u8(vshrq_n_u8::<2>(v[0]), m3), vandq_u8(vshrq_n_u8::<2>(v[1]), m3)]
                    } else {
                        [
                            vandq_u8(vshrq_n_u8::<4>(v[0]), m3),
                            vandq_u8(vshrq_n_u8::<4>(v[1]), m3),
                            vshrq_n_u8::<6>(v[0]),
                            vshrq_n_u8::<6>(v[1]),
                        ]
                    };
                    if K == Q3 {
                        let (high, four) = ([ld(0), ld(16)], vdupq_n_u8(4));
                        for (i, r) in r.iter_mut().enumerate() {
                            let bit = vdupq_n_u8(1 << (4 * c + 2 * (Q % 2) + i / 2));
                            *r = vorrq_u8(*r, vandq_u8(vtstq_u8(high[i % 2], bit), four));
                        }
                    }
                    r
                }
                Q4 | Q5 => {
                    let at = if K == Q4 { 16 } else { 48 } + 32 * Q;
                    let v = [ld(at), ld(at + 16)];
                    let mut r = [vandq_u8(v[0], m4), vandq_u8(v[1], m4), vshrq_n_u8::<4>(v[0]), vshrq_n_u8::<4>(v[1])];
                    if K == Q5 {
                        let (high, sixteen) = ([ld(16), ld(32)], vdupq_n_u8(16));
                        for (i, r) in r.iter_mut().enumerate() {
                            let bit = vdupq_n_u8(1 << (2 * Q + i / 2));
                            *r = vorrq_u8(*r, vandq_u8(vtstq_u8(high[i % 2], bit), sixteen));
                        }
                    }
                    r
                }
                _ => {
                    let (a, b) = ([ld(64 * c), ld(64 * c + 16)], [ld(64 * c + 32), ld(64 * c + 48)]);
                    let h = [ld(128 + 32 * c), ld(144 + 32 * c)];
                    let m = vdupq_n_u8(0x30);
                    let mut r = [a[0], a[1], b[0], b[1]];
                    for (i, r) in r.iter_mut().enumerate() {
                        let h = h[i % 2];
                        *r = match (Q % 2, i / 2) {
                            (0, 0) => vorrq_u8(vandq_u8(*r, m4), vandq_u8(vshlq_n_u8::<4>(h), m)),
                            (0, _) => vorrq_u8(vandq_u8(*r, m4), vandq_u8(vshlq_n_u8::<2>(h), m)),
                            (_, 0) => vorrq_u8(vshrq_n_u8::<4>(*r), vandq_u8(h, m)),
                            _ => vorrq_u8(vshrq_n_u8::<4>(*r), vandq_u8(vshrq_n_u8::<2>(h), m)),
                        };
                    }
                    r
                }
            };
            r.map(|v| vreinterpretq_s8_u8(v))
        }
    }

    /// Four groups of 16 codes as four vectors of their bytes 4k..4k + 4, group by group.
    #[inline(always)]
    unsafe fn mix(v: [int8x16_t; 4]) -> [int8x16_t; 4] {
        unsafe {
            let v = v.map(|v| vreinterpretq_u32_s8(v));
            // [g0.0 g1.0 g0.2 g1.2], [g0.1 g1.1 g0.3 g1.3], and so for groups 2 and 3
            let t = [vtrn1q_u32(v[0], v[1]), vtrn2q_u32(v[0], v[1]), vtrn1q_u32(v[2], v[3]), vtrn2q_u32(v[2], v[3])];
            let t = t.map(|t| vreinterpretq_u64_u32(t));
            [vtrn1q_u64(t[0], t[2]), vtrn1q_u64(t[1], t[3]), vtrn2q_u64(t[0], t[2]), vtrn2q_u64(t[1], t[3])]
                .map(|v| vreinterpretq_s8_u64(v))
        }
    }

    /// `Activations::mixed` of a row of codes.
    pub fn mix_codes(c: &[i8], m: &mut [i8]) {
        assert!(c.len() == m.len() && c.len() % 64 == 0);
        for (c, m) in c.chunks_exact(64).zip(m.chunks_exact_mut(64)) {
            // SAFETY: NEON is part of aarch64; each chunk holds the 64 bytes read or written.
            unsafe {
                let v = mix(std::array::from_fn(|j| vld1q_s8(c.as_ptr().add(16 * j))));
                for (j, v) in v.iter().enumerate() {
                    vst1q_s8(m.as_mut_ptr().add(16 * j), *v);
                }
            }
        }
    }

    /// Bytes as four vectors of i32.
    #[inline(always)]
    unsafe fn wide(v: int8x16_t) -> [int32x4_t; 4] {
        unsafe {
            let (lo, hi) = (vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
            [vmovl_s16(vget_low_s16(lo)), vmovl_high_s16(lo), vmovl_s16(vget_low_s16(hi)), vmovl_high_s16(hi)]
        }
    }

    #[inline(always)]
    unsafe fn widen(v: int8x16_t, d: f32) -> [float32x4_t; 4] {
        unsafe { wide(v).map(|v| vmulq_n_f32(vcvtq_f32_s32(v), d)) }
    }

    /// `scales` in vectors.
    #[inline(always)]
    unsafe fn scale_vectors<const K: u8>(b: *const u8) -> ([float32x4_t; 4], [float32x4_t; 4]) {
        unsafe {
            let f16 = |at: usize| half::f16::from_bits(u16::from_le_bytes([*b.add(at), *b.add(at + 1)])).to_f32_const();
            let zero = [vdupq_n_f32(0.0); 4];
            match K {
                Q6 => (widen(vld1q_s8(b.add(192).cast()), f16(208)), zero),
                _ => {
                    let (s, m) = six_bits(std::slice::from_raw_parts(b, 16));
                    let v = |x: [u8; 8], d| {
                        let x = vld1_u8(x.as_ptr());
                        widen(vreinterpretq_s8_u8(vcombine_u8(vzip1_u8(x, x), vzip2_u8(x, x))), d)
                    };
                    (v(s, f16(0)), v(m, f16(2)))
                }
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn rows(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        // the kernels of two rows or more read `mixed` as they read `codes`
        assert!(from.len() < 2 || a.mixed.len() == a.codes.len());
        unsafe {
            match kind {
                Kind::Q2K => rows_small::<Q2>(out, a, from, w, kind),
                Kind::Q3K => rows_small::<Q3>(out, a, from, w, kind),
                Kind::Q4K => rows_k::<Q4>(out, a, from, w, kind),
                Kind::Q5K => rows_k::<Q5>(out, a, from, w, kind),
                Kind::Q6K => rows_k::<Q6>(out, a, from, w, kind),
                _ => for_kind!(kind, rows_any(out, a, from, w)),
            }
        }
    }

    /// acc += the quad's four groups
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn add_quad<const K: u8>(
        acc: float32x4_t,
        w: [int8x16_t; 4],
        scale: float32x4_t,
        min: float32x4_t,
        a: &Activations,
        at: usize,
    ) -> float32x4_t {
        unsafe { add_loaded::<K>(acc, w, scale, min, load(a, at)) }
    }

    /// 64 activation codes and their four groups' sums, scales and offsets.
    type Loaded = ([int8x16_t; 4], int32x4_t, float32x4_t, float32x4_t);

    #[inline(always)]
    unsafe fn load(a: &Activations, at: usize) -> Loaded {
        unsafe { load_from(&a.codes, a, at) }
    }

    /// `load` of `codes`, `a.codes` or `a.mixed`.
    #[inline(always)]
    unsafe fn load_from(codes: &[i8], a: &Activations, at: usize) -> Loaded {
        unsafe {
            let (x, g) = (codes.as_ptr().add(at), at / 16);
            (
                std::array::from_fn(|j| vld1q_s8(x.add(16 * j))),
                vld1q_s32(a.sum.as_ptr().add(g)),
                vld1q_f32(a.scale.as_ptr().add(g)),
                vld1q_f32(a.offset.as_ptr().add(g)),
            )
        }
    }

    #[inline(always)]
    unsafe fn add_loaded<const K: u8>(
        acc: float32x4_t,
        w: [int8x16_t; 4],
        scale: float32x4_t,
        min: float32x4_t,
        (x, sum, sc, off): Loaded,
    ) -> float32x4_t {
        unsafe {
            let zero = vdupq_n_s32(0);
            let d: [int32x4_t; 4] = std::array::from_fn(|j| vdotq_s32(zero, w[j], x[j]));
            add_sums::<K>(acc, vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3])), scale, min, (x, sum, sc, off))
        }
    }

    /// `add_loaded` of `mix`ed codes, the weights' and the activations': each group sums in its
    /// own lane, with no pairwise additions.
    #[inline(always)]
    unsafe fn add_mixed<const K: u8>(acc: float32x4_t, w: [int8x16_t; 4], scale: float32x4_t, min: float32x4_t, x: Loaded) -> float32x4_t {
        unsafe {
            let mut p = vdupq_n_s32(0);
            for j in 0..4 {
                p = vdotq_s32(p, w[j], x.0[j]);
            }
            add_sums::<K>(acc, p, scale, min, x)
        }
    }

    /// acc += the four groups whose sums of code x activation are `p`.
    #[inline(always)]
    unsafe fn add_sums<const K: u8>(
        acc: float32x4_t,
        mut p: int32x4_t,
        scale: float32x4_t,
        min: float32x4_t,
        (_, sum, sc, off): Loaded,
    ) -> float32x4_t {
        unsafe {
            if K == Q6 {
                p = vmlsq_s32(p, sum, vdupq_n_s32(32));
            }
            let v = vmulq_f32(vcvtq_f32_s32(p), sc);
            let acc = vfmaq_f32(acc, v, scale);
            if matches!(K, Q6 | ANY) { acc } else { vfmsq_f32(acc, min, off) }
        }
    }

    #[inline(always)]
    unsafe fn total(t: &[float32x4_t; 4]) -> f32 {
        unsafe { vaddvq_f32(vaddq_f32(vaddq_f32(t[0], t[1]), vaddq_f32(t[2], t[3]))) }
    }

    /// A block of Q2_K or Q3_K ready for the integer dot with several activation rows: each code
    /// times its group's scale in a byte (Q3_K's scale negated: -s * (c - 4) is within -128..=124,
    /// s * (c - 4) could be 128), and d, dmin and the mins, as bytes and as integers.
    struct Small {
        w: [int8x16_t; 16],
        d: f32,
        dmin: f32,
        m: int8x16_t,
        mins: [int32x4_t; 4],
    }

    /// The 16 scales of a block of Q2_K or Q3_K, as the integers they are.
    #[inline(always)]
    unsafe fn small_scales<const K: u8>(p: *const u8) -> int8x16_t {
        unsafe {
            if K == Q2 {
                return vreinterpretq_s8_u8(vandq_u8(vld1q_u8(p), vdupq_n_u8(15)));
            }
            let lo = vld1_u8(p.add(96));
            let lo = vcombine_u8(vand_u8(lo, vdup_n_u8(15)), vshr_n_u8::<4>(lo));
            let hi = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes([*p.add(104), *p.add(105), *p.add(106), *p.add(107)])));
            const SHIFT: [i8; 16] = [4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0, -2, -2, -2, -2];
            let hi = vandq_u8(vshlq_u8(hi, vld1q_s8(SHIFT.as_ptr())), vdupq_n_u8(0x30));
            vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, hi)), vdupq_n_s8(32))
        }
    }

    /// d and dmin, and Q2_K's 16 mins.
    #[inline(always)]
    unsafe fn small_rest<const K: u8>(p: *const u8) -> (f32, f32, int8x16_t) {
        unsafe {
            let f16 = |at: usize| half::f16::from_bits(u16::from_le_bytes([*p.add(at), *p.add(at + 1)])).to_f32_const();
            if K == Q2 { (f16(80), f16(82), vreinterpretq_s8_u8(vshrq_n_u8::<4>(vld1q_u8(p)))) } else { (f16(108), 0.0, vdupq_n_s8(0)) }
        }
    }

    #[inline(always)]
    unsafe fn small<const K: u8>(p: *const u8) -> Small {
        unsafe {
            let q = [quad::<K, 0>(p), quad::<K, 1>(p), quad::<K, 2>(p), quad::<K, 3>(p)];
            let s = small_scales::<K>(p);
            let (s, less) = if K == Q3 { (vnegq_s8(s), vdupq_n_s8(4)) } else { (s, vdupq_n_s8(0)) };
            // group g's scale in every lane
            let all = |g: usize| vreinterpretq_s8_u8(vqtbl1q_u8(vreinterpretq_u8_s8(s), vdupq_n_u8(g as u8)));
            let w = std::array::from_fn(|g| vmulq_s8(vsubq_s8(q[g / 4][g % 4], less), all(g)));
            let (d, dmin, m) = small_rest::<K>(p);
            Small { w, d, dmin, m, mins: wide(m) }
        }
    }

    /// Q2_K's sum of min x activation.
    #[inline(always)]
    unsafe fn small_s2(mins: &[int32x4_t; 4], sum: &[int32x4_t; 4]) -> i32 {
        unsafe {
            vaddvq_s32(vmlaq_s32(vmlaq_s32(vmlaq_s32(vmulq_s32(mins[0], sum[0]), mins[1], sum[1]), mins[2], sum[2]), mins[3], sum[3]))
        }
    }

    /// The activations' sums of the 16 groups at `g`.
    #[inline(always)]
    unsafe fn small_sums(a: &Activations, g: usize) -> [int32x4_t; 4] {
        unsafe { std::array::from_fn(|i| vld1q_s32(a.wide_sum.as_ptr().add(g + 4 * i))) }
    }

    /// The block against the 256 activations at `at`.
    #[inline(always)]
    unsafe fn dot_small<const K: u8>(s: &Small, a: &Activations, at: usize) -> f64 {
        unsafe {
            let x = a.wide.as_ptr().add(at);
            let mut p = [vdupq_n_s32(0); 4];
            for (j, w) in s.w.iter().enumerate() {
                p[j % 4] = vdotq_s32(p[j % 4], *w, vld1q_s8(x.add(16 * j)));
            }
            let s1 = vaddvq_s32(vaddq_s32(vaddq_s32(p[0], p[1]), vaddq_s32(p[2], p[3])));
            let s2 = if K == Q2 { small_s2(&s.mins, &small_sums(a, at / 16)) } else { 0 };
            block_sum(s.d, s.dmin, if K == Q3 { -s1 } else { s1 }, s2, *a.wide_scale.get_unchecked(at / 256))
        }
    }

    /// `dot_small` of four activation rows from `r`, a multiple of 4, added to their `acc`: the
    /// rows' integers are reduced together and made floats two to a vector, by the same steps as
    /// `block_sum`'s.
    #[inline(always)]
    unsafe fn add_small4<const K: u8>(acc: &mut [f64], s: &Small, a: &Activations, r: usize, b: usize) {
        unsafe {
            let at: [usize; 4] = std::array::from_fn(|i| (r + i) * a.stride + 256 * b);
            let x = at.map(|at| a.wide.as_ptr().add(at));
            // two sums a row: eight chains at once
            let mut p = [[vdupq_n_s32(0); 2]; 4];
            for j in (0..16).step_by(2) {
                for i in 0..4 {
                    p[i][0] = vdotq_s32(p[i][0], s.w[j], vld1q_s8(x[i].add(16 * j)));
                    p[i][1] = vdotq_s32(p[i][1], s.w[j + 1], vld1q_s8(x[i].add(16 * j + 16)));
                }
            }
            let p = p.map(|p| vaddq_s32(p[0], p[1]));
            let s1 = vpaddq_s32(vpaddq_s32(p[0], p[1]), vpaddq_s32(p[2], p[3]));
            let s1 = if K == Q3 { vnegq_s32(s1) } else { s1 };
            let s2 = if K == Q2 {
                // each lane a row: its sums' halves, four at a time, by four of the mins
                let v = a.fours.as_ptr().add((r / 4 * (a.stride / 256) + b) * 128);
                let ld = |i: usize| vld1q_s8(v.add(16 * i));
                let zero = vdupq_n_s32(0);
                let high = vdotq_laneq_s32::<3>(
                    vdotq_laneq_s32::<2>(vdotq_laneq_s32::<1>(vdotq_laneq_s32::<0>(zero, ld(0), s.m), ld(1), s.m), ld(2), s.m),
                    ld(3),
                    s.m,
                );
                let low = vdotq_laneq_s32::<3>(
                    vdotq_laneq_s32::<2>(vdotq_laneq_s32::<1>(vdotq_laneq_s32::<0>(zero, ld(4), s.m), ld(5), s.m), ld(6), s.m),
                    ld(7),
                    s.m,
                );
                vaddq_s32(vshlq_n_s32::<7>(high), low)
            } else {
                vdupq_n_s32(0)
            };
            let scale = vld1q_f32(at.map(|at| *a.wide_scale.get_unchecked(at / 256)).as_ptr());
            let floats = |v: int32x4_t| [vcvtq_f64_s64(vmovl_s32(vget_low_s32(v))), vcvtq_f64_s64(vmovl_high_s32(v))];
            let (s1, s2, scale) = (floats(s1), floats(s2), [vcvt_f64_f32(vget_low_f32(scale)), vcvt_high_f64_f32(scale)]);
            let (d, dmin) = (vdupq_n_f64(s.d as f64), vdupq_n_f64(s.dmin as f64));
            for h in 0..2 {
                // (d * s1 - dmin * s2) * scale, unfused as block_sum's
                let t = vmulq_f64(vsubq_f64(vmulq_f64(d, s1[h]), vmulq_f64(dmin, s2[h])), scale[h]);
                let acc = acc.as_mut_ptr().add(2 * h);
                vst1q_f64(acc, vaddq_f64(vld1q_f64(acc), t));
            }
        }
    }

    /// Quarter Q's four groups of code x activation, Q3_K's codes less 4.
    #[inline(always)]
    unsafe fn quarter<const K: u8, const Q: usize>(p: *const u8, x: *const i8, sum: int32x4_t) -> int32x4_t {
        unsafe {
            let (w, zero) = (quad::<K, Q>(p), vdupq_n_s32(0));
            let d: [int32x4_t; 4] = std::array::from_fn(|j| vdotq_s32(zero, w[j], vld1q_s8(x.add(64 * Q + 16 * j))));
            let s = vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3]));
            if K == Q3 { vmlsq_s32(s, sum, vdupq_n_s32(4)) } else { s }
        }
    }

    /// The block against a single activation row. With no other rows to share the work, the
    /// scales multiply the groups' sums rather than the codes: the same integers, fewer steps.
    #[inline(always)]
    unsafe fn one_small<const K: u8>(p: *const u8, a: &Activations, at: usize) -> f64 {
        unsafe {
            let (x, g) = (a.wide.as_ptr().add(at), at / 16);
            let sum = small_sums(a, g);
            let groups = [
                quarter::<K, 0>(p, x, sum[0]),
                quarter::<K, 1>(p, x, sum[1]),
                quarter::<K, 2>(p, x, sum[2]),
                quarter::<K, 3>(p, x, sum[3]),
            ];
            let sc = wide(small_scales::<K>(p));
            let s1 = vmlaq_s32(vmlaq_s32(vmlaq_s32(vmulq_s32(groups[0], sc[0]), groups[1], sc[1]), groups[2], sc[2]), groups[3], sc[3]);
            let (d, dmin, m) = small_rest::<K>(p);
            let s2 = if K == Q2 { small_s2(&wide(m), &sum) } else { 0 };
            block_sum(d, dmin, vaddvq_s32(s1), s2, *a.wide_scale.get_unchecked(at / 256))
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn rows_small<const K: u8>(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        unsafe {
            let (n, blocks, bytes) = (from.len(), a.cols / 256, kind.block().1);
            if n == 1 {
                let base = from.start * a.stride;
                for (y, w) in out.iter_mut().zip(w.chunks_exact(blocks * bytes)) {
                    let mut acc = 0f64;
                    for b in 0..blocks {
                        acc += one_small::<K>(w.as_ptr().add(b * bytes), a, base + 256 * b);
                    }
                    *y = acc as f32;
                }
                return;
            }
            // from two rows on, multiplying the codes by the scales pays
            let mut acc = vec![0f64; n];
            for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(blocks * bytes)) {
                acc.fill(0.0);
                // fours of rows as the activations group them, and the rows around them one by one
                let first = from.start.next_multiple_of(4).min(from.end);
                let last = first + (from.end - first) / 4 * 4;
                for b in 0..blocks {
                    let s = small::<K>(w.as_ptr().add(b * bytes));
                    for r in (first..last).step_by(4) {
                        add_small4::<K>(&mut acc[r - from.start..][..4], &s, a, r, b);
                    }
                    for r in (from.start..first).chain(last..from.end) {
                        acc[r - from.start] += dot_small::<K>(&s, a, r * a.stride + 256 * b);
                    }
                }
                y.iter_mut().zip(&acc).for_each(|(y, acc)| *y = *acc as f32);
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn rows_k<const K: u8>(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        unsafe {
            let (n, cols, bytes) = (from.len(), a.cols, kind.block().1);
            let rb = cols / 256 * bytes;
            let zero = [vdupq_n_f32(0.0); 4];
            if n == 1 {
                let base = from.start * a.stride;
                for (y, w) in out.iter_mut().zip(w.chunks_exact(rb)) {
                    let mut acc = zero;
                    for b in 0..cols / 256 {
                        let p = w.as_ptr().add(b * bytes);
                        let (s, m) = scale_vectors::<K>(p);
                        let at = base + 256 * b;
                        acc[0] = add_quad::<K>(acc[0], quad::<K, 0>(p), s[0], m[0], a, at);
                        acc[1] = add_quad::<K>(acc[1], quad::<K, 1>(p), s[1], m[1], a, at + 64);
                        acc[2] = add_quad::<K>(acc[2], quad::<K, 2>(p), s[2], m[2], a, at + 128);
                        acc[3] = add_quad::<K>(acc[3], quad::<K, 3>(p), s[3], m[3], a, at + 192);
                    }
                    *y = total(&acc);
                }
                return;
            }
            // two weight rows at a time share each load of the activations
            let mut acc = vec![zero; 2 * n];
            let pairs = out.len() / n / 2;
            for (y, w) in out.chunks_exact_mut(2 * n).zip(w.chunks_exact(2 * rb)) {
                acc.fill(zero);
                let (a0, a1) = acc.split_at_mut(n);
                for b in 0..cols / 256 {
                    let p = [w.as_ptr().add(b * bytes), w.as_ptr().add(rb + b * bytes)];
                    let sm = p.map(|p| scale_vectors::<K>(p));
                    pair::<K, 0>(a0, a1, p, &sm, a, &from, 256 * b);
                    pair::<K, 1>(a0, a1, p, &sm, a, &from, 256 * b);
                    pair::<K, 2>(a0, a1, p, &sm, a, &from, 256 * b);
                    pair::<K, 3>(a0, a1, p, &sm, a, &from, 256 * b);
                }
                for (y, acc) in y.iter_mut().zip(acc.iter()) {
                    *y = total(acc);
                }
            }
            let (out, w) = (&mut out[pairs * 2 * n..], &w[pairs * 2 * rb..]);
            let mut acc = vec![zero; n];
            for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(rb)) {
                acc.fill(zero);
                for b in 0..cols / 256 {
                    let p = w.as_ptr().add(b * bytes);
                    let (s, m) = scale_vectors::<K>(p);
                    let q = [quad::<K, 0>(p), quad::<K, 1>(p), quad::<K, 2>(p), quad::<K, 3>(p)];
                    for (acc, r) in acc.iter_mut().zip(from.clone()) {
                        for i in 0..4 {
                            acc[i] = add_quad::<K>(acc[i], q[i], s[i], m[i], a, r * a.stride + 256 * b + 64 * i);
                        }
                    }
                }
                for (y, acc) in y.iter_mut().zip(&acc) {
                    *y = total(acc);
                }
            }
        }
    }

    /// Quarter `Q` of a block of two weight rows, against every activation row.
    #[inline(always)]
    unsafe fn pair<const K: u8, const Q: usize>(
        a0: &mut [[float32x4_t; 4]],
        a1: &mut [[float32x4_t; 4]],
        p: [*const u8; 2],
        sm: &[([float32x4_t; 4], [float32x4_t; 4]); 2],
        a: &Activations,
        from: &std::ops::Range<usize>,
        at: usize,
    ) {
        unsafe {
            let (q0, q1) = (mix(quad::<K, Q>(p[0])), mix(quad::<K, Q>(p[1])));
            for ((a0, a1), r) in a0.iter_mut().zip(a1.iter_mut()).zip(from.clone()) {
                let x = load_from(&a.mixed, a, r * a.stride + at + 64 * Q);
                a0[Q] = add_mixed::<K>(a0[Q], q0, sm[0].0[Q], sm[0].1[Q], x);
                a1[Q] = add_mixed::<K>(a1[Q], q1, sm[1].0[Q], sm[1].1[Q], x);
            }
        }
    }

    /// Quarter `Q` of two weight rows' unpacked blocks, against every activation row.
    #[inline(always)]
    unsafe fn pair_any<const K: u8, const Q: usize>(
        a0: &mut [[float32x4_t; 4]],
        a1: &mut [[float32x4_t; 4]],
        u: [&Block; 2],
        a: &Activations,
        from: &std::ops::Range<usize>,
        at: usize,
    ) {
        unsafe {
            let q = u.map(|u| mix(std::array::from_fn(|j| vld1q_s8(u.codes.as_ptr().add(64 * Q + 16 * j).cast()))));
            let s = u.map(|u| vld1q_f32(u.scales.as_ptr().add(4 * Q)));
            let m = u.map(|u| vld1q_f32(u.mins.as_ptr().add(4 * Q)));
            for ((a0, a1), r) in a0.iter_mut().zip(a1.iter_mut()).zip(from.clone()) {
                let x = load_from(&a.mixed, a, r * a.stride + at + 64 * Q);
                a0[Q] = add_mixed::<K>(a0[Q], q[0], s[0], m[0], x);
                a1[Q] = add_mixed::<K>(a1[Q], q[1], s[1], m[1], x);
            }
        }
    }

    /// `unpack_row` of the kind `Kind::ALL[N]`. Apart, so that its loops are compiled the same
    /// whatever kernel calls it: the compiler vectorises some of them only when little is around.
    #[inline(never)]
    fn unpack_row_of<const N: usize>(row: &[u8], blocks: &mut Vec<Block>) {
        unpack_row(const { Kind::ALL[N].1 }, row, blocks)
    }

    /// The pairs of weight rows of `rows_any`, two at a time sharing each load of the activations;
    /// how many rows that was. Apart, so that the loops of one row stay as the compiler wrote them.
    #[inline(never)]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn pairs_any<const N: usize>(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8]) -> usize {
        let kind = const { Kind::ALL[N].1 };
        let (n, rb) = (from.len(), kind.row_bytes(a.cols).expect("whole blocks"));
        let zero = [vdupq_n_f32(0.0); 4];
        let pairs = out.len() / n / 2;
        let (mut acc, mut two) = (vec![zero; 2 * n], [Vec::new(), Vec::new()]);
        for (y, w) in out.chunks_exact_mut(2 * n).zip(w.chunks_exact(2 * rb)) {
            acc.fill(zero);
            let (a0, a1) = acc.split_at_mut(n);
            unpack_row_of::<N>(&w[..rb], &mut two[0]);
            unpack_row_of::<N>(&w[rb..], &mut two[1]);
            for (b, (u0, u1)) in two[0].iter().zip(&two[1]).enumerate() {
                // SAFETY: as in `rows_any`, for each of the two rows.
                unsafe {
                    if kind.has_min() {
                        pair_any::<ANY_MIN, 0>(a0, a1, [u0, u1], a, &from, 256 * b);
                        pair_any::<ANY_MIN, 1>(a0, a1, [u0, u1], a, &from, 256 * b);
                        pair_any::<ANY_MIN, 2>(a0, a1, [u0, u1], a, &from, 256 * b);
                        pair_any::<ANY_MIN, 3>(a0, a1, [u0, u1], a, &from, 256 * b);
                    } else {
                        pair_any::<ANY, 0>(a0, a1, [u0, u1], a, &from, 256 * b);
                        pair_any::<ANY, 1>(a0, a1, [u0, u1], a, &from, 256 * b);
                        pair_any::<ANY, 2>(a0, a1, [u0, u1], a, &from, 256 * b);
                        pair_any::<ANY, 3>(a0, a1, [u0, u1], a, &from, 256 * b);
                    }
                }
            }
            for (y, acc) in y.iter_mut().zip(acc.iter()) {
                // SAFETY: only arithmetic.
                *y = unsafe { total(acc) };
            }
        }
        2 * pairs
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn rows_any<const N: usize>(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8]) {
        let kind = const { Kind::ALL[N].1 };
        let (n, rb) = (from.len(), kind.row_bytes(a.cols).expect("whole blocks"));
        let zero = [vdupq_n_f32(0.0); 4];
        // from two activation rows on, two weight rows at a time share each load of them
        // SAFETY: the same slices as below.
        let done = if n > 1 { unsafe { pairs_any::<N>(out, a, from.clone(), w) } } else { 0 };
        let (out, w) = (&mut out[done * n..], &w[done * rb..]);
        let (mut acc, mut blocks) = (vec![zero; n], Vec::new());
        for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(rb)) {
            acc.fill(zero);
            unpack_row_of::<N>(w, &mut blocks);
            for (b, Block { codes, scales, mins }) in blocks.iter().enumerate() {
                for (acc, r) in acc.iter_mut().zip(from.clone()) {
                    for (i, acc) in acc.iter_mut().enumerate() {
                        let at = r * a.stride + 256 * b + 64 * i;
                        // SAFETY: i < 4, so 64 codes and 4 groups follow in each array; `a` has whole
                        // strides, which are multiples of 256.
                        unsafe {
                            let q = std::array::from_fn(|j| vld1q_s8(codes.as_ptr().add(64 * i + 16 * j).cast()));
                            let (s, m) = (vld1q_f32(scales.as_ptr().add(4 * i)), vld1q_f32(mins.as_ptr().add(4 * i)));
                            *acc = if kind.has_min() {
                                add_quad::<ANY_MIN>(*acc, q, s, m, a, at)
                            } else {
                                add_quad::<ANY>(*acc, q, s, m, a, at)
                            };
                        }
                    }
                }
            }
            for (y, acc) in y.iter_mut().zip(&acc) {
                // SAFETY: only arithmetic.
                *y = unsafe { total(acc) };
            }
        }
    }

    pub fn score4(scores: &mut [f32], q: &[f32], k: &[&[f16]], d: usize, scale: f32) {
        let (len, groups) = (k.len(), q.len() / (4 * d));
        assert!(scores.len() == 4 * groups * len && q.len() == 4 * groups * d && d % 4 == 0 && k.iter().all(|k| k.len() == d));
        // SAFETY: t + i < len, 4 * g + h < 4 * groups and j + 4 <= d, so every access is inside the
        // slices checked above, each key's included.
        unsafe {
            let mut t = 0;
            while t < len {
                let n = (len - t).min(4);
                // the four keys stay in the first-level cache for every four queries
                for g in 0..groups {
                    let q = &q[4 * g * d..][..4 * d];
                    // a known number of keys keeps the 16 sums in registers
                    let acc = match n {
                        4 => keys::<4>(q, k, t, d),
                        3 => keys::<3>(q, k, t, d),
                        2 => keys::<2>(q, k, t, d),
                        _ => keys::<1>(q, k, t, d),
                    };
                    for (i, acc) in acc.iter().enumerate().take(n) {
                        for (h, &v) in acc.iter().enumerate() {
                            *scores.get_unchecked_mut((4 * g + h) * len + t + i) = vaddvq_f32(v) * scale;
                        }
                    }
                }
                t += n;
            }
        }
    }

    /// Four halves from `p` as floats, which they are exactly.
    #[inline(always)]
    unsafe fn halves(p: *const f16) -> float32x4_t {
        unsafe { vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p.cast()))) }
    }

    /// The four queries against keys `t..t + N`, a vector of sums each.
    #[inline(always)]
    unsafe fn keys<const N: usize>(q: &[f32], k: &[&[f16]], t: usize, d: usize) -> [[float32x4_t; 4]; 4] {
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
            for j in (0..d).step_by(4) {
                let qv: [float32x4_t; 4] = std::array::from_fn(|h| vld1q_f32(q.as_ptr().add(h * d + j)));
                for (i, acc) in acc.iter_mut().enumerate().take(N) {
                    let kv = halves(k.get_unchecked(t + i).as_ptr().add(j));
                    for h in 0..4 {
                        acc[h] = vfmaq_f32(acc[h], qv[h], kv);
                    }
                }
            }
            acc
        }
    }

    pub fn mix4(out: &mut [f32], scores: &[f32], v: &[&[f16]], d: usize) {
        let (len, groups) = (v.len(), out.len() / (4 * d));
        assert!(scores.len() == 4 * groups * len && out.len() == 4 * groups * d && d % 4 == 0 && v.iter().all(|v| v.len() == d));
        if len == 0 {
            return out.fill(0.0);
        }
        // SAFETY: t < len, 4 * g + h < 4 * groups and j + 4 * W <= d, so every access is inside the
        // slices checked above, each value's included.
        unsafe {
            let mut j = 0;
            while j < d {
                // 16 values of each output at a time stay in registers over 256 keys, and those
                // keys' values in the first-level cache for every four queries
                let w = ((d - j) / 4).min(4);
                for t in (0..len).step_by(256) {
                    let keys = t..(t + 256).min(len);
                    for g in 0..groups {
                        let (o, s) = (&mut out[4 * g * d..][..4 * d], &scores[4 * g * len..][..4 * len]);
                        match w {
                            1 => values::<1>(o, s, v, d, j, keys.clone()),
                            2 => values::<2>(o, s, v, d, j, keys.clone()),
                            3 => values::<3>(o, s, v, d, j, keys.clone()),
                            _ => values::<4>(o, s, v, d, j, keys.clone()),
                        }
                    }
                }
                j += 4 * w;
            }
        }
    }

    /// Values `j..j + 4 * W` of four outputs, summed over `keys`, after the keys before them.
    #[inline(always)]
    unsafe fn values<const W: usize>(out: &mut [f32], scores: &[f32], v: &[&[f16]], d: usize, j: usize, keys: std::ops::Range<usize>) {
        unsafe {
            let len = v.len();
            let at = |h: usize, c: usize| h * d + j + 4 * c;
            let mut acc: [[float32x4_t; W]; 4] = std::array::from_fn(|h| {
                std::array::from_fn(|c| if keys.start == 0 { vdupq_n_f32(0.0) } else { vld1q_f32(out.as_ptr().add(at(h, c))) })
            });
            for t in keys {
                let vv: [float32x4_t; W] = std::array::from_fn(|c| halves(v.get_unchecked(t).as_ptr().add(j + 4 * c)));
                for (h, acc) in acc.iter_mut().enumerate() {
                    let s = *scores.get_unchecked(h * len + t);
                    for c in 0..W {
                        acc[c] = vfmaq_n_f32(acc[c], vv[c], s);
                    }
                }
            }
            for (h, acc) in acc.iter().enumerate() {
                for (c, &a) in acc.iter().enumerate() {
                    vst1q_f32(out.as_mut_ptr().add(at(h, c)), a);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    pub fn rows(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        for_kind!(kind, rows_of(out, a, from, w))
    }

    fn rows_of<const N: usize>(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8]) {
        let kind = const { Kind::ALL[N].1 };
        if matches!(kind, Kind::Q2K | Kind::Q3K) {
            return small(out, a, from, w, kind);
        }
        let n = from.len();
        let (mut acc, mut blocks) = (vec![[0f32; 16]; n], Vec::new());
        for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(kind.row_bytes(a.cols).expect("whole blocks"))) {
            acc.fill([0.0; 16]);
            unpack_row(kind, w, &mut blocks);
            for (b, u) in blocks.iter().enumerate() {
                for (acc, s) in acc.iter_mut().zip(from.clone()) {
                    let at = s * a.stride + 256 * b;
                    let x = a.codes[at..][..256].try_into().expect("256 of them");
                    let g = at / 16;
                    let part = |v: &[f32]| -> [f32; 16] { v[g..][..16].try_into().expect("16 of them") };
                    add(acc, u, x, &part(&a.scale), if kind.has_min() { Some(part(&a.offset)) } else { None });
                }
            }
            y.iter_mut().zip(&acc).for_each(|(y, acc)| *y = total(acc));
        }
    }

    /// Q2_K and Q3_K: each block's sums exact, as `rows_scalar` makes them.
    fn small(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        let n = from.len();
        let (mut acc, mut blocks) = (vec![0f64; n], Vec::new());
        for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(kind.row_bytes(a.cols).expect("whole blocks"))) {
            acc.fill(0.0);
            unpack_row(kind, w, &mut blocks);
            for (b, (u, raw)) in blocks.iter().zip(w.chunks_exact(kind.span())).enumerate() {
                let (d, dmin, scales, mins) = small_k(kind, raw);
                for (acc, r) in acc.iter_mut().zip(from.clone()) {
                    let at = r * a.stride + 256 * b;
                    let (x, g) = (a.wide[at..][..256].try_into().expect("256 of them"), at / 16);
                    // SAFETY: built for AVX2; every load is inside the arrays, of 16 each, and the
                    // activations' sums, which have 16 for each 256 codes.
                    let (s1, s2) = unsafe {
                        let ld = |v: *const i32| _mm256_loadu_si256(v.cast());
                        let (mut s1, mut s2) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                        for h in 0..2 {
                            s1 = _mm256_add_epi32(s1, _mm256_mullo_epi32(group_sums(u, x, h), ld(scales.as_ptr().add(8 * h))));
                            let sums = ld(a.wide_sum.as_ptr().add(g + 8 * h));
                            s2 = _mm256_add_epi32(s2, _mm256_mullo_epi32(ld(mins.as_ptr().add(8 * h)), sums));
                        }
                        let total = |v: __m256i| std::mem::transmute::<__m256i, [i32; 8]>(v).iter().sum::<i32>();
                        (total(s1), total(s2))
                    };
                    *acc += block_sum(d, dmin, s1, s2, a.wide_scale[at / 256]);
                }
            }
            y.iter_mut().zip(&acc).for_each(|(y, acc)| *y = *acc as f32);
        }
    }

    /// The sums of code x activation of the block's groups `8 * h..8 * h + 8`.
    #[inline(always)]
    unsafe fn group_sums(w: &Block, x: &[i8; 256], h: usize) -> __m256i {
        // SAFETY: built for AVX2; the loads are inside the two arrays, of 256 each, as h < 2.
        unsafe {
            let ones = _mm256_set1_epi16(1);
            // the sums of four products, 32 values a vector: two groups of four sums
            let p: [__m256i; 4] = std::array::from_fn(|i| {
                let at = 128 * h + 32 * i;
                let (w, x) = (_mm256_loadu_si256(w.codes.as_ptr().add(at).cast()), _mm256_loadu_si256(x.as_ptr().add(at).cast()));
                // unsigned by signed is all there is: the weight's sign goes to the activation
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w)), ones)
            });
            let sums = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
            _mm256_permutevar8x32_epi32(sums, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
        }
    }

    /// acc += the block's 16 groups
    #[inline(always)]
    fn add(acc: &mut [f32; 16], w: &Block, x: &[i8; 256], scale: &[f32; 16], offset: Option<[f32; 16]>) {
        // SAFETY: built for AVX2 and FMA; every load and store is inside the arrays, whose lengths
        // are their types'.
        unsafe {
            for h in 0..2 {
                let sums = group_sums(w, x, h);
                let f = |v: &[f32; 16]| _mm256_loadu_ps(v.as_ptr().add(8 * h));
                let v = _mm256_mul_ps(_mm256_cvtepi32_ps(sums), f(scale));
                let mut t = _mm256_fmadd_ps(v, f(&w.scales), f(acc));
                if let Some(o) = &offset {
                    t = _mm256_fnmadd_ps(f(&w.mins), f(o), t);
                }
                _mm256_storeu_ps(acc.as_mut_ptr().add(8 * h), t);
            }
        }
    }
}
