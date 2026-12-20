//! The arithmetic: K-quant rows times int8 activations, and the few float loops.
//!
//! An activation row is rounded to int8 in blocks of 32 with a float scale each, as colibri's
//! integer kernels do. Every weight block is 256 values in 16 groups with a scale each, so a
//! block's products are exact integers per group and only the 16 group sums become floats.
//! The NEON and the scalar kernels do the same float operations in the same order: same bits.
#![allow(unsafe_code)]

use crate::gguf::Kind;
use crate::{Error, Result};
use rayon::prelude::*;

/// Whole weight rows a thread takes at a time.
const GRAIN: usize = 32;

/// A block as 256 unsigned codes: value = scale * (code - bias) - min, a scale and min per 16.
struct Block {
    codes: [u8; 256],
    scales: [f32; 16],
    mins: [f32; 16],
}

fn f16_at(b: &[u8], at: usize) -> f32 {
    half::f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

const fn bias(kind: Kind) -> i32 {
    match kind {
        Kind::Q3K => 4,
        Kind::Q6K => 32,
        _ => 0,
    }
}

/// The scales and mins of a block, one per 16 values.
#[inline(always)]
fn scales(kind: Kind, b: &[u8]) -> ([f32; 16], [f32; 16]) {
    let (mut s, mut m) = ([0.0; 16], [0.0; 16]);
    match kind {
        Kind::Q2K => {
            let (d, dmin) = (f16_at(b, 80), f16_at(b, 82));
            for g in 0..16 {
                s[g] = d * (b[g] & 15) as f32;
                m[g] = dmin * (b[g] >> 4) as f32;
            }
        }
        Kind::Q3K => {
            let (d, sc) = (f16_at(b, 108), &b[96..108]);
            for g in 0..16 {
                let lo = if g < 8 { sc[g] & 15 } else { sc[g - 8] >> 4 };
                let hi = (sc[8 + g % 4] >> (2 * (g / 4))) & 3;
                s[g] = d * ((lo | hi << 4) as i32 - 32) as f32;
            }
        }
        Kind::Q4K | Kind::Q5K => {
            let (d, dmin, sc) = (f16_at(b, 0), f16_at(b, 2), &b[4..16]);
            for g in 0..16 {
                let j = g / 2;
                let (x, y) = if j < 4 {
                    (sc[j] & 63, sc[j + 4] & 63)
                } else {
                    ((sc[j + 4] & 15) | (sc[j - 4] >> 6) << 4, (sc[j + 4] >> 4) | (sc[j] >> 6) << 4)
                };
                s[g] = d * x as f32;
                m[g] = dmin * y as f32;
            }
        }
        Kind::Q6K => {
            let d = f16_at(b, 208);
            for g in 0..16 {
                s[g] = d * (b[192 + g] as i8) as f32;
            }
        }
        Kind::F32 => unreachable!(),
    }
    (s, m)
}

fn unpack(kind: Kind, b: &[u8]) -> Block {
    let (scales, mins) = scales(kind, b);
    let mut codes = [0u8; 256];
    for (i, code) in codes.iter_mut().enumerate() {
        // Q2_K, Q3_K, Q6_K: 2 halves of 4 rows of 32 values; Q4_K, Q5_K: 4 quarters of 2 rows
        let (half, row, j) = (i / 128, i % 128 / 32, i % 32);
        let (quarter, high) = (i / 64, i % 64 / 32);
        *code = match kind {
            Kind::Q2K => (b[16 + 32 * half + j] >> (2 * row)) & 3,
            Kind::Q3K => ((b[32 + 32 * half + j] >> (2 * row)) & 3) | ((b[j] >> (4 * half + row)) & 1) << 2,
            Kind::Q4K => (b[16 + 32 * quarter + j] >> (4 * high)) & 15,
            Kind::Q5K => ((b[48 + 32 * quarter + j] >> (4 * high)) & 15) | ((b[16 + j] >> (2 * quarter + high)) & 1) << 4,
            Kind::Q6K => {
                let low = b[64 * half + 32 * (row % 2) + j] >> (4 * (row / 2));
                (low & 15) | ((b[128 + 32 * half + j] >> (2 * row)) & 3) << 4
            }
            Kind::F32 => unreachable!(),
        };
    }
    Block { codes, scales, mins }
}

/// The weights as floats. `src` is whole rows.
pub fn dequantize(kind: Kind, src: &[u8], out: &mut [f32]) -> Result<()> {
    if kind.row_bytes(out.len()) != Some(src.len()) {
        return Err(Error::Format(format!("{} bytes of {kind:?} are not {} values", src.len(), out.len())));
    }
    if kind == Kind::F32 {
        for (y, b) in out.iter_mut().zip(src.chunks_exact(4)) {
            *y = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        return Ok(());
    }
    let bias = bias(kind);
    for (y, b) in out.chunks_exact_mut(256).zip(src.chunks_exact(kind.block().1)) {
        let u = unpack(kind, b);
        for i in 0..256 {
            y[i] = u.scales[i / 16] * (u.codes[i] as i32 - bias) as f32 - u.mins[i / 16];
        }
    }
    Ok(())
}

/// Activation rows as int8. The sums and scales are kept per 16 values, the weights' groups.
#[derive(Default)]
pub struct Activations {
    cols: usize,
    codes: Vec<i8>,
    scale: Vec<f32>,
    sum: Vec<i32>,
    /// scale * sum: what a weight group's min multiplies.
    offset: Vec<f32>,
}

impl Activations {
    /// `x` is whole rows of `cols`, a multiple of 32.
    pub fn set(&mut self, x: &[f32], cols: usize) {
        assert!(cols > 0 && cols % 32 == 0 && x.len() % cols == 0);
        self.cols = cols;
        self.codes.resize(x.len(), 0);
        for v in [&mut self.scale, &mut self.offset] {
            v.resize(x.len() / 16, 0.0);
        }
        self.sum.resize(x.len() / 16, 0);
        let g = cols / 16;
        let rows = (x.par_chunks_exact(cols), self.codes.par_chunks_exact_mut(cols), self.scale.par_chunks_exact_mut(g));
        let sums = (self.sum.par_chunks_exact_mut(g), self.offset.par_chunks_exact_mut(g));
        (rows, sums).into_par_iter().with_min_len(8).for_each(|((x, codes, scales), (sums, offsets))| {
            for (b, (x, codes)) in x.chunks_exact(32).zip(codes.chunks_exact_mut(32)).enumerate() {
                let (scale, s) = quantize(x.try_into().unwrap(), codes.try_into().unwrap());
                for (i, s) in s.into_iter().enumerate() {
                    scales[2 * b + i] = scale;
                    sums[2 * b + i] = s;
                    offsets[2 * b + i] = scale * s as f32;
                }
            }
        });
    }
    /// The chosen rows of `src`, in order.
    pub fn gather(&mut self, src: &Activations, rows: &[u32]) {
        let (c, g) = (src.cols, src.cols / 16);
        self.cols = c;
        self.codes.clear();
        self.scale.clear();
        self.sum.clear();
        self.offset.clear();
        for &r in rows {
            let r = r as usize;
            self.codes.extend_from_slice(&src.codes[r * c..][..c]);
            self.scale.extend_from_slice(&src.scale[r * g..][..g]);
            self.sum.extend_from_slice(&src.sum[r * g..][..g]);
            self.offset.extend_from_slice(&src.offset[r * g..][..g]);
        }
    }
    pub fn rows(&self) -> usize {
        self.codes.len().checked_div(self.cols).unwrap_or(0)
    }
}

#[cfg(not(target_arch = "aarch64"))]
use quantize_scalar as quantize;

#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn quantize_scalar(x: &[f32; 32], codes: &mut [i8; 32]) -> (f32, [i32; 2]) {
    let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
    let mut sums = [0; 2];
    for i in 0..32 {
        codes[i] = ((x[i] * inv).round_ties_even() as i32).clamp(-127, 127) as i8;
        sums[i / 16] += codes[i] as i32;
    }
    (max / 127.0, sums)
}

/// `out[r * rows + s]` = weight row `first + r` . activation row `s`, for as many weight rows as
/// `out` holds. One thread.
pub fn rows(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind, first: usize) {
    let n = from.len();
    assert!(from.end <= a.rows() && n > 0 && out.len() % n == 0);
    let rb = kind.row_bytes(a.cols).expect("rows of whole blocks");
    let w = &w[first * rb..][..out.len() / n * rb];
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the CPU has dotprod, and the slices above bound every row read.
        return unsafe { neon::rows(out, a, from, w, kind) };
    }
    rows_scalar(out, a, from, w, kind);
}

/// The reference for `rows`: the same operations, a lane at a time.
#[doc(hidden)]
pub fn rows_scalar(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
    let (n, cols, bias) = (from.len(), a.cols, bias(kind));
    let has_min = matches!(kind, Kind::Q2K | Kind::Q4K | Kind::Q5K);
    let mut acc = vec![[0f32; 16]; n];
    for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(kind.row_bytes(cols).unwrap())) {
        acc.fill([0.0; 16]);
        for (b, block) in w.chunks_exact(kind.block().1).enumerate() {
            let u = unpack(kind, block);
            for (acc, s) in acc.iter_mut().zip(from.clone()) {
                let x = &a.codes[s * cols + 256 * b..][..256];
                let at = (s * cols + 256 * b) / 16;
                for g in 0..16 {
                    let dot: i32 = (16 * g..16 * g + 16).map(|i| u.codes[i] as i32 * x[i] as i32).sum();
                    let v = (dot - bias * a.sum[at + g]) as f32 * a.scale[at + g];
                    acc[g] = v.mul_add(u.scales[g], acc[g]);
                    if has_min {
                        acc[g] = (-u.mins[g]).mul_add(a.offset[at + g], acc[g]);
                    }
                }
            }
        }
        for (y, t) in y.iter_mut().zip(&acc) {
            let lane = |l: usize| (t[l] + t[4 + l]) + (t[8 + l] + t[12 + l]);
            *y = (lane(0) + lane(1)) + (lane(2) + lane(3));
        }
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
fn exp(x: f32) -> f32 {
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
    let max = x.iter().fold(f32::MIN, |m, &v| if v > m { v } else { m });
    let mut acc = [0f32; 8];
    for x in x.chunks_mut(8) {
        for (x, a) in x.iter_mut().zip(&mut acc) {
            *x = exp(*x - max);
            *a += *x;
        }
    }
    let inv = 1.0 / acc.iter().sum::<f32>();
    x.iter_mut().for_each(|x| *x *= inv);
}

/// g = silu(g) * u
pub fn silu_mul(g: &mut [f32], u: &[f32]) {
    for (g, u) in g.iter_mut().zip(u) {
        *g = *g / (1.0 + exp(-*g)) * u;
    }
}

/// The cosines and sines of a position, for `rope`.
pub fn rope_angles(pos: usize, head_dim: usize, theta: f32, out: &mut Vec<(f32, f32)>) {
    out.clear();
    out.extend((0..head_dim / 2).map(|j| {
        let angle = pos as f32 * theta.powf(-2.0 * j as f32 / head_dim as f32);
        (angle.cos(), angle.sin())
    }));
}

/// Rotates the pairs (j, j + half).
pub fn rope(head: &mut [f32], angles: &[(f32, f32)]) {
    let (lo, hi) = head.split_at_mut(angles.len());
    for ((a, b), (cos, sin)) in lo.iter_mut().zip(hi).zip(angles) {
        (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
    }
}

/// Attention of one to four queries over the same keys: `out` = softmax(q . k * scale) . v.
/// All are rows of `d`, a multiple of 4.
pub fn attend(out: &mut [f32], q: &[f32], k: &[f32], v: &[f32], d: usize, scale: f32) {
    let len = k.len() / d;
    assert!(d > 0 && d % 4 == 0 && q.len() <= 4 * d && out.len() == q.len() && v.len() == k.len() && k.len() == len * d);
    if q.len() < 4 * d {
        let (mut q4, mut o4) = (q.to_vec(), vec![0.0; 4 * d]);
        q4.resize(4 * d, 0.0);
        attend(&mut o4, &q4, k, v, d, scale);
        return out.copy_from_slice(&o4[..q.len()]);
    }
    let mut scores = vec![0.0; 4 * len];
    score4(&mut scores, q, k, d, scale);
    for s in scores.chunks_exact_mut(len) {
        softmax(s);
    }
    mix4(out, &scores, v, d);
}

#[cfg(not(target_arch = "aarch64"))]
fn score4(scores: &mut [f32], q: &[f32], k: &[f32], d: usize, scale: f32) {
    for (s, q) in scores.chunks_exact_mut(k.len() / d).zip(q.chunks_exact(d)) {
        for (s, k) in s.iter_mut().zip(k.chunks_exact(d)) {
            *s = dot(q, k) * scale;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn mix4(out: &mut [f32], scores: &[f32], v: &[f32], d: usize) {
    out.fill(0.0);
    for (o, s) in out.chunks_exact_mut(d).zip(scores.chunks_exact(v.len() / d)) {
        for (s, v) in s.iter().zip(v.chunks_exact(d)) {
            for (o, v) in o.iter_mut().zip(v) {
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
    use std::arch::aarch64::*;

    pub fn quantize(x: &[f32; 32], codes: &mut [i8; 32]) -> (f32, [i32; 2]) {
        // SAFETY: NEON is part of aarch64; every load and store is inside the two arrays.
        unsafe {
            let v: [float32x4_t; 8] = std::array::from_fn(|i| vld1q_f32(x.as_ptr().add(4 * i)));
            let m = v.iter().fold(vdupq_n_f32(0.0), |m, &v| vmaxnmq_f32(m, vabsq_f32(v)));
            let max = vmaxnmvq_f32(m);
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            let q = v.map(|v| vcvtnq_s32_f32(vmulq_n_f32(v, inv)));
            let mut sums = [0; 2];
            for h in 0..2 {
                let n = |i| vcombine_s16(vqmovn_s32(q[4 * h + i]), vqmovn_s32(q[4 * h + i + 1]));
                let b = vcombine_s8(vqmovn_s16(n(0)), vqmovn_s16(n(2)));
                let b = vmaxq_s8(b, vdupq_n_s8(-127));
                vst1q_s8(codes.as_mut_ptr().add(16 * h), b);
                sums[h] = vaddlvq_s8(b) as i32;
            }
            (max / 127.0, sums)
        }
    }

    const Q2: u8 = 2;
    const Q3: u8 = 3;
    const Q4: u8 = 4;
    const Q5: u8 = 5;
    const Q6: u8 = 6;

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

    #[inline(always)]
    unsafe fn widen(v: int8x16_t, d: f32) -> [float32x4_t; 4] {
        unsafe {
            let (lo, hi) = (vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v));
            [vmovl_s16(vget_low_s16(lo)), vmovl_high_s16(lo), vmovl_s16(vget_low_s16(hi)), vmovl_high_s16(hi)]
                .map(|v| vmulq_n_f32(vcvtq_f32_s32(v), d))
        }
    }

    /// `scales` in vectors.
    #[inline(always)]
    unsafe fn scale_vectors<const K: u8>(b: *const u8) -> ([float32x4_t; 4], [float32x4_t; 4]) {
        unsafe {
            let f16 = |at: usize| half::f16::from_bits(u16::from_le_bytes([*b.add(at), *b.add(at + 1)])).to_f32();
            let zero = [vdupq_n_f32(0.0); 4];
            match K {
                Q2 => {
                    let v = vld1q_u8(b);
                    let (s, m) = (vandq_u8(v, vdupq_n_u8(15)), vshrq_n_u8::<4>(v));
                    (widen(vreinterpretq_s8_u8(s), f16(80)), widen(vreinterpretq_s8_u8(m), f16(82)))
                }
                Q3 => {
                    let lo = vld1_u8(b.add(96));
                    let lo = vcombine_u8(vand_u8(lo, vdup_n_u8(15)), vshr_n_u8::<4>(lo));
                    let hi = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes([*b.add(104), *b.add(105), *b.add(106), *b.add(107)])));
                    const SHIFT: [i8; 16] = [4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0, -2, -2, -2, -2];
                    let hi = vandq_u8(vshlq_u8(hi, vld1q_s8(SHIFT.as_ptr())), vdupq_n_u8(0x30));
                    let s = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, hi)), vdupq_n_s8(32));
                    (widen(s, f16(108)), zero)
                }
                Q6 => (widen(vld1q_s8(b.add(192).cast()), f16(208)), zero),
                _ => {
                    let (s, m) = scales(Kind::Q4K, std::slice::from_raw_parts(b, 16));
                    let v = |a: &[f32; 16]| std::array::from_fn(|i| vld1q_f32(a.as_ptr().add(4 * i)));
                    (v(&s), v(&m))
                }
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn rows(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        unsafe {
            match kind {
                Kind::Q2K => rows_k::<Q2>(out, a, from, w, kind),
                Kind::Q3K => rows_k::<Q3>(out, a, from, w, kind),
                Kind::Q4K => rows_k::<Q4>(out, a, from, w, kind),
                Kind::Q5K => rows_k::<Q5>(out, a, from, w, kind),
                Kind::Q6K => rows_k::<Q6>(out, a, from, w, kind),
                Kind::F32 => unreachable!(),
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
        unsafe {
            let x = a.codes.as_ptr().add(at);
            let g = at / 16;
            let zero = vdupq_n_s32(0);
            let p0 = vdotq_s32(zero, w[0], vld1q_s8(x));
            let p1 = vdotq_s32(zero, w[1], vld1q_s8(x.add(16)));
            let p2 = vdotq_s32(zero, w[2], vld1q_s8(x.add(32)));
            let p3 = vdotq_s32(zero, w[3], vld1q_s8(x.add(48)));
            let mut p = vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3));
            if K == Q3 || K == Q6 {
                let bias = if K == Q3 { 4 } else { 32 };
                p = vmlsq_s32(p, vld1q_s32(a.sum.as_ptr().add(g)), vdupq_n_s32(bias));
            }
            let v = vmulq_f32(vcvtq_f32_s32(p), vld1q_f32(a.scale.as_ptr().add(g)));
            let acc = vfmaq_f32(acc, v, scale);
            if K == Q3 || K == Q6 { acc } else { vfmsq_f32(acc, min, vld1q_f32(a.offset.as_ptr().add(g))) }
        }
    }

    #[inline(always)]
    unsafe fn total(t: &[float32x4_t; 4]) -> f32 {
        unsafe { vaddvq_f32(vaddq_f32(vaddq_f32(t[0], t[1]), vaddq_f32(t[2], t[3]))) }
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn rows_k<const K: u8>(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        unsafe {
            let (n, cols, bytes) = (from.len(), a.cols, kind.block().1);
            let rb = cols / 256 * bytes;
            let zero = [vdupq_n_f32(0.0); 4];
            if n == 1 {
                let base = from.start * cols;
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
            let mut acc = vec![zero; n];
            for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(rb)) {
                acc.fill(zero);
                for b in 0..cols / 256 {
                    let p = w.as_ptr().add(b * bytes);
                    let (s, m) = scale_vectors::<K>(p);
                    let q = [quad::<K, 0>(p), quad::<K, 1>(p), quad::<K, 2>(p), quad::<K, 3>(p)];
                    for (acc, r) in acc.iter_mut().zip(from.clone()) {
                        for i in 0..4 {
                            acc[i] = add_quad::<K>(acc[i], q[i], s[i], m[i], a, r * cols + 256 * b + 64 * i);
                        }
                    }
                }
                for (y, acc) in y.iter_mut().zip(&acc) {
                    *y = total(acc);
                }
            }
        }
    }

    pub fn score4(scores: &mut [f32], q: &[f32], k: &[f32], d: usize, scale: f32) {
        let len = k.len() / d;
        assert!(scores.len() == 4 * len && q.len() == 4 * d && d % 4 == 0);
        // SAFETY: t + i < len and j + 4 <= d, so every access is inside the slices checked above.
        unsafe {
            let mut t = 0;
            while t < len {
                let n = (len - t).min(4);
                let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
                for j in (0..d).step_by(4) {
                    let qv: [float32x4_t; 4] = std::array::from_fn(|h| vld1q_f32(q.as_ptr().add(h * d + j)));
                    for (i, acc) in acc.iter_mut().enumerate().take(n) {
                        let kv = vld1q_f32(k.as_ptr().add((t + i) * d + j));
                        for h in 0..4 {
                            acc[h] = vfmaq_f32(acc[h], qv[h], kv);
                        }
                    }
                }
                for (i, acc) in acc.iter().enumerate().take(n) {
                    for (h, &v) in acc.iter().enumerate() {
                        *scores.get_unchecked_mut(h * len + t + i) = vaddvq_f32(v) * scale;
                    }
                }
                t += n;
            }
        }
    }

    pub fn mix4(out: &mut [f32], scores: &[f32], v: &[f32], d: usize) {
        let len = v.len() / d;
        assert!(scores.len() == 4 * len && out.len() == 4 * d && d % 4 == 0);
        out.fill(0.0);
        // SAFETY: t + i < len and j + 4 <= d, so every access is inside the slices checked above.
        unsafe {
            let mut t = 0;
            while t < len {
                let n = (len - t).min(4);
                let s: [[f32; 4]; 4] = std::array::from_fn(|h| std::array::from_fn(|i| if i < n { scores[h * len + t + i] } else { 0.0 }));
                let s = s.map(|s| vld1q_f32(s.as_ptr()));
                for j in (0..d).step_by(4) {
                    let vv: [float32x4_t; 4] =
                        std::array::from_fn(|i| if i < n { vld1q_f32(v.as_ptr().add((t + i) * d + j)) } else { vdupq_n_f32(0.0) });
                    for (h, &s) in s.iter().enumerate() {
                        let o = out.as_mut_ptr().add(h * d + j);
                        let mut x = vld1q_f32(o);
                        x = vfmaq_laneq_f32::<0>(x, vv[0], s);
                        x = vfmaq_laneq_f32::<1>(x, vv[1], s);
                        x = vfmaq_laneq_f32::<2>(x, vv[2], s);
                        x = vfmaq_laneq_f32::<3>(x, vv[3], s);
                        vst1q_f32(o, x);
                    }
                }
                t += n;
            }
        }
    }
}
