//! The arithmetic: weight rows times int8 activations, and the few float loops.
//!
//! An activation row is rounded to int8 in blocks of 32 with a float scale each, as colibri's
//! integer kernels do. Weights are 256 values at a time in 16 groups with a scale each, so their
//! products are exact integers per group and only the 16 group sums become floats. The K kinds go
//! further: their scales are small integers too. Q2_K and Q3_K, as llama.cpp's K kernels, round
//! the row again in blocks of 256, so that a block's whole sum is an exact integer, which becomes a
//! float once. Q4_K, Q5_K and Q6_K keep the rounding by 32, twice as close to unrounded rows as
//! llama.cpp's: the sum of each 32 values is an exact integer, which becomes a float against those
//! activations' scale. The NEON, the AVX2 and the scalar kernels do the same float operations in
//! the same order: same bits.
#![allow(unsafe_code)]

pub use crate::formats::two_bits;
use crate::formats::{Block, Kind, for_kind, small_k, unpack};
use crate::sys::Number;
use crate::{Error, Result};
use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

mod codes;

/// Whole weight rows a thread takes at a time.
pub const GRAIN: usize = 32;
/// The activation rows that a step of writing has at most: the one of a token, and those of the
/// guesses after it. So few are as slow as memory gives the weights, and not as the products are.
pub const FEW: usize = 8;

/// The weights as floats. `src` is a whole row, or several of whole blocks of 256.
pub fn dequantize(kind: Kind, src: &[u8], out: &mut [f32]) -> Result<()> {
    if kind.is_whole() {
        return Err(Error::Format(format!("weights of {kind:?} go eight rows together")));
    }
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
    /// Two to `FEW` rows of `codes` as `neon::few_k` takes them, made ready once for all the weights
    /// they multiply: a block after another, of each four rows.
    #[cfg(target_arch = "aarch64")]
    few: Vec<neon::Four>,
    /// Rounded with one scale that the weights gave, for those of whole numbers: `codes` alone.
    fixed: bool,
}

impl Activations {
    /// `x` is whole rows of `cols`, a multiple of 32.
    pub fn set(&mut self, x: &[f32], cols: usize) {
        self.set_with(x, cols, true);
    }

    /// `set`, and the rounding by 256 that only Q2_K and Q3_K take if `wide`.
    pub fn set_with(&mut self, x: &[f32], cols: usize, wide: bool) {
        assert!(cols > 0 && x.len() % cols == 0);
        self.resize(x.len() / cols, cols, wide, false);
        let (stride, g) = (self.stride, self.stride / 16);
        let rows = (x.par_chunks_exact(cols), self.codes.par_chunks_exact_mut(stride), self.scale.par_chunks_exact_mut(g));
        let sums = (self.sum.par_chunks_exact_mut(g), self.offset.par_chunks_exact_mut(g));
        (rows, sums).into_par_iter().with_min_len(8).for_each(|((x, codes, scales), (sums, offsets))| {
            for (b, (x, codes)) in x.chunks_exact(32).zip(codes.chunks_exact_mut(32)).enumerate() {
                let s = &mut sums[2 * b..][..2];
                let scale = quantize(x, codes, s);
                scales[2 * b..][..2].fill(scale);
                offsets[2 * b] = scale * s[0] as f32;
                offsets[2 * b + 1] = scale * s[1] as f32;
            }
        });
        if wide {
            let rows = (x.par_chunks_exact(cols), self.wide.par_chunks_exact_mut(stride));
            let sums = (self.wide_scale.par_chunks_exact_mut(stride / 256), self.wide_sum.par_chunks_exact_mut(g));
            (rows, sums).into_par_iter().with_min_len(8).for_each(|((x, wide), (wide_scale, wide_sum))| {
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
            });
        }
        self.split_sums();
        self.mix();
    }

    /// `x`'s rows rounded with `scale`, for weights of whole numbers, whose kernels take the codes alone.
    pub fn set_fixed(&mut self, x: &[f32], cols: usize, scale: f32) {
        assert!(cols > 0 && x.len() % cols == 0);
        self.resize(x.len() / cols, cols, false, true);
        let rows = x.par_chunks_exact(cols).zip(self.codes.par_chunks_exact_mut(self.stride));
        rows.with_min_len(8).for_each(|(x, codes)| fix(x, scale, codes));
    }

    /// Room for so many rows, in that of the rows before: for their codes alone if they are `fixed`.
    fn resize(&mut self, rows: usize, cols: usize, wide: bool, fixed: bool) {
        assert!(cols % 32 == 0);
        let stride = cols.next_multiple_of(256);
        if self.cols != cols && stride != cols {
            // what is past the end of the rows has to be zero
            *self = Activations::default();
        }
        (self.cols, self.stride, self.fixed) = (cols, stride, fixed);
        let n = rows * stride;
        let (w, g) = (if wide { n } else { 0 }, if fixed { 0 } else { n / 16 });
        self.codes.resize(n, 0);
        self.wide.resize(w, 0);
        for v in [&mut self.scale, &mut self.offset] {
            v.resize(g, 0.0);
        }
        self.sum.resize(g, 0);
        self.wide_sum.resize(w / 16, 0);
        self.wide_scale.resize(w / 256, 0.0);
    }

    /// `mixed` and `few` from `codes`.
    fn mix(&mut self) {
        self.mixed.clear();
        #[cfg(target_arch = "aarch64")]
        {
            if self.rows() > 1 {
                self.mixed.resize(self.codes.len(), 0);
                let rows = self.mixed.par_chunks_exact_mut(self.stride).zip(self.codes.par_chunks_exact(self.stride));
                rows.with_min_len(8).for_each(|(m, c)| neon::mix_codes(c, m));
            }
            neon::set_few(self);
        }
    }

    /// `fours` from `wide_sum`.
    fn split_sums(&mut self) {
        let (blocks, g, rows) = (self.stride / 256, self.stride / 16, self.rows());
        self.fours.clear();
        if !cfg!(target_arch = "aarch64") || rows == 0 || self.wide_sum.is_empty() {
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
            if !src.wide.is_empty() {
                self.wide.extend_from_slice(&src.wide[r * c..][..c]);
                self.wide_scale.extend_from_slice(&src.wide_scale[r * c / 256..][..c / 256]);
                self.wide_sum.extend_from_slice(&src.wide_sum[r * g..][..g]);
            }
        }
        self.split_sums();
        self.mix();
    }
    /// What the kernels of Q4_K, Q5_K and Q6_K take: the codes, rows filled up to whole blocks of 256,
    /// and the scale and the offset of each 16.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn parts(&self) -> (&[i8], &[f32], &[f32]) {
        (&self.codes, &self.scale, &self.offset)
    }
    pub fn rows(&self) -> usize {
        self.codes.len().checked_div(self.stride).unwrap_or(0)
    }
}

/// Rows of activations that a team rounds in parts, as `set_with` does without the rounding by 256, or as
/// `set_fixed`: in atomics, so that no member writes what another reads. For each 32 values, their codes,
/// eight in each of four, and in the last their scale and the sums of each 16, if they have one of their own.
pub(crate) struct Rounded(Vec<[AtomicU64; 5]>);

impl Rounded {
    /// For so many values in all.
    pub(crate) fn new(values: usize) -> Rounded {
        Rounded(std::iter::repeat_with(Default::default).take(values / 32).collect())
    }
    /// The values from `at` on, whole 32s, rounded with the scale `fixed` if there is one.
    pub(crate) fn put(&self, at: usize, x: &[f32], fixed: Option<f32>) {
        assert!(at % 32 == 0 && x.len() % 32 == 0);
        for (x, to) in x.as_chunks::<32>().0.iter().zip(&self.0[at / 32..][..x.len() / 32]) {
            let (mut codes, mut sums) = ([0; 32], [0; 2]);
            let scale = match fixed {
                Some(scale) => {
                    fix(x, scale, &mut codes);
                    scale
                }
                None => quantize(x, &mut codes, &mut sums),
            };
            for (to, codes) in to.iter().zip(codes.as_chunks::<8>().0) {
                to.store(u64::from_le_bytes(codes.map(|c| c as u8)), Relaxed);
            }
            // a sum of 16 codes fits in 16 bits
            to[4].store((scale.to_bits() as u64) << 32 | (sums[0] as u16 as u64) << 16 | sums[1] as u16 as u64, Relaxed);
        }
    }
    /// The first `rows` rows of `cols`, that a fixed scale rounded or not.
    pub(crate) fn get(&self, rows: usize, cols: usize, fixed: bool, a: &mut Activations) {
        a.resize(rows, cols, false, fixed);
        let bytes = |c: u64| c.to_le_bytes().map(|c| c as i8);
        for r in 0..rows {
            let (at, g, from) = (r * a.stride, r * a.stride / 16, &self.0[r * cols / 32..][..cols / 32]);
            let codes = a.codes[at..][..cols].as_chunks_mut::<8>().0.as_chunks_mut::<4>().0;
            if fixed {
                codes.iter_mut().zip(from).for_each(|(codes, from)| *codes = std::array::from_fn(|i| bytes(from[i].load(Relaxed))));
                continue;
            }
            let [scale, offset] = [&mut a.scale, &mut a.offset].map(|v| v[g..][..cols / 16].as_chunks_mut::<2>().0);
            let sums = a.sum[g..][..cols / 16].as_chunks_mut::<2>().0;
            let parts = from.iter().zip(codes).zip(scale.iter_mut().zip(offset).zip(sums));
            for ((from, codes), ((scale, offset), sums)) in parts {
                let [c0, c1, c2, c3, rest] = from.each_ref().map(|v| v.load(Relaxed));
                *codes = [c0, c1, c2, c3].map(bytes);
                let s = f32::from_bits((rest >> 32) as u32);
                *sums = [(rest >> 16) as i16 as i32, rest as i16 as i32];
                (*scale, *offset) = ([s; 2], sums.map(|sum| s * sum as f32));
            }
        }
        if !fixed {
            a.split_sums();
            a.mix();
        }
    }
}

/// `x` over `scale` as the nearest whole numbers of 8 bits.
fn fix(x: &[f32], scale: f32, codes: &mut [i8]) {
    codes.iter_mut().zip(x).for_each(|(c, x)| *c = (x / scale).round_ties_even().clamp(-128.0, 127.0) as i32 as i8);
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

/// `x`, whole blocks of 32 values, as Q8_0: each block's scale, in f16, and its codes.
pub(crate) fn q8(x: &[f32], out: &mut [u8]) {
    for (x, out) in x.chunks_exact(32).zip(out.chunks_exact_mut(34)) {
        let mut codes = [0; 32];
        let scale = quantize(x, &mut codes, &mut [0; 2]);
        out[..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
        out[2..].iter_mut().zip(codes).for_each(|(b, c)| *b = c as u8);
    }
}

/// The codes of 16 values times `by`: whole numbers of six bits.
#[inline(always)]
fn in_six(x: &[f32; 16], by: f32) -> [f32; 16] {
    let mut codes = [0.0; 16];
    codes.iter_mut().zip(x).for_each(|(c, x)| *c = (x * by).round_ties_even().clamp(-32.0, 31.0));
    codes
}

/// The scale for 16 values that leaves the least squared error of five: those with which the farthest from zero is
/// -32, -31, -30, -29 or -28 of them.
#[inline(always)]
fn scale_in_six(x: &[f32; 16]) -> f32 {
    // in an order of its own, which any vectors keep: the same bits on every machine
    let sum = |v: [f32; 16]| {
        let mut s = [0.0; 4];
        v.as_chunks::<4>().0.iter().for_each(|v| (0..4).for_each(|i| s[i] += v[i]));
        (s[0] + s[1]) + (s[2] + s[3])
    };
    let (mut low, mut high) = ([0.0f32; 4], [0.0f32; 4]);
    for x in x.as_chunks::<4>().0 {
        (0..4).for_each(|i| (low[i], high[i]) = (low[i].min(x[i]), high[i].max(x[i])));
    }
    let (low, high) = (low.into_iter().fold(0.0, f32::min), high.into_iter().fold(0.0, f32::max));
    let far = if high > -low { high } else { low };
    let (mut most, mut scale) = (0.0, 0.0);
    for steps in [32.0, 31.0, 30.0, 29.0, 28.0] {
        let codes = in_six(x, -steps / far);
        let of_x = sum(std::array::from_fn(|i| x[i] * codes[i]));
        let of_codes = sum(std::array::from_fn(|i| codes[i] * codes[i]));
        // what the codes, at their best scale, take off the squares of x: nothing, of zeros
        let explained = of_x * of_x / of_codes;
        if explained > most {
            (most, scale) = (explained, of_x / of_codes);
        }
    }
    scale
}

/// `x`, whole blocks of 256 values, as Q6_K: 16 scales of eight bits for as many values each, in steps of an f16, and
/// the codes. With some 6 % less error than ggml's own rounding, which tries nineteen scales nearer to one another.
pub fn q6k(x: &[f32], out: &mut [u8]) {
    for (x, out) in x.as_chunks::<256>().0.iter().zip(out.as_chunks_mut::<210>().0) {
        let groups = x.as_chunks::<16>().0;
        let scales: [f32; 16] = std::array::from_fn(|g| scale_in_six(&groups[g]));
        let far = scales.iter().fold(0.0, |m: f32, &s| if s.abs() > m.abs() { s } else { m });
        out.fill(0);
        if far == 0.0 {
            continue;
        }
        let step = f16::from_f32(far / -128.0);
        out[208..].copy_from_slice(&step.to_le_bytes());
        let mut codes = [0u8; 256];
        for (g, codes) in codes.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let scale = (scales[g] * (-128.0 / far)).round_ties_even().min(127.0);
            out[192 + g] = scale as i8 as u8;
            let by = if scale == 0.0 { 0.0 } else { 1.0 / (step.to_f32() * scale) };
            codes.iter_mut().zip(in_six(&groups[g], by)).for_each(|(b, c)| *b = (c + 32.0) as u8);
        }
        // of every 128, the low four bits of two codes in a byte, and then the high two of four
        for (half, c) in codes.as_chunks::<128>().0.iter().enumerate() {
            for i in 0..64 {
                out[64 * half + i] = c[i] & 15 | (c[i + 64] & 15) << 4;
            }
            for i in 0..32 {
                out[128 + 32 * half + i] = c[i] >> 4 | c[i + 32] >> 4 << 2 | c[i + 64] >> 4 << 4 | c[i + 96] >> 4 << 6;
            }
        }
    }
}

/// `out[r * rows + s]` = weight row `first + r` . activation row `s`, for as many weight rows as
/// `out` holds. One thread.
pub fn rows(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind, first: usize) {
    let n = from.len();
    assert!(from.end <= a.rows() && n > 0 && out.len() % n == 0);
    assert!(a.wide.len() == a.codes.len() || !matches!(kind, Kind::Q2K | Kind::Q3K), "Q2_K and Q3_K take the rounding by 256");
    assert!(a.fixed == kind.is_whole(), "{kind:?} takes the other rounding");
    let rb = kind.row_bytes(a.cols).expect("rows of whole blocks");
    let w = &w[first * rb..][..out.len() / n * rb];
    if kind.is_whole() {
        assert!(first % 8 == 0 && out.len() % (8 * n) == 0, "weights of whole numbers go eight rows together");
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the CPU has dotprod, and the slices above bound every row read.
            return unsafe { neon::rows_whole(out, a, from, w, kind) };
        }
        return rows_whole(out, a, from, w, kind);
    }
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

/// What eight rows of whole numbers start with: the multiplier of each, the scale that the activations
/// are rounded with, that of the outputs, and zeros to the end of a line of the cache.
const HEAD: usize = 64;

/// Number `i` of a head.
fn head(w: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(w[4 * i..][..4].try_into().expect("4 bytes"))
}

/// The scale that weights of whole numbers want their activations rounded with.
pub(crate) fn input_scale(w: &[u8]) -> f32 {
    head(w, 8)
}

/// The scale of their outputs.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn output_scale(w: &[u8]) -> f32 {
    head(w, 9)
}

/// Eight rows of whole numbers, one after another in `codes`, as W4a8 and W8a8 have them: a head, and
/// then four bytes of each row in turn. In W4a8 each 16 bytes of a row are 32 values, the first 16 in
/// their low halves. So a pass over the weights is one run of memory, and one product adds up four rows.
pub fn eight_whole(kind: Kind, codes: &[i8], scales: &[f32; 8], input: f32, output: f32, out: &mut [u8]) {
    let cols = codes.len() / 8;
    assert!(kind.is_whole() && Some(out.len()) == kind.row_bytes(cols).map(|b| 8 * b));
    let (head, out) = out.split_at_mut(HEAD);
    let multipliers = scales.iter().map(|&s| (input as f64 * s as f64 / output as f64) as f32);
    let numbers = multipliers.chain([input, output]).chain(std::iter::repeat(0.0));
    head.chunks_exact_mut(4).zip(numbers).for_each(|(h, v)| h.copy_from_slice(&v.to_le_bytes()));
    for (g, out) in out.chunks_exact_mut(32).enumerate() {
        for (r, out) in out.chunks_exact_mut(4).enumerate() {
            let row = &codes[r * cols..][..cols];
            for (k, out) in out.iter_mut().enumerate() {
                *out = match kind {
                    Kind::W4a8 => {
                        let i = g / 4 * 32 + g % 4 * 4 + k;
                        row[i] as u8 & 15 | (row[i + 16] as u8) << 4
                    }
                    _ => row[4 * g + k] as u8,
                };
            }
        }
    }
}

/// `rows` of W4a8 and W8a8: each sum is a whole number, rounded once to a float if it is not below 2^24,
/// so its order does not matter and any processor gives the same bits.
///
/// shortcut: x86 has only this one, which the compiler vectorises as it can; a kernel of its own when
/// someone writes with these weights there.
fn rows_whole(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
    let n = from.len();
    let bytes = 8 * kind.row_bytes(a.cols).expect("rows of whole blocks");
    for (y, w) in out.chunks_exact_mut(8 * n).zip(w.chunks_exact(bytes)) {
        let (h, w) = w.split_at(HEAD);
        for (s, r) in from.clone().enumerate() {
            let (x, mut sums) = (&a.codes[r * a.stride..][..a.cols], [0i32; 8]);
            let mut add = |w: &[u8], x: &[i8], value: fn(u8) -> i32| {
                for (sum, w) in sums.iter_mut().zip(w.chunks_exact(4)) {
                    *sum += w.iter().zip(x).map(|(&w, &x)| value(w) * x as i32).sum::<i32>();
                }
            };
            for (g, w) in w.chunks_exact(32).enumerate() {
                if kind == Kind::W8a8 {
                    add(w, &x[4 * g..][..4], |w| w as i8 as i32);
                } else {
                    let i = g / 4 * 32 + g % 4 * 4;
                    add(w, &x[i..][..4], |w| ((w << 4) as i8 >> 4) as i32);
                    add(w, &x[i + 16..][..4], |w| (w as i8 >> 4) as i32);
                }
            }
            for (r, sum) in sums.into_iter().enumerate() {
                y[r * n + s] = (sum as f32 * head(h, r)).round_ties_even().clamp(-128.0, 127.0) * head(h, 9);
            }
        }
    }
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

/// Q4_K, Q5_K and Q6_K, whose scales are small integers too, and Q2F, which has none: each 32 values'
/// sum is exact, and becomes a float against its activations' own scale.
fn by_32(kind: Kind) -> bool {
    matches!(kind, Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::Q2F)
}

/// 32 values of a kind that goes `by_32` added to `acc`: `s`, their exact sum of scale x code x activation
/// code, times `da`, d times the activations' scale; then, for the kinds with mins, less `dm`, dmin
/// times the min, times `off`, the activations' sum. Every kernel takes these two steps, 32 values
/// after 32 from 0.
#[inline(always)]
fn add_32(acc: f32, s: i32, da: f32, dm: f32, off: f32, min: bool) -> f32 {
    let acc = (s as f32).mul_add(da, acc);
    if min { (-dm).mul_add(off, acc) } else { acc }
}

/// The reference for `rows`: the same operations, a lane at a time.
#[doc(hidden)]
pub fn rows_scalar(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
    if kind.is_float() {
        return rows_float(out, a, from, w, kind);
    }
    if kind.is_whole() {
        return rows_whole(out, a, from, w, kind);
    }
    let n = from.len();
    if matches!(kind, Kind::Q2K | Kind::Q3K) {
        assert!(a.wide.len() == a.codes.len(), "Q2_K and Q3_K take the rounding by 256");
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
    if by_32(kind) {
        let mut blocks = Vec::new();
        for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(kind.row_bytes(a.cols).unwrap())) {
            unpack_row(kind, w, &mut blocks);
            for (y, r) in y.iter_mut().zip(from.clone()) {
                let mut acc = 0f32;
                for (b, (u, raw)) in blocks.iter().zip(w.chunks_exact(kind.span())).enumerate() {
                    let (d, dmin, s, m) = small_k(kind, raw);
                    let at = r * a.stride + 256 * b;
                    let x = &a.codes[at..][..256];
                    let group = |k: usize| (16 * k..16 * k + 16).map(|i| u.codes[i] as i8 as i32 * x[i] as i32).sum::<i32>();
                    for k in (0..16).step_by(2) {
                        let g = at / 16 + k;
                        let sum = s[k] * group(k) + s[k + 1] * group(k + 1);
                        acc = add_32(acc, sum, d * a.scale[g], dmin * m[k] as f32, a.offset[g] + a.offset[g + 1], kind.has_min());
                    }
                }
                *y = acc;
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
    matmul_with(y, a, w, kind, false);
}

/// `matmul` of weights that `eights` reordered.
pub fn matmul_eights(y: &mut [f32], a: &Activations, w: &[u8], kind: Kind) {
    matmul_with(y, a, w, kind, true);
}

type Rows = fn(&mut [f32], &Activations, std::ops::Range<usize>, &[u8], Kind, usize);

/// The kernels of `rows`, for whole multiples of 8 weight rows at a time.
fn rows_of(eights: bool) -> Rows {
    if eights { rows_eights } else { rows }
}

fn matmul_with(y: &mut [f32], a: &Activations, w: &[u8], kind: Kind, eights: bool) {
    let n = a.rows();
    if n == 1 {
        let rows = rows_of(eights);
        return y.par_chunks_mut(GRAIN).enumerate().for_each(|(i, y)| rows(y, a, 0..1, w, kind, i * GRAIN));
    }
    matmul_part(y.chunks_exact_mut(y.len() / n).collect(), a, 0, w, kind, eights, 0);
}

/// A part of `matmul`, or of `matmul_eights`: the weight rows from `first`, a multiple of 8, and the
/// activation rows from `from`, with a slice of `y` for the outputs of each of these.
pub(crate) fn matmul_part(y: Vec<&mut [f32]>, a: &Activations, from: usize, w: &[u8], kind: Kind, eights: bool, first: usize) {
    if y.is_empty() || y[0].is_empty() {
        return;
    }
    let rows = rows_of(eights);
    // 32 activation rows at a time stay in the first-level cache; the tiles of Q4_K, Q5_K and Q6_K, and
    // the whole numbers, take more, so that each weight block is made ready once for more of them, and
    // the tiles more weight rows, so that the activations are made ready once for more of those
    let at = if by_32(kind) || kind.is_whole() { 128 } else { 32 };
    let grain = if by_32(kind) { 2 * GRAIN } else { GRAIN };
    let (n, wr) = (y.len(), y[0].len());
    by_columns(y, wr, grain).into_par_iter().enumerate().for_each_init(Vec::new, |part, (i, mut y)| {
        let wr = y[0].len();
        part.resize(wr * at.min(n), 0.0);
        for s in (0..n).step_by(at) {
            let m = (n - s).min(at);
            let part = &mut part[..wr * m];
            rows(part, a, from + s..from + s + m, w, kind, first + i * grain);
            place(&mut y[s..s + m], part);
        }
    });
}

/// An FFN of whole numbers, `[gate, up, down]`, for the rows of `a` from `from`, as many as `y` has: gate's
/// outputs through `gelu`, times up's, and rounded as down wants them. The rows inside are the widest there
/// are, and go to codes, in `inner`, a piece at a time while it is at hand: as floats they would take
/// eight times as much, and three passes more.
pub fn gated(y: &mut [f32], a: &Activations, from: usize, [gate, up, down]: [(&[u8], Kind); 3], inner: &mut Activations) {
    /// The activation rows that go together.
    const AT: usize = 128;
    let count = |(w, kind): (&[u8], Kind), cols| w.len() / kind.row_bytes(cols).expect("rows of whole blocks");
    let (wide, d) = (count(gate, a.cols), count(down, count(gate, a.cols)));
    let (n, scale) = (y.len() / d, input_scale(down.0));
    inner.resize(n, wide, false, true);
    let codes = inner.codes.chunks_exact_mut(inner.stride).map(|codes| &mut codes[..wide]).collect();
    by_columns(codes, wide, GRAIN).into_par_iter().enumerate().for_each(|(i, mut codes)| {
        let [mut g, mut other] = [[0.0; AT * GRAIN]; 2];
        for (s, codes) in codes.chunks_mut(AT).enumerate() {
            let (m, wr, from) = (codes.len(), codes[0].len(), from + s * AT);
            let (g, other) = (&mut g[..m * wr], &mut other[..m * wr]);
            rows(g, a, from..from + m, gate.0, gate.1, i * GRAIN);
            rows(other, a, from..from + m, up.0, up.1, i * GRAIN);
            gelu_mul(g, other);
            place(&mut other.chunks_exact_mut(wr).collect::<Vec<_>>(), g);
            codes.iter_mut().zip(other.chunks_exact(wr)).for_each(|(codes, x)| fix(x, scale, codes));
        }
    });
    matmul_part(y.chunks_exact_mut(d).collect(), inner, 0, down.0, down.1, false, 0);
}

/// y[k][r] = part[r * m + k], for the m rows of y: what `rows` gives, a weight row at a time, put
/// in the rows of activations.
fn place(y: &mut [&mut [f32]], part: &[f32]) {
    let m = y.len();
    let wr = part.len() / m;
    assert!(y.iter().all(|y| y.len() == wr));
    // four by four, as vectors
    #[cfg(target_arch = "aarch64")]
    let (k4, r4) = (m / 4 * 4, wr / 4 * 4);
    #[cfg(not(target_arch = "aarch64"))]
    let (k4, r4) = (0, 0);
    #[cfg(target_arch = "aarch64")]
    neon::place4(&mut y[..k4], part, m, r4);
    for (k, y) in y.iter_mut().enumerate() {
        let from = if k < k4 { r4 } else { 0 };
        y[from..].iter_mut().zip(part.chunks_exact(m).skip(from)).for_each(|(y, p)| *y = p[k]);
    }
}

/// Rows of `wr` outputs cut in pieces of `grain` columns, gathered by column: the parts that a
/// task computing `grain` weight rows writes, one in each row.
fn by_columns<T>(y: Vec<&mut [T]>, wr: usize, grain: usize) -> Vec<Vec<&mut [T]>> {
    let mut parts: Vec<Vec<&mut [T]>> = (0..wr.div_ceil(grain)).map(|_| Vec::with_capacity(y.len())).collect();
    for row in y {
        parts.iter_mut().zip(row.chunks_mut(grain)).for_each(|(p, row)| p.push(row));
    }
    parts
}

/// The pieces of a block of Q4_K, Q5_K or Q6_K: where in the block, how many bytes, and how many
/// go together. `eights` puts each piece of eight rows' blocks together, an element of each row in
/// turn: d and dmin two bytes at a time, the scales a byte, the codes four.
const fn pieces(kind: Kind) -> &'static [(usize, usize, usize)] {
    match kind {
        Kind::Q4K => &[(0, 2, 2), (2, 2, 2), (4, 12, 1), (16, 128, 4)],
        Kind::Q5K => &[(0, 2, 2), (2, 2, 2), (4, 12, 1), (16, 32, 4), (48, 128, 4)],
        Kind::Q2F => &[(0, 4, 4), (4, 64, 4)],
        _ => &[(0, 128, 4), (128, 64, 4), (192, 16, 1), (208, 2, 2)],
    }
}

/// For each element of a block's pieces: where it is in the block, where row 0's goes among the
/// eight rows' (row r's goes r elements on), and its bytes.
fn eight_places(kind: Kind) -> Vec<(usize, usize, usize)> {
    let mut start = 0;
    let mut places = Vec::new();
    for &(at, len, el) in pieces(kind) {
        places.extend((0..len / el).map(|i| (at + i * el, start + 8 * i * el, el)));
        start += 8 * len;
    }
    places
}

/// Reorders a matrix of `rows` rows of Q4_K, Q5_K, Q6_K or Q2F in place, eight rows at a time, as
/// llama.cpp reorders its own when it loads them, where the CPU's kernels take them so: a block of
/// eight rows is then one run of memory, and four codes of each of four rows are 16 bytes together.
/// Whether it did; `matmul_eights` multiplies them then, and `eight_row` gives a row back.
pub fn eights(kind: Kind, w: &mut [u8], rows: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    if by_32(kind) && rows > 0 && rows % 8 == 0 && w.len() % rows == 0 && std::arch::is_aarch64_feature_detected!("dotprod") {
        let (rb, span, places) = (w.len() / rows, kind.block().1, eight_places(kind));
        w.par_chunks_exact_mut(8 * rb).for_each_init(
            || vec![0u8; 8 * rb],
            |plain, group| {
                plain.copy_from_slice(group);
                for (b, eight) in group.chunks_exact_mut(8 * span).enumerate() {
                    for r in 0..8 {
                        let p = &plain[r * rb + b * span..][..span];
                        for &(at, e, el) in &places {
                            eight[e + r * el..][..el].copy_from_slice(&p[at..][..el]);
                        }
                    }
                }
            },
        );
        return true;
    }
    // the other CPUs' kernels take them as they are
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (kind, w, rows);
    false
}

/// Row `r` of a matrix of `rows` rows that `eights` reordered, as it was.
pub fn eight_row(kind: Kind, w: &[u8], rows: usize, r: usize, out: &mut [u8]) {
    let (rb, span) = (w.len() / rows, kind.block().1);
    let group = &w[r / 8 * 8 * rb..][..8 * rb];
    for (eight, out) in group.chunks_exact(8 * span).zip(out.chunks_exact_mut(span)) {
        for (at, e, el) in eight_places(kind) {
            out[at..][..el].copy_from_slice(&eight[e + r % 8 * el..][..el]);
        }
    }
}

/// `rows` of weights that `eights` reordered, which it does only where the NEON kernels take them.
pub fn rows_eights(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind, first: usize) {
    let n = from.len();
    assert!(from.end <= a.rows() && n > 0 && out.len() % (8 * n) == 0 && first % 8 == 0 && by_32(kind));
    let rb = kind.row_bytes(a.cols).expect("rows of whole blocks");
    let w = &w[first * rb..][..out.len() / n * rb];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `eights` reorders weights only where the CPU has dotprod, and the slices above bound
    // every row read.
    return unsafe { neon::rows_eights(out, a, from, w, kind) };
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (out, a, from, w);
        unreachable!("weights are reordered only for the NEON kernels");
    }
}

/// y[s][r] = weight row r . x row s, on every thread, for weights of floats and rows of `cols`
/// floats as they are: no rounding to int8, and any width.
pub fn matmul_floats(y: &mut [f32], x: &[f32], cols: usize, w: &[u8], kind: Kind) {
    let n = x.len() / cols.max(1);
    let bytes = kind.row_bytes(cols).filter(|_| kind.is_float()).expect("rows of floats");
    assert!(n > 0 && x.len() == n * cols && y.len() % n == 0 && w.len() == y.len() / n * bytes);
    let wr = y.len() / n;
    if n <= FEW {
        // a few rows, as in writing: each weight row straight from its bytes
        return by_columns(y.chunks_exact_mut(wr).collect(), wr, GRAIN).into_par_iter().enumerate().for_each(|(i, mut y)| {
            let mut part = [0.0; FEW * GRAIN];
            let part = &mut part[..n * y[0].len()];
            floats_rows(part, x, cols, w, kind, i * GRAIN);
            place(&mut y, part);
        });
    }
    floats_part(y.chunks_exact_mut(wr).collect(), x, cols, w, kind);
}

/// A part of `matmul_floats`: some of the weight rows and of x's, with a slice of `y` for the outputs
/// of each of these.
pub(crate) fn floats_part(y: Vec<&mut [f32]>, x: &[f32], cols: usize, w: &[u8], kind: Kind) {
    let (wr, bytes) = (y.first().map_or(0, |y| y.len()), w.len() / y.first().map_or(1, |y| y.len().max(1)));
    if wr == 0 {
        return;
    }
    // up to GRAIN weight rows a task, made floats once for all of x's rows, and fewer where all the
    // rows are few, or some threads would have none
    let grain = (wr / 32).clamp(8, GRAIN) / 8 * 8;
    let y = by_columns(y, wr, grain);
    y.into_par_iter().zip(w.par_chunks(grain * bytes)).for_each_init(Vec::new, |rows, (mut y, w)| {
        rows.resize(w.len() / bytes * cols, 0.0);
        rows.chunks_exact_mut(cols).zip(w.chunks_exact(bytes)).for_each(|(r, w)| floats(kind, w, r));
        products(&mut y, x, rows, cols);
    });
}

/// y[s][r] = `dot` of weight row r and row s of x, to the bit.
fn products(y: &mut [&mut [f32]], x: &[f32], w: &[f32], cols: usize) {
    #[cfg(not(target_arch = "aarch64"))]
    for (s, y) in y.iter_mut().enumerate() {
        y.iter_mut().zip(w.chunks_exact(cols)).for_each(|(y, w)| *y = dot(w, &x[s * cols..][..cols]));
    }
    // a few weight rows stay in the first-level cache while x's rows go past them, two by two:
    // eight rows of 2560 floats and two of x's are 100 KB of the M1's 128
    #[cfg(target_arch = "aarch64")]
    {
        const SUB: usize = 8;
        let (n, m) = (y.len(), w.len() / cols);
        for r0 in (0..m).step_by(SUB) {
            let r1 = (r0 + SUB).min(m);
            for s in (0..n).step_by(2) {
                for r in (r0..r1).step_by(2) {
                    match ((n - s).min(2), (r1 - r).min(2)) {
                        (2, 2) => pairs::<2, 2>(y, x, w, cols, s, r),
                        (2, _) => pairs::<2, 1>(y, x, w, cols, s, r),
                        (_, 2) => pairs::<1, 2>(y, x, w, cols, s, r),
                        _ => pairs::<1, 1>(y, x, w, cols, s, r),
                    }
                }
            }
        }
    }
}

/// `products` of R rows of x from s and C weight rows from r, each row loaded once for all its
/// pairs.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn pairs<const R: usize, const C: usize>(y: &mut [&mut [f32]], x: &[f32], w: &[f32], cols: usize, s: usize, r: usize) {
    let whole = cols / 16 * 16;
    let xs: [&[f32]; R] = std::array::from_fn(|i| &x[(s + i) * cols..][..cols]);
    let ws: [&[f32]; C] = std::array::from_fn(|j| &w[(r + j) * cols..][..cols]);
    let acc = neon::sums16(xs, ws, whole);
    for i in 0..R {
        for j in 0..C {
            y[s + i][r + j] = finish(&acc[i][j], &ws[j][whole..], &xs[i][whole..]);
        }
    }
}

/// y[r * rows + s] = weight row `first + r` . x row s, for weights of floats and rows of `cols`, on
/// this thread: what `matmul_floats` gives each.
pub fn floats_rows(y: &mut [f32], x: &[f32], cols: usize, w: &[u8], kind: Kind, first: usize) {
    let (bytes, n) = (kind.row_bytes(cols).filter(|_| kind.is_float()).expect("rows of floats"), x.len() / cols);
    for (y, w) in y.chunks_exact_mut(n).zip(w[first * bytes..].chunks_exact(bytes)) {
        // four rows of x at a time, which the registers hold the sums of
        for (y, x) in y.chunks_mut(4).zip(x.chunks(4 * cols)) {
            match y.len() {
                1 => y.copy_from_slice(&dot_floats::<1>(kind, w, x)),
                2 => y.copy_from_slice(&dot_floats::<2>(kind, w, x)),
                3 => y.copy_from_slice(&dot_floats::<3>(kind, w, x)),
                _ => y.copy_from_slice(&dot_floats::<4>(kind, w, x)),
            }
        }
    }
}

/// `dot` of a weight row of floats, as its bytes, and each of the R rows of x: the same products,
/// added in the same order.
fn dot_floats<const R: usize>(kind: Kind, w: &[u8], x: &[f32]) -> [f32; R] {
    let cols = x.len() / R;
    let x: [&[f32]; R] = std::array::from_fn(|r| &x[r * cols..][..cols]);
    #[cfg(target_arch = "aarch64")]
    {
        let (whole, mut tail) = (cols / 16 * 16, [0.0; 16]);
        let tail = &mut tail[..cols - whole];
        floats(kind, &w[w.len() / cols * whole..], tail);
        let acc = neon::sums16_bytes(x, kind, w, whole);
        std::array::from_fn(|r| finish(&acc[r], tail, &x[r][whole..]))
    }
    #[cfg(not(target_arch = "aarch64"))]
    x.map(|x| match kind {
        Kind::F32 => dot_by::<4>(w, x, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        Kind::F16 => dot_by::<2>(w, x, |b| f16::from_le_bytes([b[0], b[1]]).to_f32()),
        _ => dot_by::<2>(w, x, |b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)),
    })
}

/// `dot` of a row of floats of `B` bytes, which `value` reads, and x.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn dot_by<const B: usize>(w: &[u8], x: &[f32], value: impl Fn(&[u8]) -> f32) -> f32 {
    let (cw, cx) = (w.chunks_exact(16 * B), x.chunks_exact(16));
    let tail: f32 = cw.remainder().chunks_exact(B).zip(cx.remainder()).map(|(w, x)| value(w) * x).sum();
    let mut acc = [0f32; 16];
    for (w, x) in cw.zip(cx) {
        for i in 0..16 {
            acc[i] += value(&w[B * i..B * i + B]) * x[i];
        }
    }
    acc.iter().sum::<f32>() + tail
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
    let (ta, tb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    finish(&acc, ta, tb)
}

/// What `dot` makes of its sixteen sums and the products past the last whole sixteen.
#[inline(always)]
fn finish(acc: &[f32; 16], a: &[f32], b: &[f32]) -> f32 {
    let tail: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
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

/// What a conversation keeps its keys and values in, and the steps of an attention over them: f16, or int8, in
/// `codes`.
pub trait Store: Number + Default + Send + Sync {
    /// What `sums` takes the queries in.
    type Asked: Copy + Default + Send + Sync;
    /// How many of these a key of `d` values takes. A value takes `d`.
    fn key(d: usize) -> usize;
    /// A head's `key` at a position and its `value`, in `k` and `v`.
    fn keep(key: &[f32], value: &[f32], k: &mut [Self], v: &mut [Self]);
    /// A query as it goes into the products, and what these are to be multiplied by.
    fn round(q: &mut [f32]) -> f32;
    /// Up to four queries of `d` values as `sums` takes them, in 4 * d of `asked`.
    fn turn(asked: &mut [Self::Asked], q: &[f32], d: usize);
    /// The products of every four queries of `q` with the keys, a query's after another's.
    fn sums(sums: &mut [f32], q: &[&[Self::Asked]], k: &[&[Self]], d: usize);
    /// Adds to `scales` what the keys' products are to be multiplied by too, and the values at their positions, if
    /// they are to be.
    fn scales(k: &[&[Self]], d: usize, scales: &mut Vec<[f32; 2]>);
    /// The weights of a query from its products, which are to be multiplied by `by` and `scales`; and what the sums of
    /// the values by them are to be multiplied by.
    fn weigh(w: &mut [f32], by: f32, scales: &[[f32; 2]]) -> f32;
    /// Each output, of `d` columns of the values, is their sum by its weights and what `weigh` gave.
    fn mix(out: &mut [f32], weights: &[&[f32]], by: &[f32], v: &[&[Self]], d: usize);
    /// The first ones of `x`, as many as `to` holds, as the floats that they stand for in the products.
    fn floats(x: &[Self], to: &mut [f32]);
}

impl Store for f16 {
    type Asked = f32;
    fn key(d: usize) -> usize {
        d
    }
    fn keep(key: &[f32], value: &[f32], k: &mut [f16], v: &mut [f16]) {
        k.convert_from_f32_slice(key);
        v.convert_from_f32_slice(value);
    }
    fn round(_: &mut [f32]) -> f32 {
        1.0
    }
    fn turn(asked: &mut [f32], q: &[f32], d: usize) {
        turn4(asked, q, d);
    }
    fn sums(sums: &mut [f32], q: &[&[f32]], k: &[&[f16]], d: usize) {
        score4(sums, q, k, d);
    }
    fn scales(_: &[&[f16]], _: usize, _: &mut Vec<[f32; 2]>) {}
    fn weigh(w: &mut [f32], by: f32, _: &[[f32; 2]]) -> f32 {
        w.iter_mut().for_each(|w| *w *= by);
        softmax(w);
        1.0
    }
    fn mix(out: &mut [f32], weights: &[&[f32]], _: &[f32], v: &[&[f16]], d: usize) {
        mix4(out, weights, v, d);
    }
    fn floats(x: &[f16], to: &mut [f32]) {
        x.convert_to_f32_slice(to);
    }
}

/// A layer's attention for the last `n` positions of a conversation, each over the last `window`
/// keys up to its own. `q` has a position's queries after another's, and in each those of a head of
/// keys after another's; `k` and `v` have each head's keys and values, as `attend` takes them. A
/// position gets the same bits whatever goes with it.
pub fn attention<T: Store>(q: &[f32], k: &[Vec<&[T]>], v: &[Vec<&[T]>], scale: f32, n: usize, window: usize) -> Vec<f32> {
    let (heads, len, d) = (v.len(), v[0].len(), v[0][0].len());
    let wide = q.len() / n / heads;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if n > 1 && d % accelerate::WIDTH == 0 && accelerate::serves() {
        return accelerate::attention(q, k, v, scale, n, window);
    }
    // reading a prompt, the queries that share keys go together so that each key is loaded once for
    // all of them; a token at a time, fours leave the threads more to share
    let few = if n > 1 { wide } else { 4 * d };
    let mut out = vec![0.0; q.len()];
    out.par_chunks_exact_mut(wide).zip(q.par_chunks_exact(wide)).enumerate().for_each(|(i, (out, q))| {
        let (h, see) = (i % heads, seen(len - n + i / heads + 1, window));
        let (k, v) = (&k[h][see.clone()], &v[h][see]);
        out.par_chunks_mut(few).zip(q.par_chunks(few)).for_each(|(out, q)| attend(out, q, k, v, d, scale));
    });
    out
}

/// The keys that a position sees, of the `end` up to its own: the last `window`.
fn seen(end: usize, window: usize) -> std::ops::Range<usize> {
    end.saturating_sub(window)..end
}

/// The matrix unit of Apple's processors, which only their library uses: over a long conversation, 2
/// to 5 times as fast as NEON for many positions, and half as fast for one.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod accelerate {
    use super::*;
    use std::sync::OnceLock;

    /// The library sums in order, as `super::attend` does, for keys of a multiple of `WIDTH`: of others
    /// it makes a sum apart, and adds it to the one that is begun. And in products of 25,600 terms or
    /// more, as those of so many queries by `PART` keys: zeros fill what is short of them.
    pub const WIDTH: usize = 64;
    const QUERIES: usize = 16;
    const PART: usize = 64;

    /// Keys that are floats at once, which stay in the caches.
    const KEYS: usize = 256;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        // c = a . b + beta * c with alpha 1, each with the length of its rows: `rows` by `cols`, summed
        // over `over`, and b as it is or transposed
        fn cblas_sgemm(
            order: i32,
            a_is: i32,
            b_is: i32,
            rows: i32,
            cols: i32,
            over: i32,
            alpha: f32,
            a: *const f32,
            a_row: i32,
            b: *const f32,
            b_row: i32,
            beta: f32,
            c: *mut f32,
            c_row: i32,
        );
    }
    const BY_ROWS: i32 = 101;
    const AS_IT_IS: i32 = 111;
    const TRANSPOSED: i32 = 112;

    /// Keeps in this thread the products that it asks for, as the threads share the work already;
    /// before macOS 15 the library cannot be told to.
    fn alone() -> bool {
        type Set = Option<unsafe extern "C" fn(u32) -> i32>;
        static SET: OnceLock<Set> = OnceLock::new();
        // SAFETY: `int BLASSetThreading(enum)`, where 1 is a single thread; a null is None
        let set = SET.get_or_init(|| unsafe { std::mem::transmute(libc::dlsym(libc::RTLD_DEFAULT, c"BLASSetThreading".as_ptr())) });
        set.is_some_and(|set| unsafe { set(1) } == 0)
    }

    /// Whether this Mac's library gives the bits of `super::attend`, as the M1's does: another
    /// processor or system may sum in another order. Asked once, with small attentions.
    pub fn serves() -> bool {
        static SERVES: OnceLock<bool> = OnceLock::new();
        *SERVES.get_or_init(|| {
            alone()
                && [(QUERIES, 1, WIDTH), (24, KEYS + 1, 128), (128, KEYS, 512)].into_iter().all(|(n, len, d)| {
                    let values = |n: usize| (0..n * d).map(|i| (i * 7919 % 1009) as f32 / 504.5 - 1.0);
                    let (mut q, x): (Vec<f32>, Vec<f16>) = (values(n).collect(), values(len).map(f16::from_f32).collect());
                    let x: Vec<_> = x.chunks_exact(d).collect();
                    let (mut ours, mut its) = (vec![0.0; n * d], vec![0.0; n * d]);
                    super::attend(&mut ours, &q, &x, &x, d, 0.1);
                    attend(&mut its, &mut q, &x, &x, 0.1, |_| 0..len);
                    ours == its
                })
        })
    }

    /// `super::attention`, the positions in groups so that each key is loaded once for all of one.
    pub fn attention<T: Store>(q: &[f32], k: &[Vec<&[T]>], v: &[Vec<&[T]>], scale: f32, n: usize, window: usize) -> Vec<f32> {
        let (heads, len, d) = (v.len(), v[0].len(), v[0][0].len());
        let (row, wide, share) = (q.len() / n, q.len() / n / heads, q.len() / n / heads / d);
        // of 128 queries, or less where the scores of all the threads would take more than 16 MB
        let rows = (((4 << 20) / rayon::current_num_threads() / len).min(128) / share).max(1);
        let mut out = vec![0.0; q.len()];
        out.par_chunks_mut(rows * row).zip(q.par_chunks(rows * row)).enumerate().for_each(|(g, (out, q))| {
            // the keys up to the group's first position and to its last
            let first = len - n + g * rows + 1;
            let last = first + q.len() / row - 1;
            let from = seen(first, window).start;
            let sees = |i: usize| {
                let keys = seen((first + i / share).min(last), window);
                keys.start - from..keys.end - from
            };
            let parts: Vec<_> = (0..heads)
                .into_par_iter()
                .map(|h| {
                    let mut q: Vec<f32> = q.chunks_exact(wide).skip(h).step_by(heads).flatten().copied().collect();
                    q.resize(q.len().max(QUERIES * d), 0.0);
                    let mut out = vec![0.0; q.len()];
                    attend(&mut out, &mut q, &k[h][from..last], &v[h][from..last], scale, sees);
                    out
                })
                .collect();
            for (h, part) in parts.iter().enumerate() {
                out.chunks_exact_mut(wide).skip(h).step_by(heads).zip(part.chunks_exact(wide)).for_each(|(o, p)| o.copy_from_slice(p));
            }
        });
        out
    }

    /// What `super::attend` gives, each query over the keys that `sees` says, in `out`, which is of zeros.
    fn attend<T: Store>(
        out: &mut [f32],
        q: &mut [f32],
        k: &[&[T]],
        v: &[&[T]],
        scale: f32,
        sees: impl Fn(usize) -> std::ops::Range<usize>,
    ) {
        let (len, d) = (v.len(), v[0].len());
        let (n, all) = (q.len() / d, len.next_multiple_of(PART));
        assert!(n >= QUERIES && d % WIDTH == 0 && q.len() == n * d && out.len() == n * d && k.len() == len);
        let mut by: Vec<f32> = q.chunks_exact_mut(d).map(|q| T::round(q) * scale).collect();
        let mut scales = Vec::new();
        T::scales(k, d, &mut scales);
        let mut scores = vec![0.0; n * all];
        let mut floats = vec![0.0; KEYS.min(all) * d];
        // `x` as floats, and how many rows they are with those of zeros
        let mut load = |x: &[&[T]]| {
            let rows = x.len().next_multiple_of(PART);
            x.iter().zip(floats.chunks_exact_mut(d)).for_each(|(x, f)| T::floats(x, f));
            floats[x.len() * d..rows * d].fill(0.0);
            (floats.as_ptr(), rows as i32)
        };
        alone();
        let (queries, wide, row) = (n as i32, d as i32, all as i32);
        for (i, k) in k.chunks(KEYS).enumerate() {
            let ((k, keys), to) = (load(k), scores[i * KEYS..].as_mut_ptr());
            // SAFETY: `n` rows of `d` by `keys` rows of `d`; the `keys` columns from the first of them
            // are inside the `n` rows of `all` of the scores
            unsafe { cblas_sgemm(BY_ROWS, AS_IT_IS, TRANSPOSED, queries, keys, wide, 1.0, q.as_ptr(), wide, k, wide, 0.0, to, row) };
        }
        for (i, (s, by)) in scores.chunks_exact_mut(all).zip(&mut by).enumerate() {
            let see = sees(i);
            s[..see.start].fill(0.0);
            s[see.end..].fill(0.0);
            *by = T::weigh(&mut s[see.clone()], *by, scales.get(see).unwrap_or_default());
        }
        for (i, v) in v.chunks(KEYS).enumerate() {
            let ((v, values), of) = (load(v), scores[i * KEYS..].as_ptr());
            // SAFETY: those columns of the scores by `values` rows of `d`; `out` is `n` rows of `d`
            unsafe { cblas_sgemm(BY_ROWS, AS_IT_IS, AS_IT_IS, queries, wide, values, 1.0, of, row, v, wide, 1.0, out.as_mut_ptr(), wide) };
        }
        for (out, by) in out.chunks_exact_mut(d).zip(by).filter(|(_, by)| *by != 1.0) {
            out.iter_mut().for_each(|o| *o *= by);
        }
    }
}

/// Attention of queries over the same keys: `out` = softmax(q . k * scale) . v. Queries and outputs
/// are rows of `d`, a multiple of 4; the keys and values are a row each, wherever the conversation
/// keeps them. Each key and value is loaded once for every four queries or more. Over f16, on ARM, every
/// score and output is one sum in order, with each product fused to it.
pub fn attend<T: Store>(out: &mut [f32], q: &[f32], k: &[&[T]], v: &[&[T]], d: usize, scale: f32) {
    let (len, n) = (k.len(), q.len() / d);
    assert!(d > 0 && d % 4 == 0 && q.len() % d == 0 && out.len() == q.len() && v.len() == len);
    let (mut q, fours) = (q.to_vec(), n.next_multiple_of(4));
    let mut by: Vec<f32> = q.chunks_exact_mut(d).map(|q| T::round(q) * scale).collect();
    let (mut asked, mut w, mut scales) = (vec![T::Asked::default(); fours * d], vec![0.0; fours * len], Vec::new());
    asked.chunks_exact_mut(4 * d).zip(q.chunks(4 * d)).for_each(|(t, q)| T::turn(t, q, d));
    T::sums(&mut w, &asked.chunks_exact(4 * d).collect::<Vec<_>>(), k, d);
    T::scales(k, d, &mut scales);
    w.chunks_exact_mut(len).zip(&mut by).for_each(|(w, by)| *by = T::weigh(w, *by, &scales));
    T::mix(out, &w.chunks_exact(len).take(n).collect::<Vec<_>>(), &by, v, d);
}

#[cfg(not(target_arch = "aarch64"))]
fn turn4(t: &mut [f32], q: &[f32], _: usize) {
    t[..q.len()].copy_from_slice(q);
    t[q.len()..].fill(0.0);
}

#[cfg(not(target_arch = "aarch64"))]
fn score4(scores: &mut [f32], q: &[&[f32]], k: &[&[f16]], d: usize) {
    let (len, mut key) = (k.len(), vec![0.0; d]);
    // a key converted once for all the queries
    for (t, k) in k.iter().enumerate() {
        k.convert_to_f32_slice(&mut key);
        for (h, q) in q.iter().flat_map(|q| q.chunks_exact(d)).enumerate() {
            scores[h * len + t] = dot(q, &key);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn mix4(out: &mut [f32], weights: &[&[f32]], v: &[&[f16]], d: usize) {
    let mut value = vec![0.0; d];
    out.fill(0.0);
    // each output's sum over the keys in their order, a value converted once for all of them
    for (t, v) in v.iter().enumerate() {
        v.convert_to_f32_slice(&mut value);
        for (o, w) in out.chunks_exact_mut(d).zip(weights) {
            let w = w[t];
            for (o, v) in o.iter_mut().zip(&value) {
                *o += w * v;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
use neon::{mix4, quantize, score4, turn4};

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use crate::formats::{self, EVEN, IQ3XXS, six_bits};
    use std::arch::aarch64::*;

    #[inline(always)]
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
    const IQ3: u8 = 7;
    const IQ4: u8 = 8;
    /// Unpacked, without a min and with one.
    const ANY: u8 = 0;
    const ANY_MIN: u8 = 1;

    /// 64 of the block's codes, a vector per group.
    #[inline(always)]
    unsafe fn quad<const K: u8, const Q: usize>(b: *const u8) -> [int8x16_t; 4] {
        unsafe { quad_with::<K, Q>(|at| vld1q_u8(b.add(at))) }
    }

    /// `quad` of the block whose 16 bytes from `at` `ld` reads: the same steps byte by byte, so the
    /// same codes wherever the bytes are.
    #[inline(always)]
    unsafe fn quad_with<const K: u8, const Q: usize>(ld: impl Fn(usize) -> uint8x16_t) -> [int8x16_t; 4] {
        unsafe {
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

    /// The 16 groups' scales and mins of a block of Q4_K, Q5_K or Q6_K as the integers they are,
    /// a byte each (Q6_K has no mins).
    #[inline(always)]
    unsafe fn k_bytes<const K: u8>(b: *const u8) -> (int8x16_t, int8x16_t) {
        unsafe {
            if K == Q6 {
                return (vld1q_s8(b.add(192).cast()), vdupq_n_s8(0));
            }
            let (s, m) = six_bits(std::slice::from_raw_parts(b, 16));
            // each of the eight is two groups'
            let v = |x: [u8; 8]| {
                let x = vld1_u8(x.as_ptr());
                vreinterpretq_s8_u8(vcombine_u8(vzip1_u8(x, x), vzip2_u8(x, x)))
            };
            (v(s), v(m))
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
                // shortcut: one at a time, as every vocabulary goes by eights; a kernel if some other does not
                Kind::Q2F => rows_scalar(out, a, from, w, kind),
                Kind::Iq3Xxs if from.len() == 1 => row_alone::<IQ3>(out, a, from.start, w, kind),
                Kind::Iq4Xs if from.len() == 1 => row_alone::<IQ4>(out, a, from.start, w, kind),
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
        p: int32x4_t,
        scale: float32x4_t,
        min: float32x4_t,
        (_, _, sc, off): Loaded,
    ) -> float32x4_t {
        unsafe {
            let v = vmulq_f32(vcvtq_f32_s32(p), sc);
            let acc = vfmaq_f32(acc, v, scale);
            if K == ANY { acc } else { vfmsq_f32(acc, min, off) }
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

    /// d and dmin of a block of a K kind, and Q2_K's 16 mins.
    #[inline(always)]
    unsafe fn small_rest<const K: u8>(p: *const u8) -> (f32, f32, int8x16_t) {
        unsafe {
            let f16 = |at: usize| half::f16::from_bits(u16::from_le_bytes([*p.add(at), *p.add(at + 1)])).to_f32_const();
            match K {
                Q2 => (f16(80), f16(82), vreinterpretq_s8_u8(vshrq_n_u8::<4>(vld1q_u8(p)))),
                Q3 => (f16(108), 0.0, vdupq_n_s8(0)),
                Q6 => (f16(208), 0.0, vdupq_n_s8(0)),
                _ => (f16(0), f16(2), vdupq_n_s8(0)),
            }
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

    /// Quarter Q's four groups of code x activation, Q3_K's codes less 4 and Q6_K's less 32.
    #[inline(always)]
    unsafe fn quarter<const K: u8, const Q: usize>(p: *const u8, x: *const i8, sum: int32x4_t) -> int32x4_t {
        unsafe {
            let (w, zero) = (quad::<K, Q>(p), vdupq_n_s32(0));
            let d: [int32x4_t; 4] = std::array::from_fn(|j| vdotq_s32(zero, w[j], vld1q_s8(x.add(64 * Q + 16 * j))));
            let s = vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3]));
            match K {
                Q3 => vmlsq_s32(s, sum, vdupq_n_s32(4)),
                Q6 => vmlsq_s32(s, sum, vdupq_n_s32(32)),
                _ => s,
            }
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

    /// A weight row of Q4_K, Q5_K or Q6_K against the activation row at `at`, the pair alone: the
    /// steps of `rows_scalar`.
    #[inline(always)]
    unsafe fn one_k<const K: u8>(w: *const u8, a: &Activations, at: usize, blocks: usize, kind: Kind) -> f32 {
        unsafe {
            let (bytes, mut acc) = (kind.block().1, 0f32);
            for b in 0..blocks {
                let (p, at) = (w.add(b * bytes), at + 256 * b);
                let (x, g) = (a.codes.as_ptr().add(at), at / 16);
                let sums: [int32x4_t; 4] = std::array::from_fn(|i| vld1q_s32(a.sum.as_ptr().add(g + 4 * i)));
                // the 16 groups' sums of code x activation, Q6_K's codes less 32
                let q = [
                    quarter::<K, 0>(p, x, sums[0]),
                    quarter::<K, 1>(p, x, sums[1]),
                    quarter::<K, 2>(p, x, sums[2]),
                    quarter::<K, 3>(p, x, sums[3]),
                ];
                let mut dots = [0i32; 16];
                for (i, q) in q.into_iter().enumerate() {
                    vst1q_s32(dots.as_mut_ptr().add(4 * i), q);
                }
                let (d, dmin, s, m) = small_k(kind, std::slice::from_raw_parts(p, bytes));
                for k in (0..16).step_by(2) {
                    let g = g + k;
                    let t = s[k] * dots[k] + s[k + 1] * dots[k + 1];
                    acc = add_32(acc, t, d * a.scale[g], dmin * m[k] as f32, a.offset[g] + a.offset[g + 1], K != Q6);
                }
            }
            acc
        }
    }

    /// The 16 bytes of each of four rows as i32: a vector a byte, a lane a row.
    #[inline(always)]
    unsafe fn lanes(v: [int8x16_t; 4]) -> [int32x4_t; 16] {
        unsafe {
            let mut out = [vdupq_n_s32(0); 16];
            for (i, t) in mix(v).into_iter().enumerate() {
                // each lane holds four of a row's bytes: each made an i32 in turn
                let t = vreinterpretq_s32_s8(t);
                out[4 * i] = vshrq_n_s32::<24>(vshlq_n_s32::<24>(t));
                out[4 * i + 1] = vshrq_n_s32::<24>(vshlq_n_s32::<16>(t));
                out[4 * i + 2] = vshrq_n_s32::<24>(vshlq_n_s32::<8>(t));
                out[4 * i + 3] = vshrq_n_s32::<24>(t);
            }
            out
        }
    }

    /// Quarter Q's four groups of code x activation of four weight rows, a lane a row; Q6_K's
    /// codes less 32, as 32 times the activations' sums of the block's groups, at `sums`, off them.
    #[inline(always)]
    unsafe fn quarter4<const K: u8, const Q: usize>(p: [*const u8; 4], x: *const i8, sums: *const i32) -> [int32x4_t; 4] {
        unsafe {
            let (w, zero) = (p.map(|p| quad::<K, Q>(p)), vdupq_n_s32(0));
            std::array::from_fn(|j| {
                let x = vld1q_s8(x.add(64 * Q + 16 * j));
                let d: [int32x4_t; 4] = std::array::from_fn(|r| vdotq_s32(zero, w[r][j], x));
                let d = vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3]));
                if K == Q6 { vsubq_s32(d, vdupq_n_s32(32 * *sums.add(4 * Q + j))) } else { d }
            })
        }
    }

    /// Four weight rows of Q4_K, Q5_K or Q6_K against the activation row at `at`, a lane a weight
    /// row: what `one_k` gives each, by the same steps. One activation row, as writing has.
    #[inline(always)]
    unsafe fn four_k<const K: u8>(w: [*const u8; 4], a: &Activations, at: usize, blocks: usize, bytes: usize) -> float32x4_t {
        unsafe {
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..blocks {
                let (p, at) = (w.map(|w| w.add(b * bytes)), at + 256 * b);
                let (x, g) = (a.codes.as_ptr().add(at), at / 16);
                let kb = p.map(|p| k_bytes::<K>(p));
                let (s, m) = (lanes(kb.map(|k| k.0)), lanes(kb.map(|k| k.1)));
                let rest = p.map(|p| small_rest::<K>(p));
                let d = vld1q_f32(rest.map(|r| r.0).as_ptr());
                let dmin = vld1q_f32(rest.map(|r| r.1).as_ptr());
                let sums = a.sum.as_ptr().add(g);
                let q = [
                    quarter4::<K, 0>(p, x, sums),
                    quarter4::<K, 1>(p, x, sums),
                    quarter4::<K, 2>(p, x, sums),
                    quarter4::<K, 3>(p, x, sums),
                ];
                for k in (0..16).step_by(2) {
                    let (dots, g) = (&q[k / 4], g + k);
                    let t = vmlaq_s32(vmulq_s32(dots[k % 4], s[k]), dots[k % 4 + 1], s[k + 1]);
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(t), vmulq_n_f32(d, *a.scale.get_unchecked(g)));
                    if K != Q6 {
                        let off = *a.offset.get_unchecked(g) + *a.offset.get_unchecked(g + 1);
                        acc = vfmsq_f32(acc, vmulq_f32(dmin, vcvtq_f32_s32(m[k])), vdupq_n_f32(off));
                    }
                }
            }
            acc
        }
    }

    /// A block of eight weight rows of Q4_K, Q5_K or Q6_K ready for `tile`, as llama.cpp reorders
    /// its own: for each group and each four codes of it, those of rows 0-3 and of rows 4-7 in a
    /// vector each (Q6_K's less 32); each group's scales, rows 0-3 and 4-7, a lane a row; d; and
    /// dmin times each 32 values' min.
    struct Eight {
        w: [[[int8x16_t; 2]; 4]; 16],
        s: [[int32x4_t; 2]; 16],
        d: [float32x4_t; 2],
        dm: [[float32x4_t; 2]; 8],
    }

    /// The block at `p` of each of eight weight rows.
    #[inline(always)]
    unsafe fn eight<const K: u8>(p: [*const u8; 8]) -> Eight {
        unsafe {
            let q = p.map(|p| {
                let q = [quad::<K, 0>(p), quad::<K, 1>(p), quad::<K, 2>(p), quad::<K, 3>(p)];
                if K == Q6 { q.map(|q| q.map(|v| vsubq_s8(v, vdupq_n_s8(32)))) } else { q }
            });
            let (kb, rest) = (p.map(|p| k_bytes::<K>(p)), p.map(|p| small_rest::<K>(p)));
            let (z8, zero, z) = (vdupq_n_s8(0), vdupq_n_s32(0), vdupq_n_f32(0.0));
            let mut e = Eight { w: [[[z8; 2]; 4]; 16], s: [[zero; 2]; 16], d: [z; 2], dm: [[z; 2]; 8] };
            for h in 0..2 {
                for g in 0..16 {
                    let t = mix(std::array::from_fn(|i| q[4 * h + i][g / 4][g % 4]));
                    for (k, t) in t.into_iter().enumerate() {
                        e.w[g][k][h] = t;
                    }
                }
                let (s, m) = (lanes(std::array::from_fn(|i| kb[4 * h + i].0)), lanes(std::array::from_fn(|i| kb[4 * h + i].1)));
                for (g, s) in s.into_iter().enumerate() {
                    e.s[g][h] = s;
                }
                e.d[h] = vld1q_f32(std::array::from_fn::<f32, 4, _>(|i| rest[4 * h + i].0).as_ptr());
                let dmin = vld1q_f32(std::array::from_fn::<f32, 4, _>(|i| rest[4 * h + i].1).as_ptr());
                for j in 0..8 {
                    e.dm[j][h] = vmulq_f32(dmin, vcvtq_f32_s32(m[2 * j]));
                }
            }
            e
        }
    }

    /// A tile's sums: for each of four activation rows, weight rows 0-3 and 4-7.
    type Sums = [[float32x4_t; 2]; 4];

    thread_local! {
        /// `rows_eights_k`'s sums and activation rows, kept on each thread from one call to the next
        static SCRATCH: std::cell::RefCell<(Vec<Sums>, Vec<Four>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }

    /// Four activation rows' block of codes ready for `tile`, four codes of each row in each vector
    /// as `mix` puts them; and each 32 values' scales and sums, a lane a row.
    #[derive(Clone, Copy)]
    pub struct Four {
        x: [[int8x16_t; 4]; 16],
        a: [float32x4_t; 8],
        off: [float32x4_t; 8],
    }

    /// `f` from four activation rows, block `b`.
    #[inline(always)]
    unsafe fn ready(f: &mut Four, a: &Activations, rows: [usize; 4], b: usize) {
        unsafe {
            let at = rows.map(|r| r * a.stride + 256 * b);
            for (g, x) in f.x.iter_mut().enumerate() {
                *x = mix(std::array::from_fn(|i| vld1q_s8(a.codes.as_ptr().add(at[i] + 16 * g))));
            }
            for j in 0..8 {
                let g = at.map(|at| at / 16 + 2 * j);
                f.a[j] = vld1q_f32(g.map(|g| *a.scale.get_unchecked(g)).as_ptr());
                f.off[j] = vld1q_f32(g.map(|g| *a.offset.get_unchecked(g) + *a.offset.get_unchecked(g + 1)).as_ptr());
            }
        }
    }

    /// p[r][h] += weight rows 4h..4h + 4 . activation row r, four codes each, from `w` and `x`:
    /// four codes of each row in each lane.
    #[inline(always)]
    unsafe fn dot4(p: &mut [[int32x4_t; 2]; 4], w: &[int8x16_t; 2], x: int8x16_t) {
        unsafe {
            for h in 0..2 {
                p[0][h] = vdotq_laneq_s32::<0>(p[0][h], w[h], x);
                p[1][h] = vdotq_laneq_s32::<1>(p[1][h], w[h], x);
                p[2][h] = vdotq_laneq_s32::<2>(p[2][h], w[h], x);
                p[3][h] = vdotq_laneq_s32::<3>(p[3][h], w[h], x);
            }
        }
    }

    /// Eight weight rows' block against four activation rows', added to `acc` by the steps of
    /// `one_k`: for each activation row, a vector of weight rows 0-3 and one of 4-7.
    #[inline(always)]
    unsafe fn tile<const K: u8>(acc: &mut [[float32x4_t; 2]; 4], e: &Eight, f: &Four) {
        unsafe {
            let (zero, mut v) = (vdupq_n_s32(0), *acc);
            for j in 0..8 {
                // the 32 values' exact sums; Q4_K's and Q5_K's two groups share a scale
                let mut s = [[zero; 2]; 4];
                if K == Q6 {
                    for g in [2 * j, 2 * j + 1] {
                        let mut p = [[zero; 2]; 4];
                        for k in 0..4 {
                            dot4(&mut p, &e.w[g][k], f.x[g][k]);
                        }
                        for r in 0..4 {
                            for h in 0..2 {
                                s[r][h] = vmlaq_s32(s[r][h], p[r][h], e.s[g][h]);
                            }
                        }
                    }
                } else {
                    let mut p = [[zero; 2]; 4];
                    for g in [2 * j, 2 * j + 1] {
                        for k in 0..4 {
                            dot4(&mut p, &e.w[g][k], f.x[g][k]);
                        }
                    }
                    for r in 0..4 {
                        for h in 0..2 {
                            s[r][h] = vmulq_s32(p[r][h], e.s[2 * j][h]);
                        }
                    }
                }
                for h in 0..2 {
                    let t: [float32x4_t; 4] = std::array::from_fn(|r| vcvtq_f32_s32(s[r][h]));
                    v[0][h] = vfmaq_f32(v[0][h], t[0], vmulq_laneq_f32::<0>(e.d[h], f.a[j]));
                    v[1][h] = vfmaq_f32(v[1][h], t[1], vmulq_laneq_f32::<1>(e.d[h], f.a[j]));
                    v[2][h] = vfmaq_f32(v[2][h], t[2], vmulq_laneq_f32::<2>(e.d[h], f.a[j]));
                    v[3][h] = vfmaq_f32(v[3][h], t[3], vmulq_laneq_f32::<3>(e.d[h], f.a[j]));
                    if K != Q6 {
                        v[0][h] = vfmsq_laneq_f32::<0>(v[0][h], e.dm[j][h], f.off[j]);
                        v[1][h] = vfmsq_laneq_f32::<1>(v[1][h], e.dm[j][h], f.off[j]);
                        v[2][h] = vfmsq_laneq_f32::<2>(v[2][h], e.dm[j][h], f.off[j]);
                        v[3][h] = vfmsq_laneq_f32::<3>(v[3][h], e.dm[j][h], f.off[j]);
                    }
                }
            }
            *acc = v;
        }
    }

    /// Q4_K, Q5_K and Q6_K: each 32 values' sums exact, made floats as `rows_scalar` makes them.
    /// Eight weight rows and four activation rows at a time, as llama.cpp's own kernels; four
    /// weight rows at a time for a single activation row, and the rows left over alone: the same
    /// bits.
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn rows_k<const K: u8>(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        unsafe {
            let (n, blocks, bytes) = (from.len(), a.cols / 256, kind.block().1);
            let (rb, wrs, tiles) = (blocks * bytes, out.len() / n, n / 4);
            let row = |r: usize| w.as_ptr().add(r * rb);
            let eights = if tiles > 0 { wrs / 8 } else { 0 };
            if eights > 0 {
                let (z, z8) = (vdupq_n_f32(0.0), vdupq_n_s8(0));
                let mut acc = vec![[[z; 2]; 4]; eights * tiles];
                let mut fours = vec![Four { x: [[z8; 4]; 16], a: [z; 8], off: [z; 8] }; tiles];
                for b in 0..blocks {
                    for (t, f) in fours.iter_mut().enumerate() {
                        ready(f, a, std::array::from_fn(|i| from.start + 4 * t + i), b);
                    }
                    for e in 0..eights {
                        let eight = eight::<K>(std::array::from_fn(|i| row(8 * e + i).add(b * bytes)));
                        for (t, f) in fours.iter().enumerate() {
                            tile::<K>(&mut acc[e * tiles + t], &eight, f);
                        }
                    }
                }
                for (i, acc) in acc.iter().enumerate() {
                    let (e, t) = (i / tiles, i % tiles);
                    for (r, acc) in acc.iter().enumerate() {
                        for (h, v) in acc.iter().enumerate() {
                            let mut lanes = [0f32; 4];
                            vst1q_f32(lanes.as_mut_ptr(), *v);
                            for (l, v) in lanes.into_iter().enumerate() {
                                out[(8 * e + 4 * h + l) * n + 4 * t + r] = v;
                            }
                        }
                    }
                }
            }
            // the rest: the activation rows past the tiles, and the weight rows past the eights
            for (s, r) in from.clone().enumerate() {
                let mut wr = if s < 4 * tiles { 8 * eights } else { 0 };
                while wr + 4 <= wrs {
                    let v = four_k::<K>(std::array::from_fn(|i| row(wr + i)), a, r * a.stride, blocks, bytes);
                    let mut lanes = [0f32; 4];
                    vst1q_f32(lanes.as_mut_ptr(), v);
                    for (l, v) in lanes.into_iter().enumerate() {
                        out[(wr + l) * n + s] = v;
                    }
                    wr += 4;
                }
                for wr in wr..wrs {
                    out[wr * n + s] = one_k::<K>(row(wr), a, r * a.stride, blocks, kind);
                }
            }
        }
    }

    /// Where the 16 bytes of codes at `at` of a block are when `eights` has reordered it among its
    /// eight rows: there, rows 0-3's first 4-byte pieces of them; rows 4-7's 16 bytes on, and each
    /// next piece 32 on.
    #[inline(always)]
    const fn eight_at<const K: u8>(at: usize) -> usize {
        let (piece, start) = match K {
            Q4 => (16, 128),
            Q5 if at < 48 => (16, 128),
            Q5 => (48, 384),
            _ if at < 128 => (0, 0),
            _ => (128, 1024),
        };
        start + 8 * (at - piece)
    }

    /// `quad` of a block of eight rows that `eights` reordered: for each group, the codes 4k..4k + 4
    /// of rows 4h..4h + 4, a lane a row.
    #[inline(always)]
    unsafe fn quad8<const K: u8, const Q: usize>(p: *const u8, k: usize, h: usize) -> [int8x16_t; 4] {
        unsafe { quad_with::<K, Q>(|at| vld1q_u8(p.add(eight_at::<K>(at) + 32 * k + 16 * h))) }
    }

    type Lanes = [int32x4_t; 2];

    /// The scales of a block of eight rows that `eights` reordered, a lane a row, rows 0-3 and 4-7:
    /// each group's and each 32 values' min as i32, as `six_bits` makes them, and d and dmin.
    #[inline(always)]
    unsafe fn scales8<const K: u8>(p: *const u8) -> ([Lanes; 16], [Lanes; 8], [float32x4_t; 2], [float32x4_t; 2]) {
        unsafe {
            let f16s = |at: usize| [halves(p.add(at).cast()), halves(p.add(at + 8).cast())];
            if K == Q6 {
                let s = std::array::from_fn(|g| {
                    let w = vmovl_s8(vld1_s8(p.add(1536 + 8 * g).cast()));
                    [vmovl_s16(vget_low_s16(w)), vmovl_high_s16(w)]
                });
                return (s, [[vdupq_n_s32(0); 2]; 8], f16s(1664), [vdupq_n_f32(0.0); 2]);
            }
            // two of the twelve bytes of six-bit scales and mins, of eight rows each, to a vector
            let [x0, x1, y0, y1, z0, z1]: [uint8x16_t; 6] = std::array::from_fn(|i| vld1q_u8(p.add(32 + 16 * i)));
            let (six, four, two) = (vdupq_n_u8(0x3F), vdupq_n_u8(0x0F), vdupq_n_u8(0x30));
            let high = |v| vandq_u8(vshrq_n_u8::<2>(v), two);
            let s = [vandq_u8(x0, six), vandq_u8(x1, six), vorrq_u8(vandq_u8(z0, four), high(x0)), vorrq_u8(vandq_u8(z1, four), high(x1))];
            let m =
                [vandq_u8(y0, six), vandq_u8(y1, six), vorrq_u8(vshrq_n_u8::<4>(z0), high(y0)), vorrq_u8(vshrq_n_u8::<4>(z1), high(y1))];
            // four bytes from `at` on, a lane each
            let lanes = |v: uint8x16_t, at: u32| {
                let to = [at, at + 1, at + 2, at + 3].map(|i| 0xFFFF_FF00 | i);
                vreinterpretq_s32_u8(vqtbl1q_u8(v, vreinterpretq_u8_u32(vld1q_u32(to.as_ptr()))))
            };
            let eight = |v: &[uint8x16_t; 4], j: usize| [lanes(v[j / 2], j as u32 % 2 * 8), lanes(v[j / 2], j as u32 % 2 * 8 + 4)];
            (std::array::from_fn(|g| eight(&s, g / 2)), std::array::from_fn(|j| eight(&m, j)), f16s(0), f16s(16))
        }
    }

    /// `eight` of a block of eight rows that `eights` reordered, in `e`: no reordering left to do.
    #[inline(always)]
    unsafe fn eight8<const K: u8>(e: &mut Eight, p: *const u8) {
        unsafe {
            let (s, m, d, dmin) = scales8::<K>(p);
            (e.s, e.d) = (s, d);
            for k in 0..4 {
                for h in 0..2 {
                    let q = [quad8::<K, 0>(p, k, h), quad8::<K, 1>(p, k, h), quad8::<K, 2>(p, k, h), quad8::<K, 3>(p, k, h)];
                    for (g, v) in q.into_iter().flatten().enumerate() {
                        e.w[g][k][h] = if K == Q6 { vsubq_s8(v, vdupq_n_s8(32)) } else { v };
                    }
                }
            }
            for (dm, m) in e.dm.iter_mut().zip(m) {
                *dm = [vmulq_f32(dmin[0], vcvtq_f32_s32(m[0])), vmulq_f32(dmin[1], vcvtq_f32_s32(m[1]))];
            }
        }
    }

    /// Quarter Q of a block of eight rows that `eights` reordered against the activation codes at
    /// `x`: its four groups' sums, a lane a row, rows 0-3 and 4-7; Q6_K's codes less 32, as 32
    /// times the activations' sums of the block's groups, at `sums`, off them.
    #[inline(always)]
    unsafe fn quarter8<const K: u8, const Q: usize>(p: *const u8, x: *const i8, sums: *const i32) -> [Lanes; 4] {
        unsafe {
            let xs: [int8x16_t; 4] = std::array::from_fn(|i| vld1q_s8(x.add(64 * Q + 16 * i)));
            let mut dots = [[vdupq_n_s32(0); 2]; 4];
            for h in 0..2 {
                let w = [quad8::<K, Q>(p, 0, h), quad8::<K, Q>(p, 1, h), quad8::<K, Q>(p, 2, h), quad8::<K, Q>(p, 3, h)];
                for (i, d) in dots.iter_mut().enumerate() {
                    let mut v = vdotq_laneq_s32::<0>(d[h], w[0][i], xs[i]);
                    v = vdotq_laneq_s32::<1>(v, w[1][i], xs[i]);
                    v = vdotq_laneq_s32::<2>(v, w[2][i], xs[i]);
                    v = vdotq_laneq_s32::<3>(v, w[3][i], xs[i]);
                    d[h] = if K == Q6 { vsubq_s32(v, vdupq_n_s32(32 * *sums.add(4 * Q + i))) } else { v };
                }
            }
            dots
        }
    }

    /// Eight weight rows that `eights` reordered against the activation row at `at`: what `one_k`
    /// gives each, by the same steps, a lane a row, rows 0-3 and 4-7. One activation row, as
    /// writing has: the eight rows are one run of memory, as llama.cpp's.
    #[inline(always)]
    unsafe fn eight_k<const K: u8>(w: *const u8, a: &Activations, at: usize, blocks: usize, span: usize) -> [float32x4_t; 2] {
        unsafe {
            let mut acc = [vdupq_n_f32(0.0); 2];
            for b in 0..blocks {
                let (p, at) = (w.add(b * 8 * span), at + 256 * b);
                let (x, g, sums) = (a.codes.as_ptr().add(at), at / 16, a.sum.as_ptr().add(at / 16));
                let (s, m, d, dmin) = scales8::<K>(p);
                let q = [
                    quarter8::<K, 0>(p, x, sums),
                    quarter8::<K, 1>(p, x, sums),
                    quarter8::<K, 2>(p, x, sums),
                    quarter8::<K, 3>(p, x, sums),
                ];
                for k in (0..16).step_by(2) {
                    let (dots, g) = (&q[k / 4], g + k);
                    let da = *a.scale.get_unchecked(g);
                    let off = *a.offset.get_unchecked(g) + *a.offset.get_unchecked(g + 1);
                    for h in 0..2 {
                        let t = vmlaq_s32(vmulq_s32(dots[k % 4][h], s[k][h]), dots[k % 4 + 1][h], s[k + 1][h]);
                        acc[h] = vfmaq_f32(acc[h], vcvtq_f32_s32(t), vmulq_n_f32(d[h], da));
                        if K != Q6 {
                            acc[h] = vfmsq_f32(acc[h], vmulq_f32(dmin[h], vcvtq_f32_s32(m[k / 2][h])), vdupq_n_f32(off));
                        }
                    }
                }
            }
            acc
        }
    }

    /// `Activations::few`: none if the rows are more, or one.
    pub fn set_few(a: &mut Activations) {
        let (n, blocks, mut few) = (a.rows(), a.stride / 256, std::mem::take(&mut a.few));
        if (2..=FEW).contains(&n) {
            // SAFETY: NEON is part of aarch64, and the rows and blocks are all `a`'s.
            unsafe {
                let (z, z8) = (vdupq_n_f32(0.0), vdupq_n_s8(0));
                few.resize(n.div_ceil(4) * blocks, Four { x: [[z8; 4]; 16], a: [z; 8], off: [z; 8] });
                for (i, f) in few.iter_mut().enumerate() {
                    // the last row again where there are no four: what it gives is left out
                    ready(f, a, std::array::from_fn(|r| (i / blocks * 4 + r).min(n - 1)), i % blocks);
                }
            }
        } else {
            few.clear();
        }
        a.few = few;
    }

    /// The body with each number as the constant: unrolled, whatever the compiler thinks.
    macro_rules! each {
        ($i:ident in [$($n:literal),*] $body:expr) => {
            $({
                const $i: usize = $n;
                $body
            })*
        };
    }

    /// Eight weight rows that `eights` reordered, against the R activation rows that `f` has, a block
    /// each: what `one_k` gives each, by the same steps, for weight rows 0-3 and 4-7. The eight rows are
    /// one run of memory, which goes past once and in order.
    #[inline(always)]
    unsafe fn few_k<const K: u8, const R: usize>(w: *const u8, span: usize, f: &[Four]) -> [[float32x4_t; 4]; 2] {
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); 4]; 2];
            for (b, f) in f.iter().enumerate() {
                let p = w.add(b * 8 * span);
                let x = |g: usize| f.x.as_ptr().add(g).cast::<int8x16_t>();
                let (s, m, d, dmin) = scales8::<K>(p);
                if K == Q6 {
                    for q in 0..2 {
                        for h in 0..2 {
                            let low = p.add(512 * q + 16 * h);
                            let high = p.add(1024 + 256 * q + 16 * h);
                            let dots = [dots_q6::<R>(low, high, x(8 * q)), dots_q6::<R>(low.add(128), high.add(128), x(8 * q + 1))];
                            each!(J in [0, 1, 2, 3] {
                                let g = 8 * q + 2 * J;
                                each!(L in [0, 1, 2, 3] if L < R {
                                    let t = vmlaq_s32(vmulq_s32(dots[0][J][L], s[g][h]), dots[1][J][L], s[g + 1][h]);
                                    let d = vmulq_laneq_f32::<{ L as i32 }>(d[h], f.a[g / 2]);
                                    // the weights were four times theirs
                                    acc[h][L] = vfmaq_f32(acc[h][L], vcvtq_n_f32_s32::<2>(t), d);
                                });
                            });
                        }
                    }
                } else {
                    for q in 0..4 {
                        let dots = dots_q4::<R>(p.add(128 + 256 * q), x(4 * q));
                        each!(J in [0, 1] {
                            let g = 2 * q + J;
                            each!(H in [0, 1] {
                                let less = vmulq_f32(vnegq_f32(dmin[H]), vcvtq_f32_s32(m[g][H]));
                                each!(L in [0, 1, 2, 3] if L < R {
                                    let t = vmulq_s32(dots[2 * J + H][L], s[2 * g][H]);
                                    let d = vmulq_laneq_f32::<{ L as i32 }>(d[H], f.a[g]);
                                    acc[H][L] = vfmaq_f32(acc[H][L], vcvtq_f32_s32(t), d);
                                    acc[H][L] = vfmaq_laneq_f32::<{ L as i32 }>(acc[H][L], less, f.off[g]);
                                });
                            });
                        });
                    }
                }
            }
            acc
        }
    }

    /// `s` += the four bytes of `w` in each lane . lane `q` of `x`. Written out for the same reason as
    /// `sums16`.
    macro_rules! sdot_lane {
        ($s:expr, $w:expr, $x:expr, $q:literal) => {
            std::arch::asm!(
                concat!("sdot {s:v}.4s, {w:v}.16b, {x:v}.4b[", $q, "]"),
                s = inout(vreg) $s, w = in(vreg) $w, x = in(vreg) $x,
                options(pure, nomem, nostack, preserves_flags)
            )
        };
    }

    /// Eight weight rows of whole numbers, as `eight_whole` has them after their head, against N
    /// activation rows, `stride` apart: the exact sums of rows 0-3 and of 4-7 for each. G vectors take
    /// turns to hold them, as an `sdot` cannot wait for the one before it. The sums of W4a8, `FOUR`, are 16
    /// times as large: so are its numbers in the high half of a byte.
    #[inline(always)]
    unsafe fn whole<const FOUR: bool, const N: usize, const G: usize>(
        w: *const u8,
        x: *const i8,
        stride: usize,
        cols: usize,
    ) -> [[int32x4_t; 2]; N] {
        unsafe {
            let (zero, high) = (vdupq_n_s32(0), vdupq_n_s8(-16));
            let (mut sums, each) = ([[[zero; 2]; N]; G], if FOUR { 32 } else { 16 });
            for b in 0..cols / each {
                let a: [int8x16_t; N] = std::array::from_fn(|n| vld1q_s8(x.add(n * stride + each * b)));
                let c: [int8x16_t; N] = std::array::from_fn(|n| if FOUR { vld1q_s8(x.add(n * stride + each * b + 16)) } else { a[n] });
                macro_rules! quarter {
                    ($q:literal) => {
                        for h in 0..2 {
                            let v = vld1q_s8(w.add(128 * b + 32 * $q + 16 * h).cast());
                            let (lo, hi) = if FOUR { (vshlq_n_s8::<4>(v), vandq_s8(v, high)) } else { (v, v) };
                            for n in 0..N {
                                sdot_lane!(sums[$q % G][n][h], lo, a[n], $q);
                                if FOUR {
                                    sdot_lane!(sums[$q % G][n][h], hi, c[n], $q);
                                }
                            }
                        }
                    };
                }
                quarter!(0);
                quarter!(1);
                quarter!(2);
                quarter!(3);
            }
            std::array::from_fn(|n| {
                std::array::from_fn(|h| {
                    let sum = sums.iter().fold(zero, |sum, s| vaddq_s32(sum, s[n][h]));
                    if FOUR { vshrq_n_s32::<4>(sum) } else { sum }
                })
            })
        }
    }

    /// The outputs of eight weight rows, whose head `w` starts with, from their `sums` for some activation
    /// rows, a row of `y` each, `n` apart.
    #[inline(always)]
    unsafe fn outputs(y: &mut [f32], n: usize, w: &[u8], sums: &[[int32x4_t; 2]]) {
        assert!(w.len() >= HEAD);
        unsafe {
            let scale = vdupq_n_f32(head(w, 9));
            for h in 0..2 {
                let m = vld1q_f32(w.as_ptr().add(16 * h).cast());
                for (s, sums) in sums.iter().enumerate() {
                    let v = vrndnq_f32(vmulq_f32(vcvtq_f32_s32(sums[h]), m));
                    let v = vmulq_f32(vminq_f32(vmaxq_f32(v, vdupq_n_f32(-128.0)), vdupq_n_f32(127.0)), scale);
                    let mut four = [0.0; 4];
                    vst1q_f32(four.as_mut_ptr(), v);
                    four.iter().enumerate().for_each(|(r, v)| y[(4 * h + r) * n + s] = *v);
                }
            }
        }
    }

    /// The reference's steps for eight weight rows and up to four activation rows at a time. Three take
    /// little more than two or one: the weights, that come from memory, go past once for all of them.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn rows_whole(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        unsafe {
            match kind {
                Kind::W4a8 if from.len() >= UNPACKED => rows_unpacked(out, a, from, w),
                Kind::W4a8 => rows_whole_of::<true>(out, a, from, w, kind),
                _ => rows_whole_of::<false>(out, a, from, w, kind),
            }
        }
    }

    /// The activation rows from which on `rows_unpacked` is the faster one: 1 to 7 % with these, 16 to 19 %
    /// with 128, on an M1.
    const UNPACKED: usize = 24;

    /// `rows_whole` of W4a8 for many activation rows. Its codes are made those of W8a8 once for all of them, and
    /// not for every four: 2560 columns of eight rows at a time, that stay in the first-level cache.
    #[inline(always)]
    unsafe fn rows_unpacked(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8]) {
        const COLS: usize = 2560;
        let (n, bytes) = (from.len(), 8 * Kind::W4a8.row_bytes(a.cols).expect("rows of whole blocks"));
        unsafe {
            let zero = [vdupq_n_s32(0); 2];
            let (mut codes, mut sums) = ([0i8; 8 * COLS], vec![zero; n]);
            for (y, w) in out.chunks_exact_mut(8 * n).zip(w.chunks_exact(bytes)) {
                sums.fill(zero);
                for (c, w) in w[HEAD..].chunks(4 * COLS).enumerate() {
                    for (w, codes) in w.chunks_exact(128).zip(codes.chunks_exact_mut(256)) {
                        for i in 0..8 {
                            let v = vld1q_s8(w.as_ptr().add(16 * i).cast());
                            vst1q_s8(codes.as_mut_ptr().add(16 * i), vshrq_n_s8::<4>(vshlq_n_s8::<4>(v)));
                            vst1q_s8(codes.as_mut_ptr().add(128 + 16 * i), vshrq_n_s8::<4>(v));
                        }
                    }
                    let cols = w.len() / 4;
                    for (s, some) in up_to_four(n) {
                        let x = &a.codes[(from.start + s) * a.stride + c * COLS..];
                        each!(N in [2, 3, 4] if N == some {
                            assert!(x.len() >= (N - 1) * a.stride + cols);
                            let more = whole::<false, N, 2>(codes.as_ptr().cast(), x.as_ptr(), a.stride, cols);
                            for (sums, more) in sums[s..].iter_mut().zip(more) {
                                *sums = [0, 1].map(|h| vaddq_s32(sums[h], more[h]));
                            }
                        });
                    }
                }
                outputs(y, n, w, &sums);
            }
        }
    }

    #[inline(always)]
    unsafe fn rows_whole_of<const FOUR: bool>(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        let (n, bytes) = (from.len(), 8 * kind.row_bytes(a.cols).expect("rows of whole blocks"));
        for (y, w) in out.chunks_exact_mut(8 * n).zip(w.chunks_exact(bytes)) {
            for (s, some) in up_to_four(n) {
                let x = &a.codes[(from.start + s) * a.stride..];
                each!(N in [1, 2, 3, 4] if N == some {
                    assert!(x.len() >= (N - 1) * a.stride + a.cols);
                    let codes = w[HEAD..].as_ptr();
                    let sums = unsafe { whole::<FOUR, N, { if N == 1 { 4 } else { 2 } }>(codes, x.as_ptr(), a.stride, a.cols) };
                    unsafe { outputs(&mut y[s..], n, w, &sums) }
                });
            }
        }
    }

    /// `n` rows in parts of up to four, and none of one if there are more: where each starts, and its rows.
    fn up_to_four(n: usize) -> impl Iterator<Item = (usize, usize)> {
        let some = |left: usize| if matches!(left, 5 | 6 | 9) { 3 } else { left.min(4) };
        std::iter::successors(Some((0, some(n))), move |&(s, m)| (s + m < n).then(|| (s + m, some(n - s - m))))
    }

    /// Eight weight rows of Q2F that `eights` reordered, against the N activation rows from `r`: what
    /// `add_32` gives each, for weight rows 0-3 and 4-7. The sums are of 64 times the codes, as those are at
    /// the top of a byte.
    #[inline(always)]
    unsafe fn eight_two<const N: usize>(w: *const u8, a: &Activations, r: usize, blocks: usize) -> [[float32x4_t; 2]; N] {
        unsafe {
            let (mut acc, top) = ([[vdupq_n_f32(0.0); 2]; N], vdupq_n_s8(-64));
            for b in 0..blocks {
                let p = w.add(b * 8 * 68);
                let d = [vld1q_f32(p.cast()), vld1q_f32(p.add(16).cast())];
                for q in 0..4 {
                    // 16 bytes of a row are 64 values, the first 32 of them in the low half of each byte
                    macro_rules! half {
                        ($at:literal, $first:expr, $second:expr) => {
                            let at: [usize; N] = std::array::from_fn(|n| (r + n) * a.stride + 256 * b + 64 * q + $at);
                            let x = at.map(|at| [0, 16].map(|i| vld1q_s8(a.codes.as_ptr().add(at + i))));
                            let mut sums = [[vdupq_n_s32(0); 2]; N];
                            macro_rules! quarter {
                                ($k:literal) => {
                                    for h in 0..2 {
                                        let v = vld1q_s8(p.add(32 + 128 * q + 32 * $k + 16 * h).cast());
                                        let (first, second) = ($first(v), $second(v));
                                        for n in 0..N {
                                            sdot_lane!(sums[n][h], first, x[n][0], $k);
                                            sdot_lane!(sums[n][h], second, x[n][1], $k);
                                        }
                                    }
                                };
                            }
                            quarter!(0);
                            quarter!(1);
                            quarter!(2);
                            quarter!(3);
                            for n in 0..N {
                                let scale = *a.scale.as_ptr().add(at[n] / 16);
                                for h in 0..2 {
                                    let sum = vcvtq_n_f32_s32::<6>(sums[n][h]);
                                    acc[n][h] = vfmaq_f32(acc[n][h], sum, vmulq_n_f32(d[h], scale));
                                }
                            }
                        };
                    }
                    half!(0, |v| vshlq_n_s8::<6>(v), |v| vandq_s8(vshlq_n_s8::<4>(v), top));
                    half!(32, |v| vandq_s8(vshlq_n_s8::<2>(v), top), |v| vandq_s8(v, top));
                }
            }
            acc
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn rows_eights_two(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8]) {
        let (n, blocks) = (from.len(), a.stride / 256);
        for (y, w) in out.chunks_exact_mut(8 * n).zip(w.chunks_exact(8 * 68 * blocks)) {
            for (s, some) in up_to_four(n) {
                each!(N in [1, 2, 3, 4] if N == some {
                    // SAFETY: eight weight rows of `blocks` blocks, and activation rows up to `from`'s end, of
                    // so many blocks each; and two vectors of four are eight.
                    let made = unsafe {
                        let v = eight_two::<N>(w.as_ptr(), a, from.start + s, blocks);
                        std::mem::transmute::<[[float32x4_t; 2]; N], [[f32; 8]; N]>(v)
                    };
                    for (s, made) in (s..).zip(made) {
                        made.into_iter().enumerate().for_each(|(e, v)| y[e * n + s] = v);
                    }
                });
            }
        }
    }

    /// The `sdot`s of a vector of weights with a lane of `x` each, onto the sums `to`0, `to`1... of as
    /// many activation rows.
    macro_rules! sdots {
        (1, $to:literal, $w:literal, $x:literal) => {
            concat!("sdot {", $to, "0:v}.4s, {", $w, ":v}.16b, {", $x, ":v}.4b[0]\n")
        };
        (2, $to:literal, $w:literal, $x:literal) => {
            concat!(sdots!(1, $to, $w, $x), "sdot {", $to, "1:v}.4s, {", $w, ":v}.16b, {", $x, ":v}.4b[1]\n")
        };
        (3, $to:literal, $w:literal, $x:literal) => {
            concat!(sdots!(2, $to, $w, $x), "sdot {", $to, "2:v}.4s, {", $w, ":v}.16b, {", $x, ":v}.4b[2]\n")
        };
        (4, $to:literal, $w:literal, $x:literal) => {
            concat!(sdots!(3, $to, $w, $x), "sdot {", $to, "3:v}.4s, {", $w, ":v}.16b, {", $x, ":v}.4b[3]\n")
        };
    }

    /// Sixteen sums from zero, a0-a3, b0-b3, c0-c3 and d0-d3, by four times the instructions given: all
    /// in registers, and enough of them for four `sdot`s a cycle. Written out, as the compiler makes a
    /// vector of each lane first otherwise, and runs out of registers.
    macro_rules! sums16 {
        ([$($step:expr),* $(,)?], $($operands:tt)*) => {{
            let mut s = [[vdupq_n_s32(0); 4]; 4];
            std::arch::asm!(
                "movi {a0:v}.2d, #0", "movi {a1:v}.2d, #0", "movi {a2:v}.2d, #0", "movi {a3:v}.2d, #0",
                "movi {b0:v}.2d, #0", "movi {b1:v}.2d, #0", "movi {b2:v}.2d, #0", "movi {b3:v}.2d, #0",
                "movi {c0:v}.2d, #0", "movi {c1:v}.2d, #0", "movi {c2:v}.2d, #0", "movi {c3:v}.2d, #0",
                "movi {d0:v}.2d, #0", "movi {d1:v}.2d, #0", "movi {d2:v}.2d, #0", "movi {d3:v}.2d, #0",
                concat!($($step, "\n",)* $($step, "\n",)* $($step, "\n",)* $($step, "\n",)*),
                a0 = out(vreg) s[0][0], a1 = out(vreg) s[0][1], a2 = out(vreg) s[0][2], a3 = out(vreg) s[0][3],
                b0 = out(vreg) s[1][0], b1 = out(vreg) s[1][1], b2 = out(vreg) s[1][2], b3 = out(vreg) s[1][3],
                c0 = out(vreg) s[2][0], c1 = out(vreg) s[2][1], c2 = out(vreg) s[2][2], c3 = out(vreg) s[2][3],
                d0 = out(vreg) s[3][0], d1 = out(vreg) s[3][1], d2 = out(vreg) s[3][2], d3 = out(vreg) s[3][3],
                $($operands)*
                options(pure, readonly, nostack, preserves_flags)
            );
            s
        }};
    }

    /// The exact sums of 32 values each, codes x activations, of eight Q4_K rows that `eights`
    /// reordered: those of rows 0-3 and of 4-7 for the 32 values at `x`, and for the 32 after them, with
    /// each of R activation rows.
    #[inline(always)]
    unsafe fn dots_q4<const R: usize>(w: *const u8, x: *const int8x16_t) -> [[int32x4_t; 4]; 4] {
        macro_rules! step {
            ($r:tt) => {
                concat!(
                    "ldp {w0:q}, {w1:q}, [{w}], #32\n",
                    "ldr {x1:q}, [{x}, #128]\n",
                    "ldr {x0:q}, [{x}], #16\n",
                    "and {l0:v}.16b, {w0:v}.16b, {low:v}.16b\n",
                    "and {l1:v}.16b, {w1:v}.16b, {low:v}.16b\n",
                    "ushr {w0:v}.16b, {w0:v}.16b, #4\n",
                    "ushr {w1:v}.16b, {w1:v}.16b, #4\n",
                    sdots!($r, "a", "l0", "x0"),
                    sdots!($r, "b", "l1", "x0"),
                    sdots!($r, "c", "w0", "x1"),
                    sdots!($r, "d", "w1", "x1")
                )
            };
        }
        macro_rules! go {
            ($r:tt) => {
                sums16!(
                    [step!($r), step!($r)],
                    w = inout(reg) w => _, x = inout(reg) x => _, low = in(vreg) vdupq_n_u8(15),
                    w0 = out(vreg) _, w1 = out(vreg) _, l0 = out(vreg) _, l1 = out(vreg) _,
                    x0 = out(vreg) _, x1 = out(vreg) _,
                )
            };
        }
        unsafe {
            match R {
                1 => go!(1),
                2 => go!(2),
                3 => go!(3),
                _ => go!(4),
            }
        }
    }

    /// The exact sums of 16 values each, weights x activations, of four Q6_K rows that `eights`
    /// reordered, whose codes' low bits are at `w` and high bits at `hi`: for the 16 values at `x` and
    /// for those 32, 64 and 96 after them, with each of R activation rows. The weights are four times
    /// theirs: a code of six bits at the top of its byte and its first bit turned, which takes the 32
    /// off. With them nothing is left to take off the sums, and those of 32 values, times their scales,
    /// still fit in an i32 and lose nothing as a float.
    #[inline(always)]
    unsafe fn dots_q6<const R: usize>(w: *const u8, hi: *const u8, x: *const int8x16_t) -> [[int32x4_t; 4]; 4] {
        macro_rules! go {
            ($r:tt) => {
                sums16!(
                    [
                        "ldr {l1:q}, [{w}, #256]",
                        "ldr {l0:q}, [{w}], #32",
                        "ldr {w3:q}, [{hi}], #32",
                        "ldr {x1:q}, [{x}, #128]",
                        "ldr {x2:q}, [{x}, #256]",
                        "ldr {x3:q}, [{x}, #384]",
                        "ldr {x0:q}, [{x}], #16",
                        "eor {w3:v}.16b, {w3:v}.16b, {sign:v}.16b",
                        "shl {w0:v}.16b, {l0:v}.16b, #2",
                        "shl {w1:v}.16b, {l1:v}.16b, #2",
                        "ushr {h1:v}.16b, {w3:v}.16b, #2",
                        "shl {w2:v}.16b, {w3:v}.16b, #2",
                        "sli {w0:v}.16b, {w3:v}.16b, #6",
                        "sli {w1:v}.16b, {h1:v}.16b, #6",
                        "and {l0:v}.16b, {l0:v}.16b, {high:v}.16b",
                        "and {l1:v}.16b, {l1:v}.16b, {high:v}.16b",
                        "sri {w2:v}.16b, {l0:v}.16b, #2",
                        "sri {w3:v}.16b, {l1:v}.16b, #2",
                        sdots!($r, "a", "w0", "x0"),
                        sdots!($r, "b", "w1", "x1"),
                        sdots!($r, "c", "w2", "x2"),
                        sdots!($r, "d", "w3", "x3"),
                    ],
                    w = inout(reg) w => _, hi = inout(reg) hi => _, x = inout(reg) x => _,
                    sign = in(vreg) vdupq_n_u8(0xAA), high = in(vreg) vdupq_n_u8(0xF0),
                    l0 = out(vreg) _, l1 = out(vreg) _, h1 = out(vreg) _,
                    w0 = out(vreg) _, w1 = out(vreg) _, w2 = out(vreg) _, w3 = out(vreg) _,
                    x0 = out(vreg) _, x1 = out(vreg) _, x2 = out(vreg) _, x3 = out(vreg) _,
                )
            };
        }
        unsafe {
            match R {
                1 => go!(1),
                2 => go!(2),
                3 => go!(3),
                _ => go!(4),
            }
        }
    }

    /// `rows_k` of weights that `eights` reordered, all of them in eights.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn rows_eights(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        unsafe {
            match kind {
                Kind::Q4K => rows_eights_k::<Q4>(out, a, from, w, kind),
                Kind::Q5K => rows_eights_k::<Q5>(out, a, from, w, kind),
                Kind::Q2F => rows_eights_two(out, a, from, w),
                _ => rows_eights_k::<Q6>(out, a, from, w, kind),
            }
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    unsafe fn rows_eights_k<const K: u8>(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        unsafe {
            let (n, blocks, span) = (from.len(), a.cols / 256, kind.block().1);
            let (bytes, groups, tiles) = (8 * blocks * span, out.len() / n / 8, n / 4);
            let group = |e: usize| w.as_ptr().add(e * bytes);
            let put = |out: &mut [f32], e: usize, s: usize, v: [float32x4_t; 2]| {
                let mut lanes = [0f32; 8];
                vst1q_f32(lanes.as_mut_ptr(), v[0]);
                vst1q_f32(lanes.as_mut_ptr().add(4), v[1]);
                for (l, v) in lanes.into_iter().enumerate() {
                    out[(8 * e + l) * n + s] = v;
                }
            };
            // Q5_K's are not worth a kernel: the models that write with a few rows have none
            if K != Q5 && !a.few.is_empty() && from == (0..a.rows()) {
                for e in 0..groups {
                    for (t, f) in a.few.chunks_exact(blocks).enumerate() {
                        let (r, w) = (4 * t, group(e));
                        let v = match n - r {
                            1 => few_k::<K, 1>(w, span, f),
                            2 => few_k::<K, 2>(w, span, f),
                            3 => few_k::<K, 3>(w, span, f),
                            _ => few_k::<K, 4>(w, span, f),
                        };
                        (r..n.min(r + 4)).for_each(|s| put(out, e, s, [v[0][s - r], v[1][s - r]]));
                    }
                }
                return;
            }
            if tiles > 0 {
                SCRATCH.with_borrow_mut(|(acc, fours)| {
                    let (z, z8) = (vdupq_n_f32(0.0), vdupq_n_s8(0));
                    acc.clear();
                    acc.resize(groups * tiles, [[z; 2]; 4]);
                    // `ready` fills each before it is read
                    fours.resize(tiles, Four { x: [[z8; 4]; 16], a: [z; 8], off: [z; 8] });
                    // made over for each block, in place
                    let zero = vdupq_n_s32(0);
                    let mut eight = Eight { w: [[[z8; 2]; 4]; 16], s: [[zero; 2]; 16], d: [z; 2], dm: [[z; 2]; 8] };
                    for b in 0..blocks {
                        for (t, f) in fours.iter_mut().enumerate() {
                            ready(f, a, std::array::from_fn(|i| from.start + 4 * t + i), b);
                        }
                        for e in 0..groups {
                            eight8::<K>(&mut eight, group(e).add(b * 8 * span));
                            for (t, f) in fours.iter().enumerate() {
                                tile::<K>(&mut acc[e * tiles + t], &eight, f);
                            }
                        }
                    }
                    for (i, acc) in acc.iter().enumerate() {
                        for (r, v) in acc.iter().enumerate() {
                            put(out, i / tiles, 4 * (i % tiles) + r, *v);
                        }
                    }
                });
            }
            // the activation rows past the tiles, eight weight rows at a time
            for (s, r) in from.clone().enumerate().skip(4 * tiles) {
                for e in 0..groups {
                    put(out, e, s, eight_k::<K>(group(e), a, r * a.stride, blocks, span));
                }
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

    /// The scales of a block of IQ3_XXS or IQ4_XS, one for every two groups, by the steps of `unpack`.
    #[inline(always)]
    unsafe fn iq_scales<const K: u8>(b: *const u8) -> [float32x4_t; 4] {
        unsafe {
            let short = |at: usize| u16::from_le_bytes(*b.add(at).cast());
            let d = vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(short(0))));
            let s = if K == IQ3 {
                let levels = [vld1q_u32(b.add(66).cast()), vld1q_u32(b.add(82).cast())].map(|v| vcvtq_f32_u32(vshrq_n_u32::<28>(v)));
                levels.map(|l| vmulq_n_f32(vmulq_f32(d, vaddq_f32(vdupq_n_f32(0.5), l)), 0.5))
            } else {
                // four bits of each, and the other two of them all together
                const SHIFT: [i16; 8] = [0, -2, -4, -6, -8, -10, -12, -14];
                let low = vreinterpret_u8_u32(vdup_n_u32(u32::from_le_bytes(*b.add(4).cast())));
                let low = vmovl_u8(vzip1_u8(vand_u8(low, vdup_n_u8(15)), vshr_n_u8::<4>(low)));
                let high = vandq_u16(vshlq_u16(vdupq_n_u16(short(2)), vld1q_s16(SHIFT.as_ptr())), vdupq_n_u16(3));
                let levels = vsubq_s16(vreinterpretq_s16_u16(vsliq_n_u16::<4>(low, high)), vdupq_n_s16(32));
                [vmovl_s16(vget_low_s16(levels)), vmovl_high_s16(levels)].map(|l| vmulq_f32(d, vcvtq_f32_s32(l)))
            };
            [vzip1q_f32(s[0], s[0]), vzip2q_f32(s[0], s[0]), vzip1q_f32(s[1], s[1]), vzip2q_f32(s[1], s[1])]
        }
    }

    /// `quad` of a block of IQ3_XXS or IQ4_XS.
    #[inline(always)]
    unsafe fn iq_quad<const K: u8, const Q: usize>(b: *const u8) -> [int8x16_t; 4] {
        unsafe {
            if K == IQ4 {
                let (values, v) = (vld1q_s8(formats::IQ4.as_ptr()), [vld1q_u8(b.add(8 + 32 * Q)), vld1q_u8(b.add(24 + 32 * Q))]);
                let halves = |v| [vandq_u8(v, vdupq_n_u8(15)), vshrq_n_u8::<4>(v)];
                let ([a, b], [c, d]) = (halves(v[0]), halves(v[1]));
                return [a, b, c, d].map(|i| vqtbl1q_s8(values, i));
            }
            let index = [2, 10].map(|at| u64::from_le_bytes(*b.add(at + 16 * Q).cast()));
            let signs = u64::from_le_bytes(*b.add(66 + 8 * Q).cast());
            std::array::from_fn(|j| {
                let (four, two) = (index[j / 2] >> (32 * (j % 2)), signs >> (32 * (j / 2) + 14 * (j % 2)));
                let values = |i: usize| {
                    let v: uint32x4_t;
                    // the compiler would load into a lane of the one before, which takes a step more and waits for it
                    std::arch::asm!(
                        "ldr {v:s}, [{t}, {i}, lsl #2]",
                        v = out(vreg) v, t = in(reg) &IQ3XXS, i = in(reg) four >> (8 * i) & 255,
                        options(pure, readonly, nostack, preserves_flags)
                    );
                    v
                };
                let (a, b) = (vzip1q_u32(values(0), values(1)), vzip1q_u32(values(2), values(3)));
                let sign = |i: usize| vcreate_s8(EVEN[(two >> (7 * i) & 127) as usize]);
                vmulq_s8(
                    vreinterpretq_s8_u64(vzip1q_u64(vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b))),
                    vcombine_s8(sign(0), sign(1)),
                )
            })
        }
    }

    /// `rows_any` for a single row of activations and weights of IQ3_XXS or IQ4_XS, whose codes go from the block
    /// to the product in registers: putting them all in memory first takes longer than the products of one row.
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn row_alone<const K: u8>(out: &mut [f32], a: &Activations, row: usize, w: &[u8], kind: Kind) {
        let (bytes, none) = (kind.block().1, vdupq_n_f32(0.0));
        for (y, w) in out.iter_mut().zip(w.chunks_exact(a.cols / 256 * bytes)) {
            let mut acc = [none; 4];
            for (i, b) in w.chunks_exact(bytes).enumerate() {
                let (b, at) = (b.as_ptr(), row * a.stride + 256 * i);
                // SAFETY: the block holds the bytes that its kind takes, and the row 256 activations from `at`,
                // with a number for every 16.
                unsafe {
                    let s = iq_scales::<K>(b);
                    acc = [
                        add_quad::<ANY>(acc[0], iq_quad::<K, 0>(b), s[0], none, a, at),
                        add_quad::<ANY>(acc[1], iq_quad::<K, 1>(b), s[1], none, a, at + 64),
                        add_quad::<ANY>(acc[2], iq_quad::<K, 2>(b), s[2], none, a, at + 128),
                        add_quad::<ANY>(acc[3], iq_quad::<K, 3>(b), s[3], none, a, at + 192),
                    ];
                }
            }
            // SAFETY: only arithmetic.
            *y = unsafe { total(&acc) };
        }
    }

    /// `place` of the first `r4` outputs of each of y's rows, four rows and four outputs at a time:
    /// y[k][r] = part[r * m + k].
    pub fn place4(y: &mut [&mut [f32]], part: &[f32], m: usize, r4: usize) {
        assert!(y.len() % 4 == 0 && r4 % 4 == 0 && y.len() <= m && r4 * m <= part.len() && y.iter().all(|y| y.len() >= r4));
        // SAFETY: NEON is part of aarch64; the loads are of part[(r + i) * m + k..][..4] with
        // r + i < r4 and k + 4 <= y.len() <= m, and the stores of y[k + j][r..r + 4] with r + 4 <= r4,
        // all inside the slices (checked above).
        unsafe {
            let f = vreinterpretq_f64_f32;
            for k in (0..y.len()).step_by(4) {
                for r in (0..r4).step_by(4) {
                    let a: [float32x4_t; 4] = std::array::from_fn(|i| vld1q_f32(part.as_ptr().add((r + i) * m + k)));
                    let (t0, t1) = (vtrn1q_f32(a[0], a[1]), vtrn2q_f32(a[0], a[1]));
                    let (t2, t3) = (vtrn1q_f32(a[2], a[3]), vtrn2q_f32(a[2], a[3]));
                    let c = [vtrn1q_f64(f(t0), f(t2)), vtrn1q_f64(f(t1), f(t3)), vtrn2q_f64(f(t0), f(t2)), vtrn2q_f64(f(t1), f(t3))];
                    for (j, c) in c.into_iter().enumerate() {
                        vst1q_f32(y[k + j].as_mut_ptr().add(r), vreinterpretq_f32_f64(c));
                    }
                }
            }
        }
    }

    /// `dot`'s sixteen sums of the first `whole` floats of R rows of x by C weight rows, as `dot`
    /// makes them: a product, then a sum, the same lane by lane.
    #[inline(always)]
    pub fn sums16<const R: usize, const C: usize>(xs: [&[f32]; R], ws: [&[f32]; C], whole: usize) -> [[[f32; 16]; C]; R] {
        assert!(ws.iter().all(|row| row.len() >= whole));
        // SAFETY: `sums` asks for the four floats from `at`, which end at `whole` at most.
        unsafe { sums(xs, |j, at| vld1q_f32(ws[j].as_ptr().add(at)), whole) }
    }

    /// The same of one weight row of floats of `kind`, as its bytes: each made a float once for all of
    /// x's rows.
    #[inline(always)]
    pub fn sums16_bytes<const R: usize>(xs: [&[f32]; R], kind: Kind, w: &[u8], whole: usize) -> [[f32; 16]; R] {
        assert!(kind.is_float() && kind.row_bytes(whole).is_some_and(|bytes| w.len() >= bytes));
        let w = w.as_ptr();
        // SAFETY: as in `sums16`, and `w` holds `whole` floats.
        let sums = unsafe {
            match kind {
                Kind::F32 => sums(xs, |_, at| vld1q_f32(w.add(4 * at).cast()), whole),
                Kind::F16 => sums(xs, |_, at| halves(w.add(2 * at).cast()), whole),
                _ => sums(xs, |_, at| vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vld1_u16(w.add(2 * at).cast())))), whole),
            }
        };
        sums.map(|[s]| s)
    }

    /// `sums16`, with `w(j, at)` the four floats from `at` of weight row j.
    ///
    /// # Safety
    /// `w` may read the floats up to `whole` of the C weight rows.
    #[inline(always)]
    unsafe fn sums<const R: usize, const C: usize>(
        xs: [&[f32]; R],
        w: impl Fn(usize, usize) -> float32x4_t,
        whole: usize,
    ) -> [[[f32; 16]; C]; R] {
        assert!(whole % 16 == 0 && xs.iter().all(|row| row.len() >= whole));
        // SAFETY: NEON is part of aarch64; every load is of 4 floats that end at `whole` at most,
        // inside every row (checked above), and an array of 4 vectors is one of 16 floats.
        unsafe {
            let mut acc = [[[vdupq_n_f32(0.0); 4]; C]; R];
            for c in (0..whole).step_by(16) {
                for v in 0..4 {
                    let x: [float32x4_t; R] = std::array::from_fn(|i| vld1q_f32(xs[i].as_ptr().add(c + 4 * v)));
                    let w: [float32x4_t; C] = std::array::from_fn(|j| w(j, c + 4 * v));
                    for i in 0..R {
                        for j in 0..C {
                            acc[i][j][v] = vaddq_f32(acc[i][j][v], vmulq_f32(w[j], x[i]));
                        }
                    }
                }
            }
            acc.map(|acc| acc.map(|acc| std::mem::transmute::<[float32x4_t; 4], [f32; 16]>(acc)))
        }
    }

    /// Up to four queries of `d` values as `score4` takes them: a value of each after another, and zeros for
    /// those that are missing.
    pub fn turn4(t: &mut [f32], q: &[f32], d: usize) {
        assert!(t.len() == 4 * d && q.len() <= 4 * d);
        t.fill(0.0);
        for (h, q) in q.chunks_exact(d).enumerate() {
            t[h..].iter_mut().step_by(4).zip(q).for_each(|(t, q)| *t = *q);
        }
    }

    /// The scores of every four queries of `q` over the keys, a query's after another's.
    pub fn score4(scores: &mut [f32], q: &[&[f32]], k: &[&[f16]], d: usize) {
        let len = k.len();
        assert!(scores.len() == 4 * q.len() * len && q.iter().all(|q| q.len() == 4 * d) && d % 4 == 0 && k.iter().all(|k| k.len() == d));
        // past the last key, itself again: its sums there are left out
        let sixteen = |t: usize| -> [*const f16; 16] { std::array::from_fn(|i| k[(t + i).min(len - 1)].as_ptr()) };
        for t in (0..len).step_by(16) {
            let (some, next) = (sixteen(t), sixteen(t + 16));
            // the keys stay in the first-level cache for every four queries, and the first ask for the next ones
            for (g, q) in q.iter().enumerate() {
                // SAFETY: every key is of `d` halves and `q` of 4 * d floats, checked above
                let sums = unsafe { if g == 0 { keys::<true>(q, &some, &next, d) } else { keys::<false>(q, &some, &next, d) } };
                for (i, sums) in sums.iter().enumerate().take(len - t) {
                    for (h, sum) in sums.iter().enumerate() {
                        scores[(4 * g + h) * len + t + i] = *sum;
                    }
                }
            }
        }
    }

    /// Four halves from `p` as floats, which they are exactly.
    #[inline(always)]
    unsafe fn halves(p: *const f16) -> float32x4_t {
        unsafe { vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p.cast()))) }
    }

    /// The products of 16 keys with four queries, whose values go together. Each is one sum in the
    /// values' order, with every product fused to it.
    #[inline(always)]
    unsafe fn keys<const ASK: bool>(q: &[f32], k: &[*const f16; 16], next: &[*const f16; 16], d: usize) -> [[f32; 4]; 16] {
        unsafe {
            let mut acc = [vdupq_n_f32(0.0); 16];
            for j in (0..d).step_by(4) {
                let q: [float32x4_t; 4] = std::array::from_fn(|i| vld1q_f32(q.as_ptr().add(4 * (j + i))));
                for (acc, k) in acc.iter_mut().zip(k) {
                    let k = halves(k.add(j));
                    let a = vfmaq_laneq_f32::<0>(*acc, q[0], k);
                    let a = vfmaq_laneq_f32::<1>(a, q[1], k);
                    let a = vfmaq_laneq_f32::<2>(a, q[2], k);
                    *acc = vfmaq_laneq_f32::<3>(a, q[3], k);
                }
                // the next keys are elsewhere, and the processor does not guess where
                if ASK && j % 64 == 0 {
                    for next in next {
                        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) next.add(j), options(nostack, preserves_flags, readonly));
                    }
                }
            }
            std::mem::transmute(acc)
        }
    }

    /// Each output is the sum of the values by its weights.
    pub fn mix4(out: &mut [f32], weights: &[&[f32]], v: &[&[f16]], d: usize) {
        let (len, fours) = (v.len(), weights.len() / 4);
        assert!(out.len() == weights.len() * d && weights.iter().all(|w| w.len() == len) && d % 4 == 0 && v.iter().all(|v| v.len() == d));
        if len == 0 {
            return out.fill(0.0);
        }
        // the weights of 32 keys, those of every output together: where they are, 16 of them could be so far
        // apart that each would put another's out of the first-level cache
        let mut near = vec![[0.0; 32]; weights.len()];
        // 32 keys at a time, whose values the first-level cache holds until all are done: 16 values of
        // every output after another, which stay in registers over those keys
        for t in (0..len).step_by(32) {
            let keys = t..(t + 32).min(len);
            near.iter_mut().zip(weights).for_each(|(n, w)| n[..keys.len()].copy_from_slice(&w[keys.clone()]));
            for j in (0..d).step_by(16) {
                let (four, one) = out.split_at_mut(4 * fours * d);
                let (w4, w1) = near.as_chunks::<4>();
                // SAFETY: every value is of `d` halves and each output of `d` floats, checked above, and `some`
                // takes no more of them than there are from `j`; there are no more than 32 keys
                unsafe {
                    four.chunks_exact_mut(4 * d).zip(w4).for_each(|(o, w)| some(o, w, &v[keys.clone()], d, j, t == 0));
                    one.chunks_exact_mut(d).zip(w1).for_each(|(o, w)| some(o, std::array::from_ref(w), &v[keys.clone()], d, j, t == 0));
                }
            }
        }
    }

    /// Up to 16 values of `N` outputs from `j` on.
    #[inline(always)]
    unsafe fn some<const N: usize>(out: &mut [f32], weights: &[[f32; 32]; N], v: &[&[f16]], d: usize, j: usize, first: bool) {
        unsafe {
            match (d - j) / 4 {
                1 => values::<N, 1>(out, weights, v, d, j, first),
                2 => values::<N, 2>(out, weights, v, d, j, first),
                3 => values::<N, 3>(out, weights, v, d, j, first),
                _ => values::<N, 4>(out, weights, v, d, j, first),
            }
        }
    }

    /// Values `j..j + 4 * W` of `N` outputs, summed over the keys, after what the ones before gave unless they are
    /// the first.
    #[inline(always)]
    unsafe fn values<const N: usize, const W: usize>(
        out: &mut [f32],
        weights: &[[f32; 32]; N],
        v: &[&[f16]],
        d: usize,
        j: usize,
        first: bool,
    ) {
        unsafe {
            let at = |h: usize, c: usize| h * d + j + 4 * c;
            let mut acc: [[float32x4_t; W]; N] = std::array::from_fn(|h| {
                std::array::from_fn(|c| if first { vdupq_n_f32(0.0) } else { vld1q_f32(out.as_ptr().add(at(h, c))) })
            });
            for (t, v) in v.iter().enumerate() {
                let vv: [float32x4_t; W] = std::array::from_fn(|c| halves(v.as_ptr().add(j + 4 * c)));
                for (acc, w) in acc.iter_mut().zip(weights) {
                    let w = *w.get_unchecked(t);
                    for c in 0..W {
                        acc[c] = vfmaq_n_f32(acc[c], vv[c], w);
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
        if by_32(kind) {
            return k32(out, a, from, w, kind);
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

    /// Q4_K, Q5_K and Q6_K: each 32 values' sums exact, made floats as `rows_scalar` makes them.
    fn k32(out: &mut [f32], a: &Activations, from: std::ops::Range<usize>, w: &[u8], kind: Kind) {
        let n = from.len();
        let (mut acc, mut blocks) = (vec![0f32; n], Vec::new());
        for (y, w) in out.chunks_exact_mut(n).zip(w.chunks_exact(kind.row_bytes(a.cols).expect("whole blocks"))) {
            acc.fill(0.0);
            unpack_row(kind, w, &mut blocks);
            for (b, (u, raw)) in blocks.iter().zip(w.chunks_exact(kind.span())).enumerate() {
                let (d, dmin, s, m) = small_k(kind, raw);
                for (acc, r) in acc.iter_mut().zip(from.clone()) {
                    let at = r * a.stride + 256 * b;
                    let x = a.codes[at..][..256].try_into().expect("256 of them");
                    // SAFETY: built for AVX2; `group_sums` reads inside the block and the 256 codes,
                    // and two vectors of eight i32 are sixteen.
                    let dots = unsafe { std::mem::transmute::<[__m256i; 2], [i32; 16]>([group_sums(u, x, 0), group_sums(u, x, 1)]) };
                    for k in (0..16).step_by(2) {
                        let g = at / 16 + k;
                        let sum = s[k] * dots[k] + s[k + 1] * dots[k + 1];
                        *acc = add_32(*acc, sum, d * a.scale[g], dmin * m[k] as f32, a.offset[g] + a.offset[g + 1], kind.has_min());
                    }
                }
            }
            y.copy_from_slice(&acc);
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
