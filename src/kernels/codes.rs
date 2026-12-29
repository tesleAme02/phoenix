//! A conversation's keys and values in int8, in half the room of f16, and the attention over them. Queries, keys
//! and values are whole numbers of a scale each, and so are a query's weights, by the scales of the values: every
//! sum of their products is one that a float holds exactly, and its order does not matter. Apple's matrix unit,
//! NEON and plain code give the same bits.

use super::*;

/// What follows a key's codes: its scale and that of the value at its position, two floats. The values are in memory
/// apart from the keys, and their scales are wanted before them.
const SCALES: usize = 8;
/// The most that a weight is: two parts of 7 bits, for products of bytes.
const MOST: f32 = 16383.0;
/// The most that a query's weights add up to: by values of up to 127, 2^24, up to where floats have every whole
/// number; and a little less, as they are added up as floats.
const ALL: f32 = 132_000.0;

/// The largest of `x` over 127.
fn scale(x: &[f32]) -> f32 {
    let (most, rest) = x.as_chunks::<16>();
    let most = most.iter().fold([0f32; 16], |m, x| std::array::from_fn(|i| m[i].max(x[i].abs())));
    rest.iter().map(|x| x.abs()).chain(most).fold(0.0, f32::max) / 127.0
}

/// `x` over its `scale`, as the nearest whole number.
fn code(x: f32, scale: f32) -> f32 {
    if scale > 0.0 { (x / scale).round_ties_even().clamp(-127.0, 127.0) } else { 0.0 }
}

impl Store for i8 {
    type Asked = i8;

    fn key(d: usize) -> usize {
        d + SCALES
    }

    fn keep(key: &[f32], value: &[f32], k: &mut [i8], v: &mut [i8]) {
        let (codes, scales) = k.split_at_mut(key.len());
        for ((x, codes), to) in [(key, codes), (value, v)].into_iter().zip(scales.as_chunks_mut::<4>().0) {
            let scale = scale(x);
            codes.iter_mut().zip(x).for_each(|(c, x)| *c = code(*x, scale) as i8);
            *to = scale.to_le_bytes().map(|b| b as i8);
        }
    }

    fn round(q: &mut [f32]) -> f32 {
        let scale = scale(q);
        q.iter_mut().for_each(|q| *q = code(*q, scale));
        scale
    }

    fn turn(asked: &mut [i8], q: &[f32], _: usize) {
        let (some, none) = asked.split_at_mut(q.len());
        some.iter_mut().zip(q).for_each(|(a, q)| *a = *q as i8);
        none.fill(0);
    }

    fn sums(sums: &mut [f32], q: &[&[i8]], k: &[&[i8]], d: usize) {
        let len = k.len();
        assert!(sums.len() == 4 * q.len() * len && q.iter().all(|q| q.len() == 4 * d) && k.iter().all(|k| k.len() == d + SCALES));
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the processor has dotprod, and the lengths are checked above
            return unsafe { neon::sums(sums, q, k, d) };
        }
        for (t, k) in k.iter().enumerate() {
            for (h, q) in q.iter().flat_map(|q| q.chunks_exact(d)).enumerate() {
                sums[h * len + t] = dot(q, &k[..d]) as f32;
            }
        }
    }

    fn scales(k: &[&[i8]], d: usize, scales: &mut Vec<[f32; 2]>) {
        let float = |b: [i8; 4]| f32::from_le_bytes(b.map(|b| b as u8));
        scales.extend(k.iter().map(|k| [float(k[d..].as_chunks().0[0]), float(k[d..].as_chunks().0[1])]));
    }

    fn weigh(w: &mut [f32], by: f32, scales: &[[f32; 2]]) -> f32 {
        w.iter_mut().zip(scales).for_each(|(w, [key, _])| *w *= by * key);
        softmax(w);
        w.iter_mut().zip(scales).for_each(|(w, [_, value])| *w *= value);
        // what they add up to, and the most: 16 at a time, the same wherever it runs
        let (mut sums, mut most) = ([0f32; 16], [0f32; 16]);
        for w in w.chunks(16) {
            sums.iter_mut().zip(&mut most).zip(w).for_each(|((s, m), w)| (*s, *m) = (*s + w, m.max(*w)));
        }
        let (sum, most) = (sums.iter().sum::<f32>(), most.into_iter().fold(0.0, f32::max));
        if most == 0.0 {
            // values that are all 0
            return 1.0;
        }
        // each may be a half more as a whole number; but no more than twice as much, as one under a half is 0
        let by = (MOST / most).min((ALL - w.len() as f32 / 2.0).max(ALL / 2.0) / sum);
        w.iter_mut().for_each(|w| *w = (*w * by).round_ties_even());
        1.0 / by
    }

    fn mix(out: &mut [f32], weights: &[&[f32]], by: &[f32], v: &[&[i8]], d: usize) {
        assert!(out.len() == weights.len() * d && by.len() == weights.len());
        assert!(weights.iter().all(|w| w.len() == v.len()) && v.iter().all(|v| v.len() == d));
        let mut sums = vec![0i32; out.len()];
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
        let mut from = 0;
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: the processor has dotprod, and the lengths are checked above
            from = unsafe { neon::mix(&mut sums, weights, v, d) };
        }
        if from < d {
            for (t, v) in v.iter().enumerate() {
                // most of a long conversation gives a query nothing
                for (sums, w) in sums.chunks_exact_mut(d).zip(weights).filter(|(_, w)| w[t] != 0.0) {
                    let w = w[t] as i32;
                    sums[from..].iter_mut().zip(&v[from..]).for_each(|(s, v)| *s += w * i32::from(*v));
                }
            }
        }
        for ((out, sums), by) in out.chunks_exact_mut(d).zip(sums.chunks_exact(d)).zip(by) {
            out.iter_mut().zip(sums).for_each(|(o, s)| *o = *s as f32 * by);
        }
    }

    fn floats(x: &[i8], to: &mut [f32]) {
        to.iter_mut().zip(x).for_each(|(f, c)| *f = f32::from(*c));
    }
}

fn dot(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(a, b)| i32::from(*a) * i32::from(*b)).sum()
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    /// The positions whose values go together: the first-level cache holds them until every output has its sums.
    const TOGETHER: usize = 64;

    /// `Store::sums`: the keys by fours with the queries by fours, and 16 keys stay in the first-level cache for all
    /// the queries.
    ///
    /// # Safety
    /// The processor has dotprod, and the lengths are those that `Store::sums` checks.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn sums(sums: &mut [f32], q: &[&[i8]], k: &[&[i8]], d: usize) {
        let (len, whole) = (k.len(), d / 16 * 16);
        for t in (0..len).step_by(16) {
            for (g, q) in q.iter().enumerate() {
                for t in (t..len.min(t + 16)).step_by(4) {
                    // past the last key, itself again: its sums there are left out
                    let at = |i: usize| k[(t + i).min(len - 1)];
                    let four: [&[i8]; 4] = std::array::from_fn(at);
                    // the next keys are elsewhere, and the processor does not guess where
                    let next: Option<[&[i8]; 4]> = (g == 0).then(|| std::array::from_fn(|i| at(16 + i)));
                    // SAFETY: every key has d codes, and each of the four queries as many
                    let mut four_sums = unsafe { products(q, &four, next.as_ref(), d, whole) };
                    if whole < d {
                        for (h, sums) in four_sums.iter_mut().enumerate() {
                            sums.iter_mut().zip(four).for_each(|(s, k)| *s += dot(&q[h * d + whole..][..d - whole], &k[whole..d]));
                        }
                    }
                    for (h, four_sums) in four_sums.iter().enumerate() {
                        let to = &mut sums[(4 * g + h) * len + t..(4 * g + h + 1) * len];
                        to.iter_mut().zip(four_sums).for_each(|(to, s)| *to = *s as f32);
                    }
                }
            }
        }
    }

    /// The products of four queries, a row each, with four keys, over the first `whole` codes.
    #[inline(always)]
    unsafe fn products(q: &[i8], k: &[&[i8]; 4], next: Option<&[&[i8]; 4]>, d: usize, whole: usize) -> [[i32; 4]; 4] {
        unsafe {
            let mut acc = [[vdupq_n_s32(0); 4]; 4];
            for j in (0..whole).step_by(16) {
                let k: [int8x16_t; 4] = std::array::from_fn(|i| vld1q_s8(k[i].as_ptr().add(j)));
                for (h, acc) in acc.iter_mut().enumerate() {
                    let q = vld1q_s8(q.as_ptr().add(h * d + j));
                    acc.iter_mut().zip(k).for_each(|(acc, k)| *acc = vdotq_s32(*acc, q, k));
                }
                if let Some(next) = next.filter(|_| j % 64 == 0) {
                    for next in next {
                        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) next.as_ptr().add(j), options(nostack, preserves_flags, readonly));
                    }
                }
            }
            std::mem::transmute(acc.map(|a| vpaddq_s32(vpaddq_s32(a[0], a[1]), vpaddq_s32(a[2], a[3]))))
        }
    }

    /// Some positions' weights of an output, or the higher 7 bits of them: which output, how far up they go, and four
    /// in each lane.
    struct Part {
        out: usize,
        shift: i32,
        weights: [i8; TOGETHER],
    }

    /// Adds to `sums` those of `Store::mix`, over the whole 32s of columns: how many these are.
    ///
    /// # Safety
    /// The processor has dotprod, and the lengths are those that `Store::mix` checks.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn mix(sums: &mut [i32], weights: &[&[f32]], v: &[&[i8]], d: usize) -> usize {
        let columns = d / 32 * 32;
        let mut parts = Vec::with_capacity(2 * weights.len());
        for (t, v) in v.chunks(TOGETHER).enumerate() {
            parts.clear();
            for (out, w) in weights.iter().enumerate() {
                let mut both = [(0, [0; TOGETHER]), (7, [0; TOGETHER])];
                for (i, w) in w[t * TOGETHER..].iter().take(v.len()).enumerate() {
                    both[0].1[i] = (*w as i32 & 127) as i8;
                    both[1].1[i] = (*w as i32 >> 7) as i8;
                }
                // most of a long conversation gives a query nothing, or little
                let some = both.into_iter().filter(|(_, weights)| weights.iter().any(|&w| w != 0));
                parts.extend(some.map(|(shift, weights)| Part { out, shift, weights }));
            }
            if parts.is_empty() {
                continue;
            }
            for j in (0..columns).step_by(32) {
                // SAFETY: every value has d codes and each output d sums, and j + 32 is no more than d
                unsafe {
                    let mut turned = [[vdupq_n_s8(0); 8]; TOGETHER / 4];
                    for (turned, i) in turned.iter_mut().zip((0..v.len()).step_by(4)) {
                        // past the last position, itself again: the weights there are 0
                        *turned = turn(std::array::from_fn(|n| v[(i + n).min(v.len() - 1)].as_ptr().add(j)));
                    }
                    let (turned, pairs) = (&turned[..v.len().div_ceil(4)], parts.as_chunks::<2>());
                    pairs.0.iter().for_each(|parts| add(sums, parts, turned, d, j));
                    pairs.1.iter().for_each(|part| add(sums, std::array::from_ref(part), turned, d, j));
                }
            }
        }
        columns
    }

    /// 32 columns of four positions, the four values of a column together.
    #[inline(always)]
    unsafe fn turn(v: [*const i8; 4]) -> [int8x16_t; 8] {
        unsafe {
            let half = |j: usize| {
                let v: [int8x16_t; 4] = std::array::from_fn(|i| vld1q_s8(v[i].add(j)));
                let pairs = [vzip1q_s8(v[0], v[1]), vzip1q_s8(v[2], v[3]), vzip2q_s8(v[0], v[1]), vzip2q_s8(v[2], v[3])];
                let p = pairs.map(|p| vreinterpretq_s16_s8(p));
                [vzip1q_s16(p[0], p[1]), vzip2q_s16(p[0], p[1]), vzip1q_s16(p[2], p[3]), vzip2q_s16(p[2], p[3])]
                    .map(|p| vreinterpretq_s8_s16(p))
            };
            let ([a, b, c, d], [e, f, g, h]) = (half(0), half(16));
            [a, b, c, d, e, f, g, h]
        }
    }

    /// Adds the 32 columns from `j` on, by `N` parts of weights.
    #[inline(always)]
    unsafe fn add<const N: usize>(sums: &mut [i32], parts: &[Part; N], turned: &[[int8x16_t; 8]], d: usize, j: usize) {
        unsafe {
            let mut acc = [[vdupq_n_s32(0); 8]; N];
            for (t, v) in turned.iter().enumerate() {
                for (acc, part) in acc.iter_mut().zip(parts) {
                    let w = vreinterpretq_s8_s32(vdupq_n_s32(part.weights.as_ptr().add(4 * t).cast::<i32>().read_unaligned()));
                    acc.iter_mut().zip(v).for_each(|(acc, v)| *acc = vdotq_s32(*acc, *v, w));
                }
            }
            for (acc, part) in acc.iter().zip(parts) {
                let to = sums.as_mut_ptr().add(part.out * d + j);
                for (c, acc) in acc.iter().enumerate() {
                    let to = to.add(4 * c);
                    vst1q_s32(to, vaddq_s32(vld1q_s32(to), vshlq_s32(*acc, vdupq_n_s32(part.shift))));
                }
            }
        }
    }
}
