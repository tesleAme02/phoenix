use half::f16;
use phoenix::gguf::Kind;
use phoenix::kernels::*;

/// 4096 values of each of ggml's kinds, and colibri's floats for them; and as many of phoenix's own kind
/// of 2 bits.
fn golden() -> Vec<(Kind, Vec<u8>, Vec<f32>)> {
    let codes: Vec<i8> = noise(4096, 77).iter().map(|v| (v * 4.0).floor().clamp(-2.0, 1.0) as i8).collect();
    let scales: Vec<f32> = noise(16, 78).iter().map(|v| v.abs() + 1e-3).collect();
    let mut own = vec![0; 4096 / 256 * 68];
    own.chunks_exact_mut(68).zip(codes.chunks_exact(256)).zip(&scales).for_each(|((b, codes), &s)| two_bits(codes, s, b));
    let floats = codes.iter().enumerate().map(|(i, &c)| c as f32 * scales[i / 256]).collect();

    let mut b = &include_bytes!("golden/blocks.bin")[..];
    let mut take = |n| {
        let (a, r) = b.split_at(n);
        b = r;
        a.to_vec()
    };
    let ggml = Kind::ALL.iter().filter(|(id, _)| *id < 1000).map(|&(id, k)| {
        assert_eq!(take(4), id.to_le_bytes());
        let w = take(k.row_bytes(4096).unwrap());
        (k, w, take(4 * 4096).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    });
    ggml.chain([(Kind::Q2F, own, floats)]).collect()
}

fn noise(n: usize, mut x: u32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32 - 0.5) * if x % 50 == 0 { 20.0 } else { 1.0 }
        })
        .collect()
}

fn activations(x: &[f32], cols: usize) -> Activations {
    let mut a = Activations::default();
    a.set(x, cols);
    a
}

#[test]
fn dequantize_is_bit_exact() {
    for (kind, w, want) in golden() {
        let mut got = vec![0.0; want.len()];
        dequantize(kind, &w, &mut got).unwrap();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "{kind:?} value {i}: {g} and {w}");
        }
        assert!(dequantize(kind, &w[1..], &mut got).is_err());
    }
}

#[test]
fn values_in_six_bits() {
    let back = |x: &[f32]| {
        let (mut six, mut y) = (vec![1; x.len() / 256 * 210], vec![1.0; x.len()]);
        q6k(x, &mut six);
        dequantize(Kind::Q6K, &six, &mut y).unwrap();
        (six, y)
    };
    // what they can hold comes back as it was: 16 values with a code of -32, and among the 16 scales one of -128
    let scale = |i: usize| [-128.0, 127.0, 3.0, 0.0, -50.0][i / 16 % 16 % 5] / 8.0;
    let held: Vec<f32> = (0..1024).map(|i| scale(i) * if i % 16 == 3 { -32.0 } else { (i * 7919 % 64) as f32 - 32.0 }).collect();
    assert_eq!(back(&held).1, held);
    assert_eq!(back(&[0.0; 256]).1, [0.0; 256]);
    // of any others, the bytes that the exam was taken with, on every machine
    let sum = back(&noise(64 * 256, 5)).0.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    assert_eq!(sum, 0xcaaa9d04364c2382);
}

#[test]
fn simd_equals_scalar() {
    // 4 weight rows
    for (kind, w, _) in golden() {
        for s in [1, 2, 7, 32] {
            let a = activations(&noise(s * 1024, 7), 1024);
            let (mut x, mut y) = (vec![0.0; 4 * s], vec![1.0; 4 * s]);
            rows(&mut x, &a, 0..s, &w, kind, 0);
            rows_scalar(&mut y, &a, 0..s, &w, kind);
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&x), bits(&y), "{kind:?} with {s} rows");
            // an odd number of weight rows
            let mut odd = vec![0.0; 3 * s];
            rows(&mut odd, &a, 0..s, &w, kind, 0);
            assert_eq!(bits(&odd), bits(&x[..3 * s]), "{kind:?}, three weight rows");
            // and a row alone gives what it gives among others
            let mut one = vec![0.0; 4];
            rows(&mut one, &a, s - 1..s, &w, kind, 0);
            assert!((0..4).all(|r| one[r].to_bits() == x[r * s + s - 1].to_bits()));
            // as do rows that start past the first
            if s > 1 {
                let mut late = vec![0.0; 4 * (s - 1)];
                rows(&mut late, &a, 1..s, &w, kind, 0);
                assert!(
                    (0..4).all(|r| bits(&late[r * (s - 1)..][..s - 1]) == bits(&x[r * s + 1..][..s - 1])),
                    "{kind:?} from row 1 of {s}"
                );
            }
        }
        // rows that end in the middle of 256 values
        let cols = 256 + kind.block().0.max(32) % 256;
        let (n, w) = (4096 / cols, &w[..4096 / cols * kind.row_bytes(cols).unwrap()]);
        let a = activations(&noise(3 * cols, 8), cols);
        let (mut x, mut y) = (vec![0.0; 3 * n], vec![0.0; 3 * n]);
        rows(&mut x, &a, 0..3, w, kind, 0);
        rows_scalar(&mut y, &a, 0..3, w, kind);
        assert!(x == y, "{kind:?} with rows of {cols}");
    }
}

#[test]
fn simd_equals_scalar_in_tiles() {
    // 16 weight rows of 256 and 13: whole tiles of rows and what is left over; activation rows
    // that fill fours or not, from the first or past it
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let a = activations(&noise(32 * 256, 5), 256);
    for (kind, w, _) in golden() {
        for wr in [16, 13] {
            let w = &w[..wr * kind.row_bytes(256).unwrap()];
            for s in [1, 2, 3, 4, 5, 7, 8, 9, 31, 32] {
                for start in (0..4).filter(|&f| f < s) {
                    let n = s - start;
                    let (mut x, mut y) = (vec![0.0; wr * n], vec![1.0; wr * n]);
                    rows(&mut x, &a, start..s, w, kind, 0);
                    rows_scalar(&mut y, &a, start..s, w, kind);
                    assert_eq!(bits(&x), bits(&y), "{kind:?}, {wr} weight rows, activation rows {start}..{s}");
                }
            }
        }
    }
}

#[test]
fn matmul_close_to_float() {
    for (kind, w, f) in golden() {
        // 100 weight rows: more than a thread's share, and not a multiple of it
        let (w, f) = (w.repeat(7), f.repeat(7));
        let near = if kind.is_float() { 1e-4 } else { 1e-5 };
        let rb = kind.row_bytes(256).unwrap();
        for s in [1, 5, 70] {
            let x = noise(s * 256, 99);
            // the activations as the kernel rounds them, for Q2_K and Q3_K in blocks of 256: only
            // the kernel is measured
            let rounded: Vec<f64> = x
                .chunks(if matches!(kind, Kind::Q2K | Kind::Q3K) { 256 } else { 32 })
                .flat_map(|b| {
                    let max = b.iter().fold(0f32, |m, x| m.max(x.abs()));
                    b.iter().map(move |x| (x * (127.0 / max)).round_ties_even() as f64 * (max / 127.0) as f64)
                })
                .collect();
            let mut y = vec![0.0; s * 100];
            matmul(&mut y, &activations(&x, 256), &w[..100 * rb], kind);
            for (i, y) in y.iter().enumerate() {
                let (x, f) = (&rounded[i / 100 * 256..][..256], &f[i % 100 * 256..][..256]);
                let products = x.iter().zip(f).map(|(x, &f)| x * f as f64);
                let (want, size) = products.fold((0.0, 0.0), |(a, b), p| (a + p, b + p.abs()));
                assert!((*y as f64 - want).abs() < near * size, "{kind:?} {s} rows, output {i}");
            }
        }
    }
}

/// Random rows of whole numbers, with one of the least there is, and each row's scale; and the same as `kind` has
/// them.
fn whole_numbers(kind: Kind, wr: usize, cols: usize, input: f32, output: f32) -> (Vec<i8>, Vec<f32>, Vec<u8>) {
    let most = if kind == Kind::W4a8 { 7 } else { 127 };
    let mut codes: Vec<i8> =
        noise(wr * cols, 3).iter().map(|v| (v * 2.4 * most as f32).round().clamp(-1.0 - most as f32, most as f32) as i8).collect();
    // the largest sums that there may be
    codes[cols..2 * cols].fill(-1 - most as i8);
    let scales: Vec<f32> = noise(wr, 9).iter().map(|v| (v.abs() + 1.0) * 60.0 / most as f32).collect();
    let rb = kind.row_bytes(cols).unwrap();
    let mut w = vec![0; wr * rb];
    for ((w, codes), scales) in w.chunks_exact_mut(8 * rb).zip(codes.chunks_exact(8 * cols)).zip(scales.chunks_exact(8)) {
        eight_whole(kind, codes, scales.try_into().unwrap(), input, output, w);
    }
    (codes, scales, w)
}

/// W4a8 and W8a8: each output is the exact sum of a row's products times the row's multiplier, rounded to
/// a whole number of 8 bits, times the outputs' scale. The same alone or among others.
#[test]
fn products_of_whole_numbers_are_exact() {
    for kind in [Kind::W4a8, Kind::W8a8] {
        for (wr, cols) in [(8, 32), (40, 256), (72, 2560), (16, 5152)] {
            let (input, output) = (0.0037, 0.21 * (cols as f32).sqrt());
            let (codes, scales, w) = whole_numbers(kind, wr, cols, input, output);
            for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 33, 135] {
                let mut x = noise(n * cols, 50 + n as u32);
                x[..cols / 2].fill(-9.0);
                let mut a = Activations::default();
                a.set_fixed(&x, cols, input);
                let x: Vec<i64> = x.iter().map(|x| (x / input).round_ties_even().clamp(-128.0, 127.0) as i64).collect();
                let want = |r: usize, s: usize| {
                    let sum: i64 = codes[r * cols..][..cols].iter().zip(&x[s * cols..]).map(|(&w, x)| w as i64 * x).sum();
                    let m = (input as f64 * scales[r] as f64 / output as f64) as f32;
                    (sum as f32 * m).round_ties_even().clamp(-128.0, 127.0) * output
                };
                let mut all = vec![7.0; n * wr];
                matmul(&mut all, &a, &w, kind);
                for (i, &y) in all.iter().enumerate() {
                    assert_eq!(y, want(i % wr, i / wr), "{kind:?} {wr} x {cols}, row {} of {n}, output {}", i / wr, i % wr);
                }
                let mut seen: Vec<i32> = all.iter().map(|y| (y / output).round() as i32).collect();
                seen.sort_unstable();
                seen.dedup();
                assert!(seen.len() > 6 && seen[0] > -129 && seen[seen.len() - 1] < 128, "{seen:?}");
                let mut plain = vec![7.0; n * wr];
                rows_scalar(&mut plain, &a, 0..n, &w, kind);
                assert!((0..n * wr).all(|i| plain[i % wr * n + i / wr].to_bits() == all[i].to_bits()), "{kind:?}: the plain kernel");
                // some weight rows and some activation rows
                for from in [0, n / 2] {
                    let mut some = vec![7.0; 8 * (n - from)];
                    rows(&mut some, &a, from..n, &w, kind, wr - 8);
                    for (i, &y) in some.iter().enumerate() {
                        assert_eq!(y, want(wr - 8 + i / (n - from), from + i % (n - from)), "{kind:?} {wr} x {cols}, {from}..{n}");
                    }
                }
            }
        }
    }
    // their rows are not one after another
    assert!(dequantize(Kind::W4a8, &[0; 24], &mut [0.0; 32]).is_err());
}

/// An FFN of whole numbers that takes some rows through all of it gives what its products, its gelu and its
/// roundings give one after another.
#[test]
fn rows_go_through_an_ffn_of_whole_numbers_at_once() {
    let (d, wide) = (64, 320);
    for kind in [Kind::W4a8, Kind::W8a8] {
        let (input, between) = (0.0037, 0.9);
        let [gate, up] = [1.7, 2.9].map(|output| whole_numbers(kind, wide, d, input, output).2);
        let down = whole_numbers(kind, d, wide, between, 900.0).2;
        for n in [1, 5, 33, 300] {
            let mut a = Activations::default();
            a.set_fixed(&noise(n * d, 60 + n as u32), d, input);
            let [mut g, mut u] = [&gate, &up].map(|w| {
                let mut y = vec![0.0; n * wide];
                matmul(&mut y, &a, w, kind);
                y
            });
            gelu_mul(&mut g, &u);
            u = vec![0.0; n * d];
            let mut inner = Activations::default();
            inner.set_fixed(&g, wide, between);
            matmul(&mut u, &inner, &down, kind);
            let mut seen: Vec<i32> = u.iter().map(|y| (y / 900.0).round() as i32).collect();
            seen.sort_unstable();
            seen.dedup();
            assert!(seen.len() > 20 && seen[0] > -129 && seen[seen.len() - 1] < 128, "{seen:?}");
            for (from, to) in [(0, n), (n / 2, n), (0, n.div_ceil(2))] {
                let mut y = vec![7f32; (to - from) * d];
                gated(&mut y, &a, from, [&gate, &up, &down].map(|w| (&w[..], kind)), &mut inner);
                assert!(y.iter().zip(&u[from * d..]).all(|(y, want)| y.to_bits() == want.to_bits()), "{kind:?}, {from}..{to} of {n}");
            }
        }
    }
}

#[test]
fn matmul_puts_each_output_in_its_place() {
    // 37 weight rows and 9 activation rows: neither a multiple of four, nor of a thread's share;
    // each output is what its rows give alone
    for (kind, w, _) in golden() {
        let rb = kind.row_bytes(256).unwrap();
        let w = &w.repeat(3)[..37 * rb];
        let x = noise(9 * 256, 5);
        let mut all = vec![0.0; 9 * 37];
        matmul(&mut all, &activations(&x, 256), w, kind);
        for (s, x) in x.chunks_exact(256).enumerate() {
            let mut one = vec![0.0; 37];
            matmul(&mut one, &activations(x, 256), w, kind);
            assert!((0..37).all(|r| all[s * 37 + r].to_bits() == one[r].to_bits()), "{kind:?}, activation row {s}");
        }
    }
}

#[test]
fn activations_without_the_rounding_by_256() {
    // every kind but Q2_K and Q3_K gives the same without it, and those two refuse to go without it
    for (kind, w, _) in golden() {
        let x = noise(9 * 1024, 21);
        let mut narrow = Activations::default();
        narrow.set_with(&x, 1024, false);
        let (mut want, mut got) = (vec![0.0; 9 * 4], vec![0.0; 9 * 4]);
        matmul(&mut want, &activations(&x, 1024), &w, kind);
        if matches!(kind, Kind::Q2K | Kind::Q3K) {
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| matmul(&mut got, &narrow, &w, kind))).is_err(), "{kind:?}");
            continue;
        }
        matmul(&mut got, &narrow, &w, kind);
        assert!(want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "{kind:?}");
        // and gathered rows of them
        let mut g = Activations::default();
        g.gather(&narrow, &[4, 1]);
        let mut two = vec![0.0; 2 * 4];
        matmul(&mut two, &g, &w, kind);
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!((bits(&two[..4]), bits(&two[4..])), (bits(&want[16..20]), bits(&want[4..8])), "{kind:?} gathered");
    }
}

#[test]
fn gathered_rows_are_the_same_rows() {
    let (kind, w, _) = golden().remove(8);
    let a = activations(&noise(5 * 1024, 3), 1024);
    let mut g = Activations::default();
    g.gather(&a, &[4, 1]);
    let (mut all, mut two) = (vec![0.0; 20], vec![0.0; 8]);
    matmul(&mut all, &a, &w, kind);
    matmul(&mut two, &g, &w, kind);
    assert_eq!(two[..4], all[16..]);
    assert_eq!(two[4..], all[4..8]);
}

#[test]
fn zero_and_nan_activations() {
    for (kind, w, _) in golden() {
        let mut y = vec![1.0; 4];
        matmul(&mut y, &activations(&[0.0; 1024], 1024), &w, kind);
        assert!(y.iter().all(|&y| y == 0.0));
        for v in [f32::NAN, f32::INFINITY, f32::MAX] {
            matmul(&mut y, &activations(&[v; 1024], 1024), &w, kind);
        }
    }
}

#[test]
fn rope_pairs_halves() {
    let mut x = [1.0, 2.0, 3.0, 4.0];
    let mut angles = Vec::new();
    rope_angles(3, 4, 10_000.0, &mut angles);
    rope(&mut x, &angles);
    let want = [3f32.cos() - 3.0 * 3f32.sin(), 2.0 * 0.03f32.cos() - 4.0 * 0.03f32.sin(), 3.0 * 3f32.cos() + 3f32.sin()];
    assert!(x.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{x:?}");
}

#[test]
fn softmax_large_values() {
    let mut x = [1000.0, 999.0, -1e9];
    softmax(&mut x);
    assert!((x[0] - 0.731_058_6).abs() < 1e-6 && (x[1] - 0.268_941_4).abs() < 1e-6 && x[2] < 1e-30, "{x:?}");
}

/// `n` new floats that end where the process's memory ends: a read past them faults.
#[cfg(unix)]
#[allow(unsafe_code)]
fn at_the_end_of_memory(n: usize) -> &'static mut [f32] {
    // SAFETY: two new pages, of which the second goes back at once; the first is never given back,
    // and the slice is its last n floats.
    unsafe {
        let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
        let p = libc::mmap(std::ptr::null_mut(), 2 * page, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0);
        assert_ne!(p, libc::MAP_FAILED);
        assert_eq!(libc::munmap(p.byte_add(page), page), 0);
        std::slice::from_raw_parts_mut(p.byte_add(page).cast::<f32>().sub(n), n)
    }
}

#[test]
#[cfg(unix)]
fn softmax_reads_only_its_floats() {
    // A short loop can become a masked load, which QEMU 10.2 faults on when its unused lanes are
    // past the memory, though the processor does not: a long conversation's attention crashed so.
    for n in 1..=20 {
        let x = at_the_end_of_memory(n);
        x.copy_from_slice(&noise(n, 7));
        let mut want = x.to_vec();
        softmax(&mut want);
        softmax(x);
        assert_eq!(x, want, "{n}");
    }
}

#[test]
fn silu_is_close() {
    for v in [-100.0f32, -3.0, -0.1, 0.0, 0.5, 8.0, 100.0] {
        let mut g = [v];
        silu_mul(&mut g, &[2.0]);
        let want = 2.0 * v as f64 / (1.0 + (-v as f64).exp());
        assert!((g[0] as f64 - want).abs() <= 1e-6 * want.abs().max(1e-6), "{v}: {} and {want}", g[0]);
    }
}

#[test]
fn attention_matches_the_definition() {
    for d in [32, 20] {
        // past 32 keys, the values are summed in parts
        for len in [1, 4, 5, 11, 32, 33, 300, 600] {
            // keys and values of two heads, a position after another, as the conversation keeps them
            let halves = |x: Vec<f32>| x.into_iter().map(f16::from_f32).collect::<Vec<_>>();
            let (q, k, v) = (noise(8 * d, 1), halves(noise(2 * len * d, 2)), halves(noise(2 * len * d, 3)));
            let (k, v): (Vec<&[f16]>, Vec<&[f16]>) = (k.chunks(d).skip(1).step_by(2).collect(), v.chunks(d).skip(1).step_by(2).collect());
            let mut out = vec![9.0; 8 * d];
            attend(&mut out, &q, &k, &v, d, 0.5);
            // each query gets the same among any number of others
            for n in [1, 2, 4, 6] {
                let mut some = vec![9.0; n * d];
                attend(&mut some, &q[..n * d], &k, &v, d, 0.5);
                assert_eq!(some, out[..n * d], "{n} queries, d {d}, {len} keys");
            }
            let mut last = vec![9.0; 4 * d];
            attend(&mut last, &q[4 * d..], &k, &v, d, 0.5);
            assert_eq!(last, out[4 * d..]);
            for h in 0..8 {
                // every sum in order, each product fused to it
                let score = |k: &[f16]| q[h * d..][..d].iter().zip(k).fold(0.0, |sum: f32, (q, k)| q.mul_add(k.to_f32(), sum));
                let mut p: Vec<f32> = k.iter().map(|k| score(k) * 0.5).collect();
                softmax(&mut p);
                for j in 0..d {
                    let want = p.iter().zip(&v).fold(0.0, |sum: f32, (p, v)| p.mul_add(v[j].to_f32(), sum));
                    let got = out[h * d + j];
                    // the bits on ARM, whatever computes it
                    let far = if cfg!(target_arch = "aarch64") { 0.0 } else { 1e-5 * want.abs().max(1.0) };
                    assert!((got - want).abs() <= far, "{got} for {want}: d {d}, {len} keys");
                }
            }
        }
    }
}

/// Heads' keys and values as a conversation keeps them.
fn kept<T: Store>(keys: &[f32], values: &[f32], d: usize) -> (Vec<T>, Vec<T>) {
    let mut kept = (vec![T::default(); keys.len() / d * T::key(d)], vec![T::default(); values.len()]);
    let rows = kept.0.chunks_exact_mut(T::key(d)).zip(kept.1.chunks_exact_mut(d));
    keys.chunks_exact(d).zip(values.chunks_exact(d)).zip(rows).for_each(|((key, value), (k, v))| T::keep(key, value, k, v));
    kept
}

/// Each head's rows of `d`, where a position has all the heads' one after another.
fn by_head<T>(x: &[T], heads: usize, d: usize) -> Vec<Vec<&[T]>> {
    (0..heads).map(|h| x.chunks_exact(d).skip(h).step_by(heads).collect()).collect()
}

/// What some queries take from keys and values that are kept in `T`.
fn attended<T: Store>(q: &[f32], keys: &[f32], values: &[f32], d: usize, scale: f32) -> Vec<f32> {
    let ((k, v), mut out) = (kept::<T>(keys, values, d), vec![9.0; q.len()]);
    attend(&mut out, q, &by_head(&k, 1, T::key(d))[0], &by_head(&v, 1, d)[0], d, scale);
    out
}

/// Over keys and values of int8: queries, keys and values are whole numbers of a scale each, the largest 127, and a
/// query's weights by the values' scales are whole numbers too, the largest 16383 or 132,000 in all.
#[test]
fn attention_in_whole_numbers() {
    let whole = |x: &[f32]| {
        let scale = x.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
        (x.iter().map(|x| if scale > 0.0 { (x / scale).round_ties_even() as i64 } else { 0 }).collect::<Vec<_>>(), scale)
    };
    for d in [16, 20, 64, 96, 256, 512] {
        for len in [1, 3, 4, 17, 63, 64, 65, 130, 1100] {
            let (q, mut keys, mut values) = (noise(8 * d, 1), noise(len * d, 2), noise(len * d, 3));
            // a position that gives nothing, and one whose values are far larger
            keys[..d].fill(0.0);
            values[..d].fill(0.0);
            values[(len - 1) * d..].iter_mut().for_each(|v| *v *= 20.0);
            // scores that are near one another, and others that leave most of the weights at 0
            for scale in [2.4 / d as f32, 240.0 / d as f32] {
                let all = attended::<i8>(&q, &keys, &values, d, scale);
                for n in [1, 2, 4, 6] {
                    let some = attended::<i8>(&q[..n * d], &keys, &values, d, scale);
                    assert_eq!(some, all[..n * d], "{n} queries, d {d}, {len} keys");
                }
                for (q, got) in q.chunks_exact(d).zip(all.chunks_exact(d)) {
                    let (codes, by) = whole(q);
                    let score = |k: &[f32]| {
                        let (k, scale_of) = whole(k);
                        codes.iter().zip(&k).map(|(q, k)| q * k).sum::<i64>() as f32 * (by * scale * scale_of)
                    };
                    let mut w: Vec<f32> = keys.chunks_exact(d).map(score).collect();
                    softmax(&mut w);
                    let values: Vec<_> = values.chunks_exact(d).map(whole).collect();
                    w.iter_mut().zip(&values).for_each(|(w, (_, scale))| *w *= scale);
                    // a sum of floats, 16 at a time
                    let mut sums = [0.0; 16];
                    w.iter().enumerate().for_each(|(i, w)| sums[i % 16] += w);
                    let (sum, most) = (sums.iter().sum::<f32>(), w.iter().fold(0f32, |m, &w| m.max(w)));
                    let by = if most > 0.0 { (16383.0 / most).min((132_000.0 - len as f32 / 2.0) / sum) } else { 1.0 };
                    let w: Vec<i64> = w.iter().map(|w| (w * by).round_ties_even() as i64).collect();
                    assert!(w.iter().sum::<i64>() * 127 <= 1 << 24);
                    for (j, got) in got.iter().enumerate() {
                        let want = w.iter().zip(&values).map(|(w, (v, _))| w * v[j]).sum::<i64>() as f32 * (1.0 / by);
                        assert_eq!(got.to_bits(), want.to_bits(), "{got} for {want}: d {d}, {len} keys, scale {scale}");
                    }
                }
            }
        }
    }
    // where no number is far larger than the others, as after a norm
    let [q, keys, values] =
        [8, 300, 300].map(|n| noise(n * 256, n as u32).into_iter().map(|x| 3.0 * x.clamp(-0.5, 0.5)).collect::<Vec<_>>());
    let (codes, floats) = (attended::<i8>(&q, &keys, &values, 256, 0.1), attended::<f16>(&q, &keys, &values, 256, 0.1));
    let far = codes.iter().zip(&floats).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(far < 0.02, "{far} from the floats");
}

/// Reading a prompt, positions go together. Each gets what it gets by itself, whatever goes with it,
/// over all the keys up to its own or the last few.
#[test]
fn attention_of_many_positions() {
    many_positions::<f16>();
    many_positions::<i8>();
}

fn many_positions<T: Store>() {
    let heads = 2;
    // few queries, few keys and more than go at once, in heads that a matrix unit takes and not
    let shapes =
        [(32, 270, 4, 37), (20, 300, 4, 37), (64, 270, 1, 3), (128, 280, 2, 130), (64, 530, 8, 37), (256, 37, 1, 37), (64, 1, 8, 1)];
    for (d, len, share, n) in shapes {
        let ((k, v), q) = (kept::<T>(&noise(heads * len * d, 5), &noise(heads * len * d, 6), d), noise(n * heads * share * d, 7));
        let (k, v) = (by_head(&k, heads, T::key(d)), by_head(&v, heads, d));
        for window in [usize::MAX, 512, 256, 9, 1] {
            let all = attention(&q, &k, &v, 0.5, n, window);
            assert_eq!(all.len(), q.len());
            for (i, (got, q)) in all.chunks_exact(share * d).zip(q.chunks_exact(share * d)).enumerate() {
                let (r, h) = (i / heads, i % heads);
                let end = len - n + r + 1;
                let see = end.saturating_sub(window)..end;
                let mut want = vec![9.0; share * d];
                attend(&mut want, q, &k[h][see.clone()], &v[h][see], d, 0.5);
                assert_eq!(got, want, "position {r} of {n}, head {h}, d {d}, {len} keys, window {window}");
            }
        }
    }
}

#[test]
fn gelu_is_the_tanh_formula() {
    let xs = [-3.0f32, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0];
    let mut y = xs.to_vec();
    gelu(&mut y);
    for (&x, &y) in xs.iter().zip(&y) {
        let x = x as f64;
        let want = 0.5 * x * (1.0 + (0.7978845608 * (x + 0.044715 * x * x * x)).tanh());
        assert!((y as f64 - want).abs() < 1e-6, "{x}: {y} and {want}");
    }
    let mut g = xs.to_vec();
    gelu_mul(&mut g, &[2.0; 7]);
    assert!(g.iter().zip(&y).all(|(g, y)| (g - 2.0 * y).abs() < 1e-6), "{g:?}");
    // far from 0, its limits and no NaN
    let mut far = vec![-100.0f32, 100.0];
    gelu(&mut far);
    assert!(far[0].abs() < 1e-30 && far[1] == 100.0, "{far:?}");
}

#[test]
fn rope_factors_leave_pairs_alone() {
    let (mut plain, mut angles) = (Vec::new(), Vec::new());
    rope_angles(7, 8, 10000.0, &mut plain);
    rope_angles_with(7, 8, 10000.0, &[], &mut angles);
    assert_eq!(angles, plain);
    rope_angles_with(7, 8, 10000.0, &[1.0, 1.0, 1e30, 1e30], &mut angles);
    assert_eq!(angles[..2], plain[..2]);
    let head: Vec<f32> = (1..=8).map(|i| i as f32).collect();
    let mut h = head.clone();
    rope(&mut h, &angles);
    // pairs (j, j + 4): the first two turn, the others stay
    for j in 0..4 {
        assert_eq!((h[j], h[j + 4]) == (head[j], head[j + 4]), j >= 2, "pair {j}: {h:?}");
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn eights_give_the_same_bits() {
    // Q4_K, Q5_K, Q6_K and Q2F reordered eight rows at a time give each output the bits of the rows as
    // they were, for one activation row or many, and give each row back as it was
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (kind, w, _) in golden() {
        if !matches!(kind, Kind::Q4K | Kind::Q5K | Kind::Q6K | Kind::Q2F) {
            continue;
        }
        let span = kind.row_bytes(256).unwrap();
        // and the same blocks with d and dmin below f16's normal numbers, or f32's
        let mut tiny = w.clone();
        for (i, b) in tiny.chunks_exact_mut(span).enumerate() {
            let d = if kind == Kind::Q6K { 208 } else { 0 };
            b[d..d + 2].copy_from_slice(&(1 + i as u16 * 37 % 1023).to_le_bytes());
            match kind {
                Kind::Q6K => {}
                Kind::Q2F => b[2..4].fill(0),
                _ => b[2..4].copy_from_slice(&(0x8000 | (3 + i as u16 * 11 % 1023)).to_le_bytes()),
            }
        }
        // and blocks whose codes are all the least or the most, and so their scales: the largest sums
        let mut most = w.clone();
        for (i, b) in most.chunks_exact_mut(span).enumerate() {
            if kind == Kind::Q2F {
                b[4..].fill([0xAA, 0x55][i % 2]);
                continue;
            }
            let (codes, scales) = if kind == Kind::Q6K { (0..192, 192..208) } else { (16..span, 4..16) };
            b[codes].fill([0, 0xFF][i % 2]);
            b[scales].fill(if kind == Kind::Q6K { [0x80, 0x7F][i / 2 % 2] } else { 0xFF });
        }
        for (w, (rows, cols)) in [(&w, (16, 256)), (&w, (32, 1024)), (&tiny, (32, 1024)), (&most, (16, 512))] {
            let plain: Vec<u8> =
                (0..rows).flat_map(|r| (0..cols / 256).flat_map(move |b| w[(r + 3 * b) % 16 * span..][..span].to_vec())).collect();
            let mut by8 = plain.clone();
            assert!(eights(kind, &mut by8, rows), "{kind:?}");
            let rb = kind.row_bytes(cols).unwrap();
            let mut row = vec![0u8; rb];
            for r in 0..rows {
                eight_row(kind, &by8, rows, r, &mut row);
                assert!(row == plain[r * rb..][..rb], "{kind:?}, row {r} of {rows}");
            }
            for n in [1, 2, 3, 4, 5, 6, 7, 8, 33, 70, 129] {
                let mut x = noise(n * cols, 23 + n as u32);
                // rows whose codes are all 127, and all -127
                x.chunks_exact_mut(cols).skip(1).step_by(3).for_each(|x| x.fill(0.7));
                x.chunks_exact_mut(cols).skip(2).step_by(3).for_each(|x| x.fill(-1.1));
                let a = activations(&x, cols);
                let (mut want, mut got) = (vec![0.0; n * rows], vec![1.0; n * rows]);
                matmul(&mut want, &a, &plain, kind);
                matmul_eights(&mut got, &a, &by8, kind);
                let mut plainest = vec![2.0; n * rows];
                rows_scalar(&mut plainest, &a, 0..n, &plain, kind);
                assert!((0..n * rows).all(|i| plainest[i % rows * n + i / rows].to_bits() == want[i].to_bits()), "{kind:?}");
                assert_eq!(bits(&got), bits(&want), "{kind:?}, {rows} rows of {cols}, {n} activation rows");
            }
        }
    }
}

#[test]
fn matmul_floats_gives_the_dots() {
    // each output is `dot` of the weight row as floats and the activation row, to the bit, with
    // one activation row as with several, rows of any width, odd numbers of both kinds of rows
    for (cols, n, wr) in [(40, 1, 3), (40, 3, 70), (2560, 1, 70), (2560, 2, 33), (2560, 7, 70), (24, 5, 37), (8, 3, 5), (256, 64, 41)] {
        let (w, x) = (noise(wr * cols, 17), noise(n * cols, 19));
        for kind in [Kind::F32, Kind::F16, Kind::Bf16] {
            let (bytes, w): (Vec<u8>, Vec<f32>) = match kind {
                Kind::F32 => (w.iter().flat_map(|v| v.to_le_bytes()).collect(), w.clone()),
                Kind::F16 => {
                    let h: Vec<f16> = w.iter().map(|&v| f16::from_f32(v)).collect();
                    (h.iter().flat_map(|v| v.to_le_bytes()).collect(), h.iter().map(|v| v.to_f32()).collect())
                }
                _ => {
                    let b: Vec<half::bf16> = w.iter().map(|&v| half::bf16::from_f32(v)).collect();
                    (b.iter().flat_map(|v| v.to_le_bytes()).collect(), b.iter().map(|v| v.to_f32()).collect())
                }
            };
            let mut y = vec![0.0; n * wr];
            matmul_floats(&mut y, &x, cols, &bytes, kind);
            for s in 0..n {
                for r in 0..wr {
                    let want = dot(&w[r * cols..][..cols], &x[s * cols..][..cols]);
                    assert_eq!(y[s * wr + r].to_bits(), want.to_bits(), "{kind:?}, {cols} wide, row {s} of {n}, weight {r}");
                }
            }
        }
    }
}

#[test]
fn matmul_f32_and_bf16() {
    let cols = 40;
    for (n, wr) in [(1, 3), (3, 3), (3, 70)] {
        let (w, x) = (noise(wr * cols, 11), noise(n * cols, 13));
        for kind in [Kind::F32, Kind::Bf16] {
            let (bytes, w): (Vec<u8>, Vec<f32>) = match kind {
                Kind::F32 => (w.iter().flat_map(|v| v.to_le_bytes()).collect(), w.clone()),
                _ => {
                    let b: Vec<half::bf16> = w.iter().map(|&v| half::bf16::from_f32(v)).collect();
                    (b.iter().flat_map(|v| v.to_le_bytes()).collect(), b.iter().map(|v| v.to_f32()).collect())
                }
            };
            let mut y = vec![0.0; n * wr];
            matmul_floats(&mut y, &x, cols, &bytes, kind);
            for s in 0..n {
                for r in 0..wr {
                    let want: f64 = (0..cols).map(|i| w[r * cols + i] as f64 * x[s * cols + i] as f64).sum();
                    let got = y[s * wr + r] as f64;
                    assert!((got - want).abs() < 1e-4, "{kind:?}, row {s} of {n}, weight {r} of {wr}: {got} and {want}");
                }
            }
        }
    }
}
