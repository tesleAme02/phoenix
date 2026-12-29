//! GB/s of weights through the kernels: cargo bench --bench kernels
use half::f16;
use phoenix::gguf::Kind;
use phoenix::kernels::*;
use std::time::Instant;

fn main() {
    // `cargo bench --bench kernels -- floats` measures only the products of floats, `-- attention` only
    // attention, and `-- Q4K Q6K` only those kinds
    let args: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with('-')).collect();
    let asked = |what: &str| args.is_empty() || args.iter().any(|a| a == what);
    let cols = 2048;
    for threads in [4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        for kind in [
            Kind::Q2K,
            Kind::Q3K,
            Kind::Q4K,
            Kind::Q6K,
            Kind::Q8_0,
            Kind::Q4_0,
            Kind::Iq3Xxs,
            Kind::Iq4Xs,
            Kind::Iq3S,
            Kind::Iq2Xxs,
            Kind::Iq1S,
            Kind::Q2_0,
        ] {
            if !asked(&format!("{kind:?}")) {
                continue;
            }
            // 64 MB of weights: more than the caches
            let rb = kind.row_bytes(cols).unwrap();
            let n = (64 << 20) / rb / 8 * 8;
            let w: Vec<u8> = (0..n * rb).map(|i| (i * 31 % 61) as u8).collect();
            // and as `eights` reorders them, where it does
            let mut by8 = w.clone();
            let by8 = eights(kind, &mut by8, n).then_some(by8);
            for s in [1, 32, 128] {
                let mut a = Activations::default();
                a.set(&(0..s * cols).map(|i| (i % 97) as f32 - 48.0).collect::<Vec<_>>(), cols);
                let mut y = vec![0.0; s * n];
                for (how, mul) in [("", matmul as fn(&mut [f32], &Activations, &[u8], Kind)), (" by eights", matmul_eights)] {
                    let w = if how.is_empty() {
                        &w
                    } else if let Some(by8) = &by8 {
                        by8
                    } else {
                        continue;
                    };
                    let best = (0..8)
                        .map(|_| {
                            let t = Instant::now();
                            pool.install(|| mul(&mut y, &a, w, kind));
                            t.elapsed().as_secs_f64()
                        })
                        .fold(f64::MAX, f64::min);
                    println!(
                        "{threads} threads {kind:?}{how} {s:2} rows: {:6.1} GB/s {:6.1} GMAC/s",
                        w.len() as f64 / best / 1e9,
                        (n * cols * s) as f64 / best / 1e9
                    );
                }
            }
        }
    }
    if asked("floats") {
        floats();
    }
    if asked("attention") {
        attentions();
    }
}

/// A layer's attention in the shapes of three models: a token that is written, and 256 of a prompt.
fn attentions() {
    for (model, heads, share, d) in [("Qwen3-Coder", 4, 8, 128), ("Qwen3.6", 2, 8, 256), ("Gemma 4", 2, 4, 512)] {
        attention_over::<f16>(model, heads, share, d);
    }
    attention_over::<i8>("the mobile Gemma 4", 2, 4, 512);
}

fn attention_over<T: Store>(model: &str, heads: usize, share: usize, d: usize) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    for len in [1000, 5000] {
        let x: Vec<f32> = (0..len * heads * d).map(|i| (i * 31 % 61) as f32 / 30.0 - 1.0).collect();
        let (mut k, mut v) = (vec![T::default(); len * heads * T::key(d)], vec![T::default(); len * heads * d]);
        let kept = k.chunks_exact_mut(T::key(d)).zip(v.chunks_exact_mut(d));
        x.chunks_exact(d).zip(kept).for_each(|(x, (k, v))| T::keep(x, x, k, v));
        let k: Vec<Vec<_>> = (0..heads).map(|h| k.chunks_exact(T::key(d)).skip(h).step_by(heads).collect()).collect();
        let v: Vec<Vec<_>> = (0..heads).map(|h| v.chunks_exact(d).skip(h).step_by(heads).collect()).collect();
        for n in [1, 256] {
            let q: Vec<f32> = (0..n * heads * share * d).map(|i| (i % 97) as f32 / 48.0 - 1.0).collect();
            let best = (0..8)
                .map(|_| {
                    let t = Instant::now();
                    std::hint::black_box(pool.install(|| attention(&q, &k, &v, 0.05, n, usize::MAX)));
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min);
            println!("4 threads attention of {model}, {len} keys, {n:3} positions: {:7.3} ms", best * 1e3);
        }
    }
}

/// Gemma 4 E4B's products of floats as it reads a prompt, 256 rows at a time, and as it writes.
fn floats() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    for (kind, cols, n) in [(Kind::Bf16, 2560, 10752), (Kind::F32, 2560, 256), (Kind::F32, 256, 2560)] {
        let w: Vec<f32> = (0..n * cols).map(|i| (i * 31 % 61) as f32 / 30.0 - 1.0).collect();
        let w: Vec<u8> = match kind {
            Kind::F32 => w.iter().flat_map(|v| v.to_le_bytes()).collect(),
            _ => w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect(),
        };
        for s in [1, 256] {
            let x: Vec<f32> = (0..s * cols).map(|i| (i % 97) as f32 / 48.0 - 1.0).collect();
            let mut y = vec![0.0; s * n];
            let best = (0..8)
                .map(|_| {
                    let t = Instant::now();
                    pool.install(|| matmul_floats(&mut y, &x, cols, &w, kind));
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min);
            println!("4 threads {kind:?} {n} rows of {cols}, {s:3} rows: {:6.1} GMAC/s", (n * cols * s) as f64 / best / 1e9);
        }
    }
}
