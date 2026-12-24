//! GB/s of weights through the kernels: cargo bench --bench kernels
use phoenix::gguf::Kind;
use phoenix::kernels::*;
use std::time::Instant;

fn main() {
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
}
