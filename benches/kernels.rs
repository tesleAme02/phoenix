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
            let n = (64 << 20) / rb;
            let w: Vec<u8> = (0..n * rb).map(|i| (i * 31 % 61) as u8).collect();
            for s in [1, 32, 128] {
                let mut a = Activations::default();
                a.set(&(0..s * cols).map(|i| (i % 97) as f32 - 48.0).collect::<Vec<_>>(), cols);
                let mut y = vec![0.0; s * n];
                let best = (0..8)
                    .map(|_| {
                        let t = Instant::now();
                        pool.install(|| matmul(&mut y, &a, &w, kind));
                        t.elapsed().as_secs_f64()
                    })
                    .fold(f64::MAX, f64::min);
                println!(
                    "{threads} threads {kind:?} {s:2} rows: {:6.1} GB/s {:6.1} GMAC/s",
                    w.len() as f64 / best / 1e9,
                    (n * cols * s) as f64 / best / 1e9
                );
            }
        }
    }
}
