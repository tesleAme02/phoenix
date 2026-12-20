//! GB/s of random expert-sized reads: cargo bench --bench disk -- <model directory>
use colibri_rs::{gguf::Gguf, reader::Reader, sys::AlignedBuf};
use std::{path::Path, sync::mpsc::channel, time::Instant};

fn main() {
    let Some(dir) = std::env::args().skip(1).find(|a| !a.starts_with("--")) else {
        return eprintln!("usage: cargo bench --bench disk -- <model directory>");
    };
    let g = Gguf::open(Path::new(&dir)).unwrap();
    let c = g.config();
    let mut x = std::process::id() as usize;
    for threads in [1, 2, 4, 8] {
        let r = Reader::new(g.path(), threads).unwrap();
        let (tx, rx) = channel();
        let mut submit = |buf| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let e = g.expert((x >> 33) % c.layers, (x >> 45) % c.experts);
            r.submit(0, e.offset, buf, e.bytes, &tx);
            e.bytes
        };
        let (t, mut bytes) = (Instant::now(), 0);
        (0..threads).for_each(|_| bytes += submit(AlignedBuf::new(g.slot_bytes()).unwrap()));
        for i in 1..=1000 {
            let d = rx.recv().unwrap();
            d.result.unwrap();
            if i + threads <= 1000 {
                bytes += submit(d.buf);
            }
        }
        println!("{threads} threads: {:.2} GB/s", bytes as f64 / t.elapsed().as_secs_f64() / 1e9);
    }
}
