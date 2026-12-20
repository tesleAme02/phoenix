mod common;
use colibri_rs::gguf::{Gguf, Kind};
use colibri_rs::{Error, Result};
use common::*;

fn message(r: Result<Gguf>) -> String {
    match r {
        Ok(_) => panic!("opened"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn reads_config() {
    let g = Gguf::open(&fixture()).unwrap();
    let c = g.config();
    assert_eq!((c.layers, c.hidden, c.heads, c.kv_heads, c.head_dim), (2, 256, 4, 2, 64));
    assert_eq!((c.experts, c.top_k, c.inter, c.vocab), (8, 2, 256, 512));
    assert_eq!((c.theta, c.eps), (1e7, 1e-6));
    let t = g.tensor("blk.0.attn_v.weight").unwrap();
    assert_eq!((t.kind, t.cols, t.rows, t.bytes), (Kind::Q4K, 256, 128, 128 * 144));
    assert!(g.tensor("nope").is_err());
}

#[test]
fn expert_slots_are_aligned() {
    let g = Gguf::open(&fixture()).unwrap();
    for l in 0..2 {
        for e in 0..8 {
            let s = g.expert(l, e);
            assert_eq!(s.offset % 4096, 0);
            assert_eq!(s.parts.iter().sum::<usize>(), s.bytes);
            assert!(s.bytes <= g.slot_bytes());
            assert_eq!(s.kinds, [Kind::Q2K, Kind::Q2K, if l == 0 { Kind::Q3K } else { Kind::Q2K }]);
        }
    }
}

#[test]
fn rejects_link_mode() {
    let d = edited("link", |_| ());
    let j = d.0.join("gguf.json");
    std::fs::write(&j, std::fs::read_to_string(&j).unwrap().replace("copy", "link")).unwrap();
    assert!(message(Gguf::open(&d.0)).contains("coli import --mode copy"));
}

#[test]
fn rejects_truncated_file() {
    // in the header, in the tensor table, in the data
    for (i, keep) in [0, 3, 30, 5000, 20_000, 1_000_000].into_iter().enumerate() {
        let d = edited(&format!("cut{i}"), |b| b.truncate(keep));
        assert!(Gguf::open(&d.0).is_err(), "{keep} bytes");
    }
}

#[test]
fn rejects_overflowing_dims() {
    let d = edited("dims", |b| {
        let at = after(b, "blk.0.attn_q.weight") + 4;
        b[at..at + 8].copy_from_slice(&(1u64 << 62).to_le_bytes());
        b[at + 8..at + 16].copy_from_slice(&(1u64 << 62).to_le_bytes());
    });
    assert!(message(Gguf::open(&d.0)).contains("blk.0.attn_q.weight"));
}

#[test]
fn rejects_huge_counts() {
    for (i, at) in [8, 16].into_iter().enumerate() {
        let d = edited(&format!("count{i}"), |b| b[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes()));
        assert!(Gguf::open(&d.0).is_err());
    }
    let d = edited("array", |b| {
        let at = after(b, "colibri.expert_bytes") + 8;
        b[at..at + 8].copy_from_slice(&(1u64 << 61).to_le_bytes());
    });
    assert!(Gguf::open(&d.0).is_err());
}

#[test]
fn rejects_unknown_type() {
    let d = edited("type", |b| {
        let at = after(b, "blk.1.attn_v.weight") + 4 + 16;
        b[at..at + 4].copy_from_slice(&19u32.to_le_bytes());
    });
    let m = message(Gguf::open(&d.0));
    assert!(m.contains("blk.1.attn_v.weight") && m.contains("19"), "{m}");
}

#[test]
fn rejects_other_architecture() {
    let d = edited("arch", |b| {
        let at = after(b, "general.architecture") + 12;
        b[at..at + 8].copy_from_slice(b"llamamoe");
    });
    let r = Gguf::open(&d.0);
    assert!(matches!(&r, Err(Error::Unsupported(m)) if m.contains("llamamoe")));
}
