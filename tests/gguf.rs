mod common;
use common::*;
use phoenix::gguf::{Gguf, Kind};
use phoenix::{Error, Result};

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
    assert!(message(Gguf::open(&d.0)).contains("phoenix import"));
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
        b[at..at + 4].copy_from_slice(&9u32.to_le_bytes());
    });
    let m = message(Gguf::open(&d.0));
    assert!(m.contains("blk.1.attn_v.weight") && m.contains("type 9 "), "{m}");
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

enum Val {
    U32(u32),
    F32(f32),
    Str(&'static str),
    Bools(Vec<bool>),
    /// An array of zeros, of u64 if wide and of u32 if not.
    Zeros(usize, bool),
}

/// The directory of an imported model without experts, whose only tensor is a `token_embd` of 4 rows.
fn imported(name: &str, hidden: u64, kv: Vec<(String, Val)>) -> Edited {
    let string = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend((kv.len() as u64).to_le_bytes());
    for (k, v) in &kv {
        string(&mut b, k);
        match v {
            Val::U32(v) => b.extend([4u32.to_le_bytes(), v.to_le_bytes()].concat()),
            Val::F32(v) => b.extend([6u32.to_le_bytes(), v.to_le_bytes()].concat()),
            Val::Str(s) => {
                b.extend(8u32.to_le_bytes());
                string(&mut b, s);
            }
            Val::Bools(v) => {
                b.extend([9u32.to_le_bytes(), 7u32.to_le_bytes()].concat());
                b.extend((v.len() as u64).to_le_bytes());
                b.extend(v.iter().map(|&x| x as u8));
            }
            Val::Zeros(n, wide) => {
                b.extend([9u32.to_le_bytes(), if *wide { 10u32 } else { 4 }.to_le_bytes()].concat());
                b.extend((*n as u64).to_le_bytes());
                b.extend(vec![0; n * if *wide { 8 } else { 4 }]);
            }
        }
    }
    string(&mut b, "token_embd.weight");
    b.extend(2u32.to_le_bytes());
    b.extend([hidden.to_le_bytes(), 4u64.to_le_bytes()].concat());
    // of floats, at the start of the data
    b.extend([0; 4 + 8]);
    b.resize(b.len().next_multiple_of(32) + 16 * hidden as usize, 0);
    let dir = std::env::temp_dir().join(format!("phoenix-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.colibri.gguf"), b).unwrap();
    std::fs::write(dir.join("gguf.json"), r#"{"mode": "copy", "gguf": "model.colibri.gguf"}"#).unwrap();
    Edited(dir)
}

/// The keys of gemma-4-E4B-it's GGUF, and what `phoenix import` adds to them.
fn gemma4_keys(layers: usize) -> Vec<(String, Val)> {
    let key = |k: &str| format!("gemma4.{k}");
    let mut kv = vec![("general.architecture".to_string(), Val::Str("gemma4")), ("colibri.layout".into(), Val::Str("expert-packed-v1"))];
    for (k, n, wide) in [("types", 3, false), ("bytes", 3, true), ("stride", 1, true), ("dims", 6, true)] {
        kv.push((format!("colibri.expert_{k}"), Val::Zeros(n * 42, wide)));
    }
    for (k, v) in [
        ("block_count", 42),
        ("context_length", 131072),
        ("embedding_length", 2560),
        ("feed_forward_length", 10240),
        ("attention.head_count", 8),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 512),
        ("attention.value_length", 512),
        ("attention.sliding_window", 512),
        ("attention.shared_kv_layers", 18),
        ("embedding_length_per_layer_input", 256),
        ("attention.key_length_swa", 256),
        ("attention.value_length_swa", 256),
        ("rope.dimension_count", 512),
        ("rope.dimension_count_swa", 256),
    ] {
        kv.push((key(k), Val::U32(v)));
    }
    for (k, v) in [
        ("rope.freq_base", 1e6),
        ("rope.freq_base_swa", 1e4),
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("final_logit_softcapping", 30.0),
    ] {
        kv.push((key(k), Val::F32(v)));
    }
    kv.push((key("attention.sliding_window_pattern"), Val::Bools((0..layers).map(|l| l % 6 != 5).collect())));
    kv
}

#[test]
fn gemma4_config_from_header() {
    let d = imported("gemma4", 2560, gemma4_keys(42));
    let g = Gguf::open(&d.0).unwrap();
    let c = g.config();
    assert_eq!((c.arch.name(), c.arch.has_experts(), c.arch.has_delta()), ("gemma4", false, false));
    assert_eq!((c.layers, c.hidden, c.heads, c.kv_heads, c.head_dim, c.rotary), (42, 2560, 8, 2, 512, 512));
    assert_eq!((c.shared, c.experts, c.attention_every, c.theta, c.context), (10240, 0, 1, 1e6, 131072));
    let gemma = c.gemma.as_ref().unwrap();
    assert_eq!((gemma.local[4], gemma.local[5], gemma.own_kv, gemma.window), (true, false, 24, 512));
    assert_eq!((gemma.head_dim_local, gemma.theta_local, gemma.per_layer, gemma.softcap), (256, 1e4, 256, 30.0));
    let sources: Vec<usize> = [0, 23, 24, 29, 40, 41].into_iter().map(|l| c.kv_source(l)).collect();
    assert_eq!(sources, [0, 23, 22, 23, 22, 23]);
    assert_eq!((c.head_dim_of(0), c.head_dim_of(5), c.head_dim_of(24)), (256, 512, 256));

    // a pattern that does not say every layer
    let d = imported("gemma4-pattern", 2560, gemma4_keys(41));
    assert!(message(Gguf::open(&d.0)).contains("sliding_window_pattern"));

    // heads that share keys and give no whole 32s together: 4 of 20 values each
    let mut keys = gemma4_keys(42);
    for (_, v) in keys.iter_mut().filter(|(k, _)| k.ends_with("_length_swa") || k.ends_with("_count_swa")) {
        *v = Val::U32(20);
    }
    let d = imported("gemma4-heads", 2560, keys);
    assert!(message(Gguf::open(&d.0)).contains("heads"));
}
