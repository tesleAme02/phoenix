mod common;
use common::*;
use phoenix::import::import;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn string_at(b: &[u8], at: &mut usize) -> String {
    let n = u64_at(b, *at) as usize;
    *at += 8 + n;
    String::from_utf8(b[*at - n..*at].to_vec()).unwrap()
}
fn skip(b: &[u8], ty: u32, at: &mut usize) {
    match ty {
        0 | 1 | 7 => *at += 1,
        4..=6 => *at += 4,
        10..=12 => *at += 8,
        8 => drop(string_at(b, at)),
        9 => {
            let (ty, n) = (u32_at(b, *at), u64_at(b, *at + 4));
            *at += 12;
            (0..n).for_each(|_| skip(b, ty, at));
        }
        _ => panic!("type {ty}"),
    }
}

/// The GGUF that the fixture was imported from, in `parts` files: its experts put together again
/// as three matrices a layer.
fn original(dir: &Path, parts: usize) -> PathBuf {
    let b = std::fs::read(fixture().join("model.colibri.gguf")).unwrap();
    let (n, kvs) = (u64_at(&b, 8), u64_at(&b, 16));
    let (mut at, mut kv, mut count) = (24, Vec::new(), 0u64);
    for _ in 0..kvs {
        let start = at;
        let key = string_at(&b, &mut at);
        let ty = u32_at(&b, at);
        at += 4;
        skip(&b, ty, &mut at);
        if !key.starts_with("colibri.") {
            kv.extend(&b[start..at]);
            count += 1;
        }
    }
    let mut infos = Vec::new();
    for _ in 0..n {
        let name = string_at(&b, &mut at);
        let dims: Vec<u64> = (0..u32_at(&b, at) as usize).map(|i| u64_at(&b, at + 4 + 8 * i)).collect();
        at += 4 + 8 * dims.len();
        infos.push((name, dims, u32_at(&b, at), u64_at(&b, at + 4) as usize));
        at += 12;
    }
    let data = at.next_multiple_of(4096);
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    for (name, dims, ty, offset) in infos {
        let from = &b[data + offset..];
        let Some(l) = name.strip_prefix("blk.").and_then(|s| s.strip_suffix(".ffn_exps_colibri")) else {
            let block = BTreeMap::from([(0, (1, 4)), (10, (256, 84)), (11, (256, 110)), (12, (256, 144)), (14, (256, 210))])[&ty];
            let bytes = dims.iter().product::<u64>() as usize / block.0 * block.1;
            tensors.push((name, dims, ty, from[..bytes].to_vec()));
            continue;
        };
        let mut skip = 0;
        for (part, ty) in [("gate", 10), ("up", 10), ("down", if l == "0" { 11 } else { 10 })] {
            let bytes = 256 * if ty == 11 { 110 } else { 84 };
            let all = (0..8).flat_map(|e| from[e * dims[0] as usize + skip..][..bytes].to_vec()).collect();
            // before the dense ones, as the order must not matter
            tensors.insert(0, (format!("blk.{l}.ffn_{part}_exps.weight"), vec![256, 256, 8], ty, all));
            skip += bytes;
        }
    }
    let each = tensors.len().div_ceil(parts);
    for (i, tensors) in tensors.chunks(each).enumerate() {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend(if i == 0 { count } else { 0 }.to_le_bytes());
        out.extend(if i == 0 { &kv[..] } else { &[] });
        let mut data = Vec::new();
        for (name, dims, ty, bytes) in tensors {
            out.extend((name.len() as u64).to_le_bytes());
            out.extend(name.as_bytes());
            out.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
            out.extend(ty.to_le_bytes());
            out.extend((data.len() as u64).to_le_bytes());
            data.extend(bytes);
            data.resize(data.len().next_multiple_of(32), 0);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(data);
        let name = if parts == 1 { "tiny.gguf".into() } else { format!("tiny-{:05}-of-{parts:05}.gguf", i + 1) };
        std::fs::write(dir.join(name), out).unwrap();
    }
    dir.join(if parts == 1 { "tiny.gguf".into() } else { format!("tiny-00001-of-{parts:05}.gguf") })
}

fn json(p: PathBuf) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

/// colibri's importer made the fixture.
#[test]
fn same_directory_as_colibri() {
    let d = edited("import", |_| ());
    let (source, out) = (original(&d.0, 1), d.0.join("out"));
    let mut last = (0, 0);
    import(&source, &out, |done, all| last = (done, all)).unwrap();
    assert!(std::fs::read(out.join("model.colibri.gguf")).unwrap() == std::fs::read(fixture().join("model.colibri.gguf")).unwrap());
    assert!(last.0 > 0 && last.0 <= last.1 && last.1 == 1_511_424);
    for name in ["gguf.json", "generation_config.json", "tokenizer_config.json"] {
        assert_eq!(json(out.join(name)), json(fixture().join(name)), "{name}");
    }
    let (mut got, mut want) = (json(out.join("config.json")), json(fixture().join("config.json")));
    got["colibri_gguf"]["source"] = "".into();
    want["colibri_gguf"]["source"] = "".into();
    assert_eq!(got, want);
    let (mut got, mut want) = (json(out.join("tokenizer.json")), json(fixture().join("tokenizer.json")));
    // colibri writes another splitting rule, which this engine replaces
    phoenix::text::Rules::Qwen2.set(&mut got);
    phoenix::text::Rules::Qwen2.set(&mut want);
    assert_eq!(got, want);
    assert!(!out.join("model.colibri.gguf.tmp").exists());
}

#[test]
fn a_model_in_parts() {
    let d = edited("import-parts", |_| ());
    let (source, out) = (original(&d.0, 3), d.0.join("out"));
    import(&source, &out, |_, _| ()).unwrap();
    let (got, want) =
        (std::fs::read(out.join("model.colibri.gguf")).unwrap(), std::fs::read(fixture().join("model.colibri.gguf")).unwrap());
    // the header names its source; the data does not
    assert!(got[got.len() - 1_490_944..] == want[want.len() - 1_490_944..]);
    let second = import(&d.0.join("tiny-00002-of-00003.gguf"), &out, |_, _| ()).unwrap_err().to_string();
    assert!(second.contains("tiny-00001-of-00003.gguf"), "{second}");
    std::fs::remove_file(d.0.join("tiny-00003-of-00003.gguf")).unwrap();
    assert!(import(&source, &d.0.join("other"), |_, _| ()).unwrap_err().to_string().contains("tiny-00003-of-00003.gguf"));
}

#[test]
fn what_is_not_a_model_leaves_none() {
    let d = edited("import-bad", |_| ());
    let source = original(&d.0, 1);
    let good = std::fs::read(&source).unwrap();
    let out = d.0.join("out");
    let attempt = |b: &[u8]| {
        std::fs::write(&source, b).unwrap();
        let e = import(&source, &out, |_, _| ()).unwrap_err().to_string();
        assert!(!out.join("gguf.json").exists() && !out.join("model.colibri.gguf.tmp").exists(), "{e}");
        e
    };
    for keep in [0, 10, 5000, good.len() - 5000] {
        attempt(&good[..keep]);
    }
    let mut other = good.clone();
    let at = after(&other, "general.architecture") + 12;
    other[at..at + 8].copy_from_slice(b"llama4xx");
    assert!(attempt(&other).contains("architecture llama4xx"));
    assert!(attempt(&std::fs::read(fixture().join("model.colibri.gguf")).unwrap()).contains("already packed"));
}
