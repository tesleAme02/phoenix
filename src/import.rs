//! Makes a model's directory from its GGUF: the tokenizer and the settings as the files that
//! Hugging Face uses, and the weights with every expert in one piece, aligned to be read at once.
//! It is the directory that `coli import --mode copy` makes.

mod mobile;

use crate::gguf::{ALIGN, Arch, Config, Gguf, Raw, Value, config, kind, wanted};
use crate::text::{Rules, Text};
use crate::{Error, Result, sys};
use serde_json::{Value as Json, json};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const PACKED: &str = "model.colibri.gguf";
const PARTS: [&str; 3] = ["gate", "up", "down"];

struct Tensor {
    dims: Vec<u64>,
    ty: u32,
    part: usize,
    /// In its file.
    offset: u64,
    bytes: u64,
}

fn bad(m: impl Into<String>) -> Error {
    Error::Format(m.into())
}

/// The file, or every part of a NAME-00001-of-000NN.gguf in order.
fn files(path: &Path) -> Result<Vec<PathBuf>> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let split = name.strip_suffix(".gguf").and_then(|n| {
        let (rest, of) = n.rsplit_once("-of-")?;
        let (stem, first) = rest.rsplit_once('-')?;
        let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
        (digits(first) && digits(of)).then_some((stem, first, of))
    });
    let Some((stem, first, of)) = split else { return Ok(vec![path.into()]) };
    if first != "00001" {
        return Err(bad(format!("{name} is one part of a model: import its first, {stem}-00001-of-{of}.gguf")));
    }
    let n: usize = of.parse().map_err(|_| bad(name))?;
    Ok((1..=n).map(|i| path.with_file_name(format!("{stem}-{i:05}-of-{of}.gguf"))).collect())
}

/// Writes `dir`, from a GGUF or from a folder that `mobile` takes. `progress` gets the bytes written and how
/// many there will be.
pub fn import(source: &Path, dir: &Path, progress: impl FnMut(u64, u64)) -> Result<()> {
    if source.is_dir() {
        return mobile::import(source, dir, progress);
    }
    let paths = files(source)?;
    let raws = paths.iter().map(|p| Raw::read(p, |key| key.starts_with("tokenizer.") || wanted(key))).collect::<Result<Vec<_>>>()?;
    let head = &raws[0];
    let arch = Arch::from_name(head.str("general.architecture").ok_or_else(|| bad(format!("{}: no architecture", source.display())))?)?;
    if head.kv.contains_key("colibri.layout") {
        return Err(bad(format!("{}: is already packed: import the original GGUF", source.display())));
    }
    let mut tensors = Vec::new();
    for (part, raw) in raws.iter().enumerate() {
        for t in &raw.infos {
            let over = || bad(format!("{}: its data is outside the file", t.name));
            let (cols, rows) = t.dims.split_first().ok_or_else(over)?;
            let row = usize::try_from(*cols)
                .ok()
                .and_then(|c| kind(&t.name, t.ty as u64).map(|k| k.row_bytes(c)).transpose())
                .ok_or_else(over)??;
            let bytes = rows.iter().try_fold(row as u64, |n, d| n.checked_mul(*d)).ok_or_else(over)?;
            let offset = raw.data.checked_add(t.offset).filter(|o| o.checked_add(bytes).is_some_and(|e| e <= raw.size)).ok_or_else(over)?;
            tensors.push((t.name.clone(), Tensor { dims: t.dims.clone(), ty: t.ty, part, offset, bytes }));
        }
    }
    let c = config(arch, &head.kv)?;
    let mut from = paths.iter().map(|p| Ok(BufReader::with_capacity(1 << 20, File::open(p)?))).collect::<Result<Vec<_>>>()?;
    let mut kv = vec![0; (head.kv_end - 24) as usize];
    from[0].seek(SeekFrom::Start(24))?;
    from[0].read_exact(&mut kv)?;
    let plan = plan(kv, &paths[0].file_name().unwrap_or_default().to_string_lossy(), head, &c, tensors)?;
    let (tokenizer, tokenizer_config, generation) = tokenizer(head)?;
    let files = [config_json(head, &c, &plan, source)?, tokenizer, tokenizer_config, generation];
    let copy = |t: &Tensor, skip: u64, bytes: u64, out: &mut BufWriter<File>| {
        let f = &mut from[t.part];
        f.seek(SeekFrom::Start(t.offset + skip))?;
        if std::io::copy(&mut f.take(bytes), out)? != bytes {
            return Err(bad("the GGUF is cut short"));
        }
        Ok(())
    };
    finish(dir, arch, &plan, files, copy, progress)
}

/// Writes the model as `plan` says, with `copy` giving so many bytes of a tensor from so many after its
/// start, and its `files`: config.json, and the tokenizer's three.
fn finish(
    dir: &Path,
    arch: Arch,
    plan: &Plan,
    [config, tokenizer, tokenizer_config, generation]: [Json; 4],
    copy: impl FnMut(&Tensor, u64, u64, &mut BufWriter<File>) -> Result<()>,
    progress: impl FnMut(u64, u64),
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    if let Some(free) = sys::free_space(dir).filter(|&f| f < plan.size + (64 << 20)) {
        let gb = |b: u64| b as f64 / 1e9;
        return Err(Error::Io(std::io::Error::other(format!(
            "{}: the model needs {:.1} GB and the disk has {:.1} free",
            dir.display(),
            gb(plan.size),
            gb(free)
        ))));
    }
    let part = dir.join(format!("{PACKED}.tmp"));
    if let Err(e) = write(plan, &part, copy, progress) {
        let _ = std::fs::remove_file(&part);
        return Err(e);
    }
    // a directory without gguf.json is not a model: it goes last, once the rest is whole
    let manifest = dir.join("gguf.json");
    let _ = std::fs::remove_file(&manifest);
    std::fs::rename(&part, dir.join(PACKED))?;
    for (name, json) in [
        ("config.json", config),
        ("tokenizer.json", tokenizer),
        ("tokenizer_config.json", tokenizer_config),
        ("generation_config.json", generation),
    ] {
        std::fs::write(dir.join(name), json.to_string())?;
    }
    let about = json!({"format": "colibri-gguf-v1", "gguf": PACKED, "mode": "copy", "arch": arch.name(), "parts": 1, "size": plan.size});
    std::fs::write(&manifest, about.to_string())?;
    if let Err(e) = Gguf::open(dir).and_then(|_| Text::load(dir)) {
        // it would fail at every start
        let _ = std::fs::remove_file(&manifest);
        return Err(e);
    }
    Ok(())
}

struct Layer {
    /// gate, up, down
    parts: [Tensor; 3],
    stride: u64,
    offset: u64,
}

struct Plan {
    header: Vec<u8>,
    /// With their places in the new file's data.
    dense: Vec<(String, Tensor, u64)>,
    layers: Vec<Layer>,
    experts: u64,
    size: u64,
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

/// Decides where everything goes, and writes the header that says it, after `kv`, the metadata that `head`
/// was read from.
fn plan(mut kv: Vec<u8>, source: &str, head: &Raw, c: &Config, tensors: Vec<(String, Tensor)>) -> Result<Plan> {
    let experts = c.experts as u64;
    let mut found: Vec<[Option<Tensor>; 3]> = (0..c.layers).map(|_| [None, None, None]).collect();
    let mut dense = Vec::new();
    for (name, t) in tensors {
        let place = name.strip_prefix("blk.").and_then(|s| s.strip_suffix("_exps.weight")).and_then(|s| {
            let (l, part) = s.split_once(".ffn_")?;
            Some((l.parse::<usize>().ok()?, PARTS.iter().position(|p| *p == part)?))
        });
        match place {
            Some((l, p)) if l < found.len() && t.dims.len() == 3 && t.dims[2] == experts => found[l][p] = Some(t),
            // those of a layer that only guesses tokens are left as they are
            Some((l, _)) if l < found.len() => return Err(bad(format!("{name}: disagrees with the model's layers or experts"))),
            _ => dense.push((name, t, 0)),
        }
    }
    let mut at = 0u64;
    for (_, t, offset) in &mut dense {
        *offset = at.next_multiple_of(ALIGN);
        at = *offset + t.bytes;
    }
    let mut layers = Vec::new();
    for (l, [gate, up, down]) in found.into_iter().enumerate().filter(|_| experts > 0) {
        let (Some(gate), Some(up), Some(down)) = (gate, up, down) else { return Err(bad(format!("layer {l}: its experts are missing"))) };
        let parts = [gate, up, down];
        let stride = parts.iter().map(|t| t.bytes / experts).sum::<u64>().next_multiple_of(ALIGN);
        let offset = at.next_multiple_of(ALIGN);
        at = offset + stride * experts;
        layers.push(Layer { parts, stride, offset });
    }

    let text = |out: &mut Vec<u8>, key: &str, v: &str| {
        string(out, key);
        out.extend(8u32.to_le_bytes());
        string(out, v);
    };
    let ints = |out: &mut Vec<u8>, key: &str, wide: bool, v: Vec<u64>| {
        string(out, key);
        out.extend(9u32.to_le_bytes());
        out.extend(if wide { 10u32 } else { 4 }.to_le_bytes());
        out.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|x| out.extend(&x.to_le_bytes()[..if wide { 8 } else { 4 }]));
    };
    let all = |f: fn(&Tensor, u64) -> Vec<u64>| layers.iter().flat_map(|l| &l.parts).flat_map(|t| f(t, experts)).collect::<Vec<_>>();
    let extra = &mut kv;
    text(extra, "colibri.layout", "expert-packed-v1");
    text(extra, "colibri.source", source);
    // zeros for a model without experts
    let whole = |mut v: Vec<u64>, each: usize| {
        v.resize(each * c.layers, 0);
        v
    };
    ints(extra, "colibri.expert_types", false, whole(all(|t, _| vec![t.ty as u64]), 3));
    ints(extra, "colibri.expert_bytes", true, whole(all(|t, n| vec![t.bytes / n]), 3));
    ints(extra, "colibri.expert_stride", true, whole(layers.iter().map(|l| l.stride).collect(), 1));
    ints(extra, "colibri.expert_dims", true, whole(all(|t, _| t.dims[..2].to_vec()), 6));

    let mut infos = Vec::new();
    let mut info = |name: &str, dims: &[u64], ty: u32, offset: u64| {
        string(&mut infos, name);
        infos.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| infos.extend(d.to_le_bytes()));
        infos.extend(ty.to_le_bytes());
        infos.extend(offset.to_le_bytes());
    };
    dense.iter().for_each(|(name, t, offset)| info(name, &t.dims, t.ty, *offset));
    for (l, layer) in layers.iter().enumerate() {
        info(&format!("blk.{l}.ffn_exps_colibri"), &[layer.stride, experts], 24, layer.offset);
    }
    // filled up so that the data, and with it every expert, starts at a whole page of the file
    let pad = "colibri.pad";
    let so_far = 24 + kv.len() + 8 + pad.len() + 4 + 8 + infos.len();
    text(&mut kv, pad, &" ".repeat(so_far.next_multiple_of(ALIGN as usize) - so_far));

    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend(((dense.len() + layers.len()) as u64).to_le_bytes());
    header.extend((head.kv_count + 7).to_le_bytes());
    header.extend(kv);
    header.extend(infos);
    let size = header.len() as u64 + at;
    Ok(Plan { header, dense, layers, experts, size })
}

fn write(
    plan: &Plan,
    to: &Path,
    mut from: impl FnMut(&Tensor, u64, u64, &mut BufWriter<File>) -> Result<()>,
    mut progress: impl FnMut(u64, u64),
) -> Result<()> {
    let mut out = BufWriter::with_capacity(1 << 20, File::create(to)?);
    out.write_all(&plan.header)?;
    let (start, mut at) = (plan.header.len() as u64, plan.header.len() as u64);
    // in the order of the file, so the gaps are the only thing to fill
    let mut copy = |t: &Tensor, skip: u64, bytes: u64, place: u64| -> Result<()> {
        std::io::copy(&mut std::io::repeat(0).take(start + place - at), &mut out)?;
        from(t, skip, bytes, &mut out)?;
        at = start + place + bytes;
        progress(at, plan.size);
        Ok(())
    };
    for (_, t, place) in &plan.dense {
        copy(t, 0, t.bytes, *place)?;
    }
    for l in &plan.layers {
        for e in 0..plan.experts {
            let mut place = l.offset + e * l.stride;
            for t in &l.parts {
                let bytes = t.bytes / plan.experts;
                copy(t, e * bytes, bytes, place)?;
                place += bytes;
            }
        }
    }
    let file = out.into_inner().map_err(|e| e.into_error())?;
    file.set_len(plan.size)?;
    file.sync_all()?;
    Ok(())
}

/// config.json: what other programs, colibri's among them, read of a model.
fn config_json(head: &Raw, c: &Config, plan: &Plan, source: &Path) -> Result<Json> {
    let find = |name: &str| plan.dense.iter().find(|t| t.0 == name);
    let vocab = find("token_embd.weight").and_then(|t| t.1.dims.get(1)).ok_or_else(|| bad("GGUF: no token_embd.weight"))?;
    let mut about = json!({"arch": c.arch.name(), "mode": "copy", "source": source.display().to_string()});
    let named = |k: &str| head.str(&format!("general.{k}")).filter(|v| !v.trim().is_empty());
    let parts: Vec<&str> = ["basename", "size_label"].into_iter().filter_map(named).collect();
    let name = named("name").map_or(parts.join("-"), str::to_string);
    if !name.is_empty() {
        about["name"] = name.trim().into();
        if let Some(size) = named("size_label") {
            about["size"] = size.into();
        }
    }
    let kind = |l: usize| match &c.gemma {
        Some(g) if g.local[l] => "sliding_attention",
        _ if c.attends(l) => "full_attention",
        _ => "linear_attention",
    };
    let (model_type, class) = match c.arch {
        Arch::Qwen3Moe => ("qwen3_moe", "Qwen3MoeForCausalLM"),
        Arch::Qwen3 => ("qwen3", "Qwen3ForCausalLM"),
        Arch::Qwen35Moe => ("qwen3_5_moe_text", "Qwen3_5MoeForCausalLM"),
        Arch::Qwen35 => ("qwen3_5_text", "Qwen3_5ForCausalLM"),
        Arch::Gemma4 => ("gemma4_text", "Gemma4ForCausalLM"),
    };
    let mut config = json!({
        "model_type": model_type,
        "architectures": [class],
        "hidden_size": c.hidden,
        "num_hidden_layers": c.layers,
        "num_attention_heads": c.heads,
        "num_key_value_heads": c.kv_heads,
        "head_dim": c.head_dim,
        "vocab_size": vocab,
        "rms_norm_eps": c.eps as f64,
        "max_position_embeddings": c.context,
        "layer_types": (0..c.layers).map(kind).collect::<Vec<_>>(),
        "tie_word_embeddings": find("output.weight").is_none(),
        "hidden_act": if c.gemma.is_some() { "gelu_pytorch_tanh" } else { "silu" },
        "colibri_gguf": about,
    });
    let mut more = |v: Json| config.as_object_mut().zip(v.as_object()).into_iter().for_each(|(c, v)| c.extend(v.clone()));
    if c.experts > 0 {
        more(json!({"num_experts": c.experts, "num_experts_per_tok": c.top_k, "moe_intermediate_size": c.inter}));
    }
    let dense = head.int(&format!("{}.feed_forward_length", c.arch.name())).unwrap_or(c.inter as u64);
    match &c.delta {
        None => more(json!({"intermediate_size": dense, "rope_theta": c.theta as f64})),
        Some(d) => {
            let part = c.rotary as f64 / c.head_dim as f64;
            let width = if c.experts > 0 { "shared_expert_intermediate_size" } else { "intermediate_size" };
            more(json!({
                width: c.shared,
                "partial_rotary_factor": part,
                "rope_parameters": {"rope_type": "default", "rope_theta": c.theta as f64, "partial_rotary_factor": part},
                "linear_conv_kernel_dim": d.conv,
                "linear_key_head_dim": d.key_dim,
                "linear_value_head_dim": d.value_dim,
                "linear_num_key_heads": d.key_heads,
                "linear_num_value_heads": d.value_heads,
                "full_attention_interval": c.attention_every,
            }));
        }
    }
    if c.arch == Arch::Qwen3Moe {
        more(json!({"norm_topk_prob": true}));
    }
    Ok(config)
}

/// tokenizer.json, tokenizer_config.json and generation_config.json.
fn tokenizer(head: &Raw) -> Result<(Json, Json, Json)> {
    let key = |k: &str| format!("tokenizer.ggml.{k}");
    let rules = match (head.str(&key("model")), head.str(&key("pre"))) {
        (Some("gpt2"), Some("qwen2")) => Rules::Qwen2,
        (Some("gpt2"), Some("qwen35")) => Rules::Qwen35,
        (Some("gemma4"), _) => Rules::Gemma4,
        (m, p) => {
            let (m, p) = (m.unwrap_or("none"), p.unwrap_or("none"));
            return Err(Error::Unsupported(format!("tokenizer {m}/{p}: only Qwen's and Gemma 4's are supported")));
        }
    };
    let (Some(Value::Strs(tokens)), Some(Value::Strs(merges))) = (head.kv.get(&key("tokens")), head.kv.get(&key("merges"))) else {
        return Err(bad("GGUF: no tokenizer"));
    };
    let types = match head.kv.get(&key("token_type")) {
        Some(Value::Ints(t)) => &t[..],
        _ => &[],
    };
    let id = |k: &str| head.int(&key(&format!("{k}_token_id")));
    let name = |k: &str| id(k).and_then(|i| tokens.get(i as usize));
    let mut ends: Vec<u64> = ["eos", "eot", "eom"].into_iter().filter_map(id).collect();
    if let Some(Value::Ints(more)) = head.kv.get(&key("eog_token_ids")) {
        ends.extend(more);
    }
    // as llama.cpp finds them, Gemma 4's among them: the end of a turn, and a call waiting for its answer
    let texts = ["<|endoftext|>", "<|im_end|>", "<eos>", "<turn|>", "<|tool_response>"];
    ends.extend(texts.iter().filter_map(|t| tokens.iter().position(|x| x == t)).map(|i| i as u64));
    let mut once = Vec::new();
    ends.into_iter().for_each(|e| {
        if !once.contains(&e) {
            once.push(e)
        }
    });
    // 3 is a control token and 4 one that users added: neither comes from merging, nor do those that
    // end a turn, which llama.cpp makes control tokens whatever the GGUF says
    let is_added = |i: usize| matches!(types.get(i), Some(3 | 4)) || once.contains(&(i as u64));
    let tail = (0..tokens.len()).rev().take_while(|&i| is_added(i)).last().unwrap_or(tokens.len());
    let (mut vocab, mut added) = (serde_json::Map::new(), Vec::new());
    for (i, t) in tokens.iter().enumerate() {
        if is_added(i) {
            let special = types.get(i) != Some(&4);
            added.push(json!({"id": i, "content": t, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": special}));
        }
        if !is_added(i) || i < tail {
            vocab.insert(t.clone(), i.into());
        }
    }
    let mut tokenizer = json!({
        "version": "1.0",
        "added_tokens": added,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null, "end_of_word_suffix": null,
                  "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": merges},
    });
    rules.set(&mut tokenizer);

    let bos = matches!(head.kv.get(&key("add_bos_token")), Some(Value::Bool(true)));
    let config = json!({"chat_template": head.str("tokenizer.chat_template"), "bos_token": name("bos"), "eos_token": name("eos"),
                        "pad_token": name("padding"), "add_bos_token": bos});
    Ok((tokenizer, config, json!({"eos_token_id": once, "bos_token_id": id("bos"), "pad_token_id": id("padding")})))
}
