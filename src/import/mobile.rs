//! Gemma 4 from a folder of Hugging Face's, as Google's mobile checkpoints have it
//! (gemma-4-E4B-it-qat-mobile-transformers): trained for whole weights of 4 bits, 8 in a few and 2 in its
//! two vocabularies, with a scale for each row, and for products whose inputs and outputs are rounded to
//! 8 bits with scales of their own, as transformers' integrations/gemma_quant.py computes them.

use super::{Tensor, bad, config_json, finish, plan, string};
use crate::formats::Kind;
use crate::gguf::{Arch, Raw, config};
use crate::kernels as k;
use crate::safetensors::Tensors;
use crate::text::Rules;
use crate::{Error, Result};
use serde_json::{Value as Json, json};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

const TOP: &str = "model.language_model.";
/// A layer's tensors, by the names that GGUFs give them and by the checkpoint's.
const LAYER: [(&str, &str); 17] = [
    ("attn_norm", "input_layernorm"),
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_q_norm", "self_attn.q_norm"),
    ("attn_k_norm", "self_attn.k_norm"),
    ("attn_output", "self_attn.o_proj"),
    ("post_attention_norm", "post_attention_layernorm"),
    ("ffn_norm", "pre_feedforward_layernorm"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
    ("post_ffw_norm", "post_feedforward_layernorm"),
    ("inp_gate", "per_layer_input_gate"),
    ("proj", "per_layer_projection"),
    ("post_norm", "post_per_layer_input_norm"),
    ("layer_output_scale", "layer_scalar"),
];
/// The added tokens that the model writes for the program to see: Google calls them special too.
const SHOWN: [&str; 7] = ["<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>", "<|channel>", "<channel|>"];

/// What a tensor of the new file is made of.
struct Piece {
    from: String,
    kind: Kind,
    shape: [usize; 2],
}

pub(super) fn import(source: &Path, dir: &Path, progress: impl FnMut(u64, u64)) -> Result<()> {
    // it has files of the same names as those to write
    if dir.canonicalize().is_ok_and(|d| source.canonicalize().is_ok_and(|s| s == d)) {
        return Err(bad(format!("{}: say another directory for the model to go to", source.display())));
    }
    let read = |name: &str| {
        let path = source.join(name);
        std::fs::read(&path).map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))
    };
    let json = |name: &str| -> Result<Json> {
        serde_json::from_slice(&read(name)?).map_err(|e| bad(format!("{}: {e}", source.join(name).display())))
    };
    let about = json("config.json")?;
    if about["quantization_config"]["quant_method"] != "gemma" || about["text_config"]["model_type"] != "gemma4_text" {
        let what = "phoenix takes from a folder Gemma 4 as Google's mobile checkpoints have it; of any other model, import its GGUF";
        return Err(Error::Unsupported(format!("{}: {what}", source.display())));
    }
    let (count, kv) = metadata(&about["text_config"]);
    let head = [&b"GGUF"[..], &3u32.to_le_bytes(), &0u64.to_le_bytes(), &count.to_le_bytes(), &kv].concat();
    let head = Raw::parse(&head[..], head.len() as u64, source, |_| true)?;
    let c = config(Arch::Gemma4, &head.kv)?;
    let g = c.gemma.as_ref().expect("a Gemma");

    let t = Tensors::open(source.join("model.safetensors"))?;
    let (mut tensors, mut pieces) = (Vec::new(), Vec::new());
    let mut add = |to: String, from: String, kind: Kind, shape: [usize; 2]| -> Result<()> {
        let [rows, cols] = shape;
        let row = kind.row_bytes(cols).filter(|_| !kind.is_whole() || rows % 8 == 0);
        let row = row.ok_or_else(|| Error::Unsupported(format!("{from}: {rows} rows of {cols} values")))?;
        let dims = vec![cols as u64, rows as u64];
        tensors.push((to, Tensor { dims, ty: kind.id(), part: pieces.len(), offset: 0, bytes: (rows * row) as u64 }));
        pieces.push(Piece { from, kind, shape });
        Ok(())
    };
    for (to, from) in [("token_embd.weight", "embed_tokens"), ("per_layer_token_embd.weight", "embed_tokens_per_layer")] {
        let from = format!("{TOP}{from}");
        let [rows, bytes] = t.shape(&format!("{from}.embedding_quantized"))?;
        add(to.into(), from, Kind::Q2F, [rows, 4 * bytes])?;
    }
    let floats = [
        ("per_layer_model_proj.weight", "per_layer_model_projection.weight"),
        ("per_layer_proj_norm.weight", "per_layer_projection_norm.weight"),
        ("output_norm.weight", "norm.weight"),
    ];
    for (to, from) in floats {
        let from = format!("{TOP}{from}");
        let shape = t.shape(&from)?;
        add(to.into(), from, Kind::Bf16, shape)?;
    }
    add("rope_freqs.weight".into(), String::new(), Kind::F32, [1, c.head_dim / 2])?;
    for l in 0..c.layers {
        for (to, from) in LAYER {
            // the last layers use the keys and values of others: theirs are never read
            if l >= g.own_kv && matches!(to, "attn_k" | "attn_v" | "attn_k_norm") {
                continue;
            }
            let from = format!("{TOP}layers.{l}.{from}{}", if to == "layer_output_scale" { "" } else { ".weight" });
            let ([rows, width], ty) = (t.shape(&from)?, &t.header[&from]["dtype"]);
            let cols = match to {
                "attn_output" => c.heads * c.head_dim_of(l),
                "ffn_down" => c.shared,
                "proj" => g.per_layer,
                _ => c.hidden,
            };
            let (kind, cols) = match ty.as_str() {
                Some("BF16") => (Kind::Bf16, width),
                Some("U8") if 2 * width == cols => (Kind::W4a8, cols),
                Some("I8") if width == cols => (Kind::W8a8, cols),
                _ => return Err(Error::Unsupported(format!("{from}: {rows} x {width} of {ty}, for {cols} values"))),
            };
            add(format!("blk.{l}.{to}.weight"), from, kind, [rows, cols])?;
        }
    }
    tied(&t, &format!("{TOP}embed_tokens"))?;
    let plan = plan(kv, &source.file_name().unwrap_or_default().to_string_lossy(), &head, &c, tensors)?;

    let mut tokenizer = json("tokenizer.json")?;
    for t in tokenizer["added_tokens"].as_array_mut().into_iter().flatten() {
        t["special"] = (!SHOWN.iter().any(|s| t["content"] == *s)).into();
    }
    Rules::Gemma4.set(&mut tokenizer);
    let names = json("tokenizer_config.json")?;
    let template = String::from_utf8_lossy(&read("chat_template.jinja")?).into_owned();
    let tokenizer_config = json!({"chat_template": template, "bos_token": names["bos_token"], "eos_token": names["eot_token"],
                                  "pad_token": names["pad_token"], "add_bos_token": true});
    let files = [config_json(&head, &c, &plan, source)?, tokenizer, tokenizer_config, json("generation_config.json")?];
    // how much of a global head turns with the position: the first pairs, and the others next to nothing
    let turning = about["text_config"]["rope_parameters"]["full_attention"]["partial_rotary_factor"].as_f64().unwrap_or(1.0);
    let turning = (c.head_dim as f64 * turning / 2.0) as usize;
    let copy = |to: &Tensor, _: u64, _: u64, out: &mut BufWriter<File>| {
        let p = &pieces[to.part];
        match p.kind {
            Kind::F32 => Ok((0..p.shape[1]).try_for_each(|i| out.write_all(&if i < turning { 1f32 } else { 1e30 }.to_le_bytes()))?),
            Kind::Bf16 => t.bytes(&p.from, ("BF16", 2), p.shape, |_, b| Ok(out.write_all(b)?)),
            Kind::Q2F => vocabulary(&t, p, out),
            _ => matrix(&t, p, out),
        }
    };
    finish(dir, Arch::Gemma4, &plan, files, copy, progress)
}

/// What a GGUF's metadata says of a Gemma 4, from what its config.json does: how many things, and them.
fn metadata(c: &Json) -> (u64, Vec<u8>) {
    let (mut kv, mut count) = (Vec::new(), 0);
    let mut put = |key: &str, ty: u32, v: &[u8]| {
        string(&mut kv, key);
        kv.extend(ty.to_le_bytes());
        kv.extend(v);
        count += 1;
    };
    put("general.architecture", 8, &[&6u64.to_le_bytes()[..], b"gemma4"].concat());
    let ints = [
        ("block_count", "num_hidden_layers"),
        ("context_length", "max_position_embeddings"),
        ("embedding_length", "hidden_size"),
        ("feed_forward_length", "intermediate_size"),
        ("attention.head_count", "num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads"),
        ("attention.key_length", "global_head_dim"),
        ("attention.value_length", "global_head_dim"),
        ("attention.key_length_swa", "head_dim"),
        ("attention.value_length_swa", "head_dim"),
        ("attention.sliding_window", "sliding_window"),
        ("attention.shared_kv_layers", "num_kv_shared_layers"),
        ("embedding_length_per_layer_input", "hidden_size_per_layer_input"),
    ];
    for (key, name) in ints {
        if let Some(v) = c[name].as_u64() {
            put(&format!("gemma4.{key}"), 10, &v.to_le_bytes());
        }
    }
    let turns = &c["rope_parameters"];
    let floats = [
        ("rope.freq_base", &turns["full_attention"]["rope_theta"]),
        ("rope.freq_base_swa", &turns["sliding_attention"]["rope_theta"]),
        ("attention.layer_norm_rms_epsilon", &c["rms_norm_eps"]),
        ("final_logit_softcapping", &c["final_logit_softcapping"]),
    ];
    for (key, v) in floats {
        if let Some(v) = v.as_f64() {
            put(&format!("gemma4.{key}"), 12, &v.to_le_bytes());
        }
    }
    if let Some(kinds) = c["layer_types"].as_array() {
        let local: Vec<u8> = kinds.iter().map(|k| (k == "sliding_attention") as u8).collect();
        let array = [&7u32.to_le_bytes()[..], &(local.len() as u64).to_le_bytes(), &local].concat();
        put("gemma4.attention.sliding_window_pattern", 9, &array);
    }
    (count, kv)
}

/// The scores have to come from the vocabulary's own weights, rounded nowhere, as in every such model so
/// far: they are kept once.
fn tied(t: &Tensors, embed: &str) -> Result<()> {
    let own = || Error::Unsupported("lm_head: a Gemma 4 whose output is not its vocabulary's weights".into());
    let shape = t.shape(&format!("{embed}.embedding_quantized"))?;
    if t.shape("lm_head.weight")? != shape {
        return Err(own());
    }
    let scales = [("lm_head.weight_scale".into(), [shape[0], 1]), (format!("{embed}.embedding_scale"), [shape[0], 1])];
    let [a, b] = scales.map(|(name, shape)| t.floats(&name, shape));
    let rounded = ["input", "output"].map(|s| t.floats(&format!("lm_head.{s}_activation_scale"), [1, 1]));
    if a? != b? || rounded.into_iter().any(|s| s.is_ok_and(|s| s[0] != 0.0)) {
        return Err(own());
    }
    let mut rows = Vec::new();
    t.bytes("lm_head.weight", ("U8", 1), shape, |_, b| {
        rows.extend_from_slice(b);
        Ok(())
    })?;
    t.bytes(&format!("{embed}.embedding_quantized"), ("U8", 1), shape, |r, b| {
        if rows[r * shape[1]..][..shape[1]] == *b { Ok(()) } else { Err(own()) }
    })
}

/// A vocabulary: whole numbers of 2 bits, with a scale for each row or for each layer's part of it.
fn vocabulary(t: &Tensors, p: &Piece, out: &mut impl Write) -> Result<()> {
    let ([rows, cols], name) = (p.shape, format!("{}.embedding_scale", p.from));
    let [_, parts] = t.shape(&name)?;
    if cols % (256 * parts) != 0 {
        return Err(Error::Unsupported(format!("{name}: {parts} scales for {cols} values")));
    }
    let scales = t.floats(&name, [rows, parts])?;
    let (mut codes, mut block) = (Vec::with_capacity(cols), [0; 68]);
    t.bytes(&format!("{}.embedding_quantized", p.from), ("U8", 1), [rows, cols / 4], |r, b| {
        codes.clear();
        codes.extend(b.iter().flat_map(|b| [0, 2, 4, 6].map(|k| (b >> k & 3) as i8 - 2)));
        for (i, codes) in codes.chunks_exact(256).enumerate() {
            k::two_bits(codes, scales[r * parts + i * 256 * parts / cols], &mut block);
            out.write_all(&block)?;
        }
        Ok(())
    })
}

/// A matrix of whole numbers of 4 or 8 bits, eight rows together.
fn matrix(t: &Tensors, p: &Piece, out: &mut impl Write) -> Result<()> {
    let ([rows, cols], name) = (p.shape, p.from.strip_suffix(".weight").unwrap_or(&p.from));
    let scale = |of: &str| t.floats(&format!("{name}.{of}_activation_scale"), [1, 1]).map(|s| s[0]);
    let (input, output) = (scale("input")?, scale("output")?);
    if !(input > 0.0 && output > 0.0) {
        return Err(Error::Unsupported(format!("{name}: products that are not rounded")));
    }
    let scales = t.floats(&format!("{name}.weight_scale"), [rows, 1])?;
    let row = p.kind.row_bytes(cols).expect("whole blocks");
    let (mut codes, mut eight) = (Vec::with_capacity(8 * cols), vec![0; 8 * row]);
    let four = p.kind == Kind::W4a8;
    let (ty, width) = if four { ("U8", cols / 2) } else { ("I8", cols) };
    t.bytes(&p.from, (ty, 1), [rows, width], |r, b| {
        match four {
            true => codes.extend(b.iter().flat_map(|b| [(b & 15) as i8 - 8, (b >> 4) as i8 - 8])),
            false => codes.extend(b.iter().map(|&b| b as i8)),
        }
        if r % 8 == 7 {
            k::eight_whole(p.kind, &codes, scales[r - 7..=r].try_into().expect("8 of them"), input, output, &mut eight);
            codes.clear();
            out.write_all(&eight)?;
        }
        Ok(())
    })
}
