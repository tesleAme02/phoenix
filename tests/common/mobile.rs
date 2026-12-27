//! The tiny model of tests/families/gemma4-mobile.py, made here number by number as it makes it there.
use super::{Edited, empty, family};
use serde_json::{Value, json};
use std::path::Path;

const LAYERS: usize = 4;
const D: usize = 256;
const FFN: usize = 320;
const VOCAB: usize = 512;

/// A tensor's name, type, shape and bytes.
pub type Tensor = (String, &'static str, Vec<usize>, Vec<u8>);

struct Maker {
    state: u64,
    tensors: Vec<Tensor>,
}

impl Maker {
    fn number(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.state >> 32) as u32
    }
    fn between(&mut self, lo: f64, hi: f64) -> [u8; 4] {
        ((lo + (hi - lo) * self.number() as f64 / (1u64 << 32) as f64) as f32).to_le_bytes()
    }
    fn raw(&mut self, name: String, dtype: &'static str, shape: [usize; 2]) {
        let bytes = (0..shape[0] * shape[1]).map(|_| (self.number() >> 24) as u8).collect();
        self.tensors.push((name, dtype, shape.into(), bytes));
    }
    fn floats(&mut self, name: String, shape: &[usize], lo: f64, hi: f64) {
        let bytes = (0..shape.iter().product()).flat_map(|_| self.between(lo, hi)).collect();
        self.tensors.push((name, "F32", shape.into(), bytes));
    }
    fn bf16(&mut self, name: String, shape: &[usize], lo: f64, hi: f64) {
        let bytes = (0..shape.iter().product()).flat_map(|_| self.between(lo, hi)[2..].to_vec()).collect();
        self.tensors.push((name, "BF16", shape.into(), bytes));
    }
    fn scalar(&mut self, name: String, v: f32) {
        self.tensors.push((name, "F32", Vec::new(), v.to_le_bytes().into()));
    }
    fn linear(&mut self, name: String, rows: usize, cols: usize, bits: usize, scale: f32) {
        self.raw(format!("{name}.weight"), if bits == 8 { "I8" } else { "U8" }, [rows, cols * bits / 8]);
        let size = if bits == 8 { 74.0 } else { 4.6 } * (cols as f64).sqrt();
        self.floats(format!("{name}.weight_scale"), &[rows, 1], 0.7 / size, 1.3 / size);
        self.scalar(format!("{name}.input_activation_scale"), scale);
        self.floats(format!("{name}.output_activation_scale"), &[], 0.02, 0.03);
    }
}

fn tensors() -> Vec<Tensor> {
    let mut m = Maker { state: 20_261_227, tensors: Vec::new() };
    let top = |s: &str| format!("model.language_model.{s}");
    m.raw(top("embed_tokens.embedding_quantized"), "U8", [VOCAB, D / 4]);
    m.floats(top("embed_tokens.embedding_scale"), &[VOCAB, 1], 0.04, 0.08);
    for (i, name) in ["weight", "weight_scale"].into_iter().enumerate() {
        let (_, dtype, shape, bytes) = m.tensors[i].clone();
        m.tensors.push((format!("lm_head.{name}"), dtype, shape, bytes));
    }
    m.scalar("lm_head.input_activation_scale".into(), 0.0);
    m.scalar("lm_head.output_activation_scale".into(), 0.0);
    m.raw(top("embed_tokens_per_layer.embedding_quantized"), "U8", [VOCAB, LAYERS * D / 4]);
    m.floats(top("embed_tokens_per_layer.embedding_scale"), &[VOCAB, LAYERS], 0.03, 0.1);
    m.bf16(top("per_layer_model_projection.weight"), &[LAYERS * D, D], -0.1, 0.1);
    m.bf16(top("per_layer_projection_norm.weight"), &[D], 0.9, 1.1);
    m.bf16(top("norm.weight"), &[D], -9.0, 9.0);
    m.bf16("model.vision_tower.std_scale".into(), &[3], 0.0, 1.0);
    for l in 0..LAYERS {
        let (n, hd) = (|s: &str| top(&format!("layers.{l}.{s}")), [16, 32][l % 2]);
        for norm in ["input", "post_attention", "pre_feedforward", "post_feedforward"] {
            m.bf16(n(&format!("{norm}_layernorm.weight")), &[D], 0.8, 1.2);
        }
        m.bf16(n("post_per_layer_input_norm.weight"), &[D], 0.8, 1.2);
        m.bf16(n("layer_scalar"), &[1], 0.5, 1.0);
        m.bf16(n("self_attn.q_norm.weight"), &[hd], 0.8, 1.2);
        if l < 2 {
            m.bf16(n("self_attn.k_norm.weight"), &[hd], 0.8, 1.2);
        }
        m.linear(n("self_attn.q_proj"), 2 * hd, D, 4, 0.022);
        m.linear(n("self_attn.k_proj"), hd, D, 4, 0.022);
        m.linear(n("self_attn.v_proj"), hd, D, 4, 0.022);
        m.linear(n("self_attn.o_proj"), D, 2 * hd, 4, 0.017);
        m.linear(n("mlp.gate_proj"), FFN, D, 4, 0.023);
        m.linear(n("mlp.up_proj"), FFN, D, 4, 0.023);
        m.linear(n("mlp.down_proj"), D, FFN, 4, 0.021);
        m.linear(n("per_layer_input_gate"), D, D, 8, 0.031);
        m.linear(n("per_layer_projection"), D, D, 8, 0.019);
    }
    m.tensors
}

/// Writes the model in `dir` as Hugging Face has it. `edit` may change its config and its tensors before.
pub fn write(dir: &Path, edit: impl FnOnce(&mut Value, &mut Vec<Tensor>)) {
    let mut tensors = tensors();
    let mut config = json!({
        "model_type": "gemma4",
        "quantization_config": {"quant_method": "gemma", "num_bits": 4},
        "text_config": {
            "model_type": "gemma4_text", "hidden_size": D, "intermediate_size": FFN, "num_hidden_layers": LAYERS,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "global_head_dim": 32, "sliding_window": 4,
            "num_kv_shared_layers": 2, "hidden_size_per_layer_input": D, "rms_norm_eps": 1e-6, "final_logit_softcapping": 30.0,
            "max_position_embeddings": 2048,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"},
            },
        },
    });
    edit(&mut config, &mut tensors);
    let (mut header, mut data) = (json!({}), Vec::new());
    for (name, dtype, shape, bytes) in tensors {
        header[name] = json!({"dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()]});
        data.extend(bytes);
    }
    let header = header.to_string();
    let file = [&(header.len() as u64).to_le_bytes(), header.as_bytes(), &data].concat();
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

    // the tokenizer of the tiny Gemma 4, as Google writes it: every added token special, and other rules
    let tiny = family("gemma4", &format!("tokens-{}", dir.file_name().unwrap().to_str().unwrap()));
    let read = |name: &str| -> Value { serde_json::from_slice(&std::fs::read(tiny.0.join(name)).unwrap()).unwrap() };
    let mut tokenizer = read("tokenizer.json");
    tokenizer["added_tokens"].as_array_mut().unwrap().iter_mut().for_each(|t| t["special"] = true.into());
    tokenizer["pre_tokenizer"] = json!({"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false});
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    std::fs::write(dir.join("generation_config.json"), json!({"eos_token_id": [1, 9, 12], "temperature": 1.0}).to_string()).unwrap();
    let names = json!({"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>", "eot_token": "<turn|>"});
    std::fs::write(dir.join("tokenizer_config.json"), names.to_string()).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}").unwrap();
}

/// The model, imported.
pub fn mobile(test: &str) -> Edited {
    let (from, to) = (empty(&format!("{test}-mobile-hf")), empty(&format!("{test}-mobile")));
    write(&from.0, |_, _| ());
    phoenix::import::import(&from.0, &to.0, |_, _| ()).unwrap();
    to
}
