//! Tokens and their bytes.

use crate::{Error, Result};
use serde_json::json;
use std::collections::HashSet;
use std::path::Path;
use tokenizers::models::bpe::BPE;
use tokenizers::{AddedToken, Tokenizer};

/// A tokenizer's file. The library makes its vocabulary four times over to read it in one go, which takes
/// 300 MB for a moment, and much of that does not go back to the system.
#[derive(serde::Deserialize)]
struct Whole {
    model: BPE,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    #[serde(flatten)]
    json: serde_json::Value,
}

pub struct Text {
    tokenizer: Tokenizer,
    /// Each token's bytes: a character may be split between two tokens, so they are not strings.
    pieces: Vec<Vec<u8>>,
    stops: Vec<u32>,
    /// Those that are not text, but say things about it.
    special: HashSet<u32>,
    /// What a prompt starts with, if the model wants it, as Gemma does.
    bos: Option<u32>,
}

impl Text {
    pub fn load(dir: &Path) -> Result<Text> {
        let path = dir.join("tokenizer.json");
        let bad = |e: String| Error::Format(format!("{}: {e}", path.display()));
        let Whole { model, added_tokens, mut json } = serde_json::from_slice(&std::fs::read(&path)?).map_err(|e| bad(e.to_string()))?;
        // colibri's import does not know the names that GGUFs give these rules and writes GPT-2's,
        // which gives other tokens; phoenix's writes the right one, which has a normalizer
        if json.get("normalizer").is_none_or(serde_json::Value::is_null) {
            let about: serde_json::Value =
                std::fs::read(dir.join("gguf.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
            let new = about["arch"].as_str().is_some_and(|a| a.starts_with("qwen35"));
            if new { Rules::Qwen35 } else { Rules::Qwen2 }.set(&mut json);
        }
        // SentencePiece's way, Gemma's: a space is ▁ and a byte that the vocabulary lacks <0xXX>
        let spm = model.byte_fallback;
        json["model"] = json!({"type": "BPE", "vocab": {}, "merges": []});
        let mut tokenizer: Tokenizer = serde_json::from_value(json).map_err(|e| bad(e.to_string()))?;
        // the added tokens after the model, which gives them their ids
        tokenizer.with_model(model).add_tokens(&added_tokens);
        let added = tokenizer.get_added_tokens_decoder();
        let bytes = byte_chars();
        let piece = |id: u32| match (added.get(&id), tokenizer.id_to_token(id)) {
            (Some(t), _) => t.content.as_bytes().to_vec(),
            (_, Some(t)) if spm => match t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')).filter(|h| h.len() == 2) {
                Some(hex) => u8::from_str_radix(hex, 16).map_or_else(|_| t.clone().into_bytes(), |b| vec![b]),
                None => t.replace('\u{2581}', " ").into_bytes(),
            },
            (_, Some(t)) => t.chars().filter_map(|c| bytes.iter().position(|&b| b == c)).map(|b| b as u8).collect(),
            _ => Vec::new(),
        };
        let last = tokenizer.get_vocab(true).into_values().max().unwrap_or(0);
        let pieces = (0..=last).map(piece).collect();
        let special = added.iter().filter(|t| t.1.special).map(|t| *t.0).collect();

        let path = dir.join("generation_config.json");
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path)?).map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
        let id = |v: &serde_json::Value| v.as_u64().and_then(|v| u32::try_from(v).ok());
        let stops = match &config["eos_token_id"] {
            serde_json::Value::Array(a) => a.iter().filter_map(id).collect(),
            v => id(v).into_iter().collect(),
        };
        // tokenizer_config.json, if it is there, says whether prompts start with a BOS
        let config: serde_json::Value =
            std::fs::read(dir.join("tokenizer_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let bos = config["bos_token"].as_str().filter(|_| config["add_bos_token"] == true).and_then(|t| tokenizer.token_to_id(t));
        Ok(Text { tokenizer, pieces, stops, special, bos })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let e = self.tokenizer.encode(text, false).map_err(|e| Error::Format(format!("tokenizer: {e}")))?;
        Ok(e.get_ids().to_vec())
    }
    /// A prompt's tokens: the text's, after a BOS if the model wants one and the text has none, as
    /// llama.cpp adds it.
    pub fn prompt(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = self.encode(text)?;
        if let Some(bos) = self.bos.filter(|b| ids.first() != Some(b)) {
            ids.insert(0, bos);
        }
        Ok(ids)
    }
    pub fn piece(&self, id: u32) -> &[u8] {
        self.pieces.get(id as usize).map_or(&[], Vec::as_slice)
    }
    pub fn stops(&self) -> &[u32] {
        &self.stops
    }
    pub fn is_special(&self, id: u32) -> bool {
        self.special.contains(&id)
    }
}

/// How a family splits text before merging.
#[derive(Clone, Copy)]
pub enum Rules {
    /// Qwen2, 2.5 and 3
    Qwen2,
    /// Qwen3.5 and 3.6: marks go with their letters
    Qwen35,
    /// Gemma 4: spaces become ▁, the text is split only where lines end, as llama.cpp splits it, and
    /// what the vocabulary lacks is bytes
    Gemma4,
}

impl Rules {
    pub fn set(self, tokenizer: &mut serde_json::Value) {
        let (letters, not) = match self {
            Rules::Qwen2 => (r"\p{L}", r"\p{L}"),
            Rules::Qwen35 => (r"[\p{L}\p{M}]", r"\p{L}\p{M}"),
            Rules::Gemma4 => {
                let space = |from: &str, to: &str| json!({"type": "Replace", "pattern": {"String": from}, "content": to});
                tokenizer["normalizer"] = space(" ", "\u{2581}");
                tokenizer["pre_tokenizer"] = json!({"type": "Split", "pattern": {"Regex": "\n+"}, "behavior": "Isolated", "invert": false});
                tokenizer["decoder"] =
                    json!({"type": "Sequence", "decoders": [space("\u{2581}", " "), {"type": "ByteFallback"}, {"type": "Fuse"}]});
                tokenizer["model"]["byte_fallback"] = true.into();
                return;
            }
        };
        let rule = format!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{{L}}\p{{N}}]?{letters}+|\p{{N}}| ?[^\s{not}\p{{N}}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        );
        let bytes = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false});
        let split = json!({"type": "Split", "pattern": {"Regex": rule}, "behavior": "Isolated", "invert": false});
        tokenizer["normalizer"] = json!({"type": "NFC"});
        tokenizer["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [split, bytes]});
    }
}

/// The character GPT-2's vocabularies write each byte as.
fn byte_chars() -> Vec<char> {
    let printable = |b: u32| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut next = 0x100;
    (0..256u32)
        .map(|b| {
            let c = if printable(b) {
                b
            } else {
                next += 1;
                next - 1
            };
            char::from_u32(c).expect("below the surrogates")
        })
        .collect()
}
