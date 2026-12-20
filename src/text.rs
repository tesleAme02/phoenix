//! Tokens and their bytes.

use crate::{Error, Result};
use std::path::Path;
use tokenizers::Tokenizer;

pub struct Text {
    tokenizer: Tokenizer,
    /// Each token's bytes: a character may be split between two tokens, so they are not strings.
    pieces: Vec<Vec<u8>>,
    stops: Vec<u32>,
}

impl Text {
    pub fn load(dir: &Path) -> Result<Text> {
        let path = dir.join("tokenizer.json");
        let bad = |e: String| Error::Format(format!("{}: {e}", path.display()));
        let mut json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?).map_err(|e| bad(e.to_string()))?;
        complete(&mut json);
        let tokenizer: Tokenizer = serde_json::from_value(json).map_err(|e| bad(e.to_string()))?;
        let added = tokenizer.get_added_tokens_decoder();
        let bytes = byte_chars();
        let piece = |id: u32| match (added.get(&id), tokenizer.id_to_token(id)) {
            (Some(t), _) => t.content.as_bytes().to_vec(),
            (_, Some(t)) => t.chars().filter_map(|c| bytes.iter().position(|&b| b == c)).map(|b| b as u8).collect(),
            _ => Vec::new(),
        };
        let last = tokenizer.get_vocab(true).into_values().max().unwrap_or(0);
        let pieces = (0..=last).map(piece).collect();

        let path = dir.join("generation_config.json");
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path)?).map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
        let id = |v: &serde_json::Value| v.as_u64().and_then(|v| u32::try_from(v).ok());
        let stops = match &config["eos_token_id"] {
            serde_json::Value::Array(a) => a.iter().filter_map(id).collect(),
            v => id(v).into_iter().collect(),
        };
        Ok(Text { tokenizer, pieces, stops })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let e = self.tokenizer.encode(text, false).map_err(|e| Error::Format(format!("tokenizer: {e}")))?;
        Ok(e.get_ids().to_vec())
    }
    pub fn piece(&self, id: u32) -> &[u8] {
        self.pieces.get(id as usize).map_or(&[], Vec::as_slice)
    }
    pub fn stops(&self) -> &[u32] {
        &self.stops
    }
}

/// colibri's import leaves out `trim_offsets`, which moves no token, and this library asks for it.
fn complete(json: &mut serde_json::Value) {
    match json {
        serde_json::Value::Object(o) => {
            if o.get("type").is_some_and(|t| t == "ByteLevel") {
                o.entry("trim_offsets").or_insert(false.into());
            }
            o.values_mut().for_each(complete);
        }
        serde_json::Value::Array(a) => a.iter_mut().for_each(complete),
        _ => {}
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
