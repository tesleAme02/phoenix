mod common;
use common::fixture;
use phoenix::text::Text;

#[test]
fn pieces_are_raw_bytes() {
    let t = Text::load(&fixture()).unwrap();
    for s in ["Hi there\n", "ñandú 日本 🦜"] {
        let ids = t.encode(s).unwrap();
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| t.piece(i)).copied().collect();
        assert_eq!(bytes, s.as_bytes());
        // somewhere a token is a part of a character
        assert_eq!(s.is_ascii(), ids.iter().all(|&i| std::str::from_utf8(t.piece(i)).is_ok()));
    }
    assert!(t.piece(u32::MAX).is_empty());
    assert!(!t.stops().is_empty());
}

#[test]
fn splits_as_qwen() {
    let t = Text::load(&fixture()).unwrap();
    // digits one at a time, and the line's end with the sign before it
    assert_eq!(t.encode("2026").unwrap().len(), 4);
    assert_eq!(t.encode("e\u{301}").unwrap(), t.encode("é").unwrap());
}

#[test]
fn rejects_a_damaged_tokenizer() {
    for (i, json) in ["[]", "{", "{}", "7"].into_iter().enumerate() {
        let d = common::edited(&format!("tok{i}"), |_| ());
        std::fs::write(d.0.join("tokenizer.json"), json).unwrap();
        assert!(Text::load(&d.0).is_err(), "{json}");
    }
}

/// The tiny Gemma 4's vocabulary: ▁ for a space, <0xXX> for what it does not have.
#[test]
fn gemma_pieces_are_bytes() {
    let d = common::family("gemma4", "pieces");
    let t = Text::load(&d.0).unwrap();
    for s in ["hello the tea\n\n", "ñandú 日本 🦜", " a\tb  <|turn>x"] {
        let ids = t.encode(s).unwrap();
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| t.piece(i)).copied().collect();
        assert_eq!(bytes, s.as_bytes(), "{s}: {ids:?}");
    }
    // ▁the, and the special tokens as they are written, among them <eos>, which the GGUF calls normal
    assert_eq!(t.encode(" the").unwrap(), [284]);
    assert_eq!(t.encode("<|turn><eos>").unwrap(), [8, 1]);
    assert_eq!(t.piece(9), b"<turn|>");
    // the end of a turn, of the text, and a call to a tool waiting for its answer, as llama.cpp
    let mut stops = t.stops().to_vec();
    stops.sort();
    assert_eq!(stops, [1, 9, 12]);
}

/// A prompt starts with <bos> where the model wants one, as llama.cpp's do, whether a template wrote
/// it or not: Gemma's; Qwen's have none.
#[test]
fn prompts_start_with_bos_where_the_model_wants_it() {
    let d = common::family("gemma4", "bos");
    let t = Text::load(&d.0).unwrap();
    assert_eq!(t.prompt(" the").unwrap(), [2, 284]);
    assert_eq!(t.prompt("<bos> the").unwrap(), [2, 284]);
    assert_eq!(t.encode(" the").unwrap(), [284]);
    let q = Text::load(&fixture()).unwrap();
    assert_eq!(q.prompt("Hi there").unwrap(), q.encode("Hi there").unwrap());
}

/// What llama-tokenize of b13660 gives for gemma-4-E4B-it (tests/families/gemma4.py tokens).
#[test]
#[ignore = "needs gemma-4-E4B-it imported, in PHOENIX_GEMMA4"]
fn gemma_tokens_match_llama() {
    let t = Text::load(std::path::Path::new(&std::env::var("PHOENIX_GEMMA4").unwrap())).unwrap();
    let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!("families/gemma4-tokens.json")).unwrap();
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect();
        let ids = t.encode(text).unwrap();
        assert_eq!(ids, want, "{text:?}");
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| t.piece(i)).copied().collect();
        assert_eq!(bytes, text.as_bytes(), "{text:?}");
    }
}
