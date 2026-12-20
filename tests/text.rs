mod common;
use colibri_rs::text::Text;
use common::fixture;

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
