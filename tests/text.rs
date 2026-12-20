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
