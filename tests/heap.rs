//! What the engine takes from macOS, whose heap keeps what is freed, and gives back. One test alone in its
//! program, as others' memory would count too.
#![cfg(target_os = "macos")]

mod common;
use common::*;
use phoenix::sys;
use phoenix::text::Text;
use std::io::Write;

/// The word `i` of all those of the letters a to z, the shortest first.
fn word(i: usize) -> String {
    let last = char::from(b'a' + (i % 26) as u8);
    if i < 26 { last.into() } else { word(i / 26 - 1) + &last.to_string() }
}

#[test]
fn takes_little_and_gives_it_back() {
    // blocks as the scores of a step, with small ones between them that stay
    let before = sys::memory();
    let (blocks, kept): (Vec<_>, Vec<_>) = (0..40).map(|i| (vec![i + 1u8; 1 << 20], vec![i + 1u8; 1 << 10])).unzip();
    let with = sys::memory() - before;
    drop(blocks);
    let after = sys::memory() - before;
    assert!(with > 40 << 20 && after < 4 << 20, "{with} bytes, and {after} without the {} blocks", kept.len());

    // a vocabulary of 200,000 words, written little by little, as the peak is the program's
    let dir = empty("heap");
    let mut file = std::io::BufWriter::new(std::fs::File::create(dir.0.join("tokenizer.json")).unwrap());
    write!(file, r#"{{"version":"1.0","normalizer":{{"type":"NFC"}},"model":{{"type":"BPE","vocab":{{"a":0"#).unwrap();
    (1..200_000).for_each(|i| write!(file, r#","{}":{i}"#, word(i)).unwrap());
    write!(file, r#"}},"merges":[["a","a"]"#).unwrap();
    (27..200_000).for_each(|i| write!(file, r#",["{}","{}"]"#, word(i / 26 - 1), word(i % 26)).unwrap());
    write!(file, "]}}}}").unwrap();
    drop(file);
    std::fs::write(dir.0.join("generation_config.json"), r#"{"eos_token_id":0}"#).unwrap();
    let before = sys::memory();
    let text = Text::load(&dir.0).unwrap();
    let most = sys::peak_memory() - before;
    let ids = text.encode("abcabcd").unwrap();
    assert_eq!(ids.iter().flat_map(|&i| text.piece(i)).copied().collect::<Vec<u8>>(), b"abcabcd");
    // 72 MB, and 148 when the library reads the file by itself
    assert!(most < 100_000_000, "{most} bytes to read a vocabulary");
}
