mod common;
use colibri_rs::reader::Reader;
use colibri_rs::sys::AlignedBuf;
use common::fixture;
use std::sync::mpsc::channel;

#[test]
fn reads_match_file() {
    let path = fixture().join("model.colibri.gguf");
    let file = std::fs::read(&path).unwrap();
    let r = Reader::new(&path, 4).unwrap();
    let (tx, rx) = channel();
    let place = |i: u64| (i * 7919 % 350 * 4096, 1 + (i as usize * 3571) % 60_000);
    for i in 0..200 {
        let (offset, len) = place(i);
        r.submit(i, offset, AlignedBuf::new(65536).unwrap(), len, &tx);
    }
    for _ in 0..200 {
        let d = rx.recv().unwrap();
        let (offset, len) = place(d.tag);
        let want = file.get(offset as usize..offset as usize + len);
        assert_eq!(d.result.is_ok(), want.is_some());
        if let Some(want) = want {
            assert!(d.buf[..len] == *want, "read {}", d.tag);
        }
    }
}

#[test]
fn short_file_is_an_error_and_returns_the_buffer() {
    let path = fixture().join("model.colibri.gguf");
    let size = std::fs::metadata(&path).unwrap().len();
    let r = Reader::new(&path, 1).unwrap();
    let (tx, rx) = channel();
    r.submit(1, size / 4096 * 4096, AlignedBuf::new(1 << 16).unwrap(), 1 << 16, &tx);
    let d = rx.recv().unwrap();
    assert!(d.result.is_err());
    r.submit(2, 0, d.buf, 4096, &tx);
    assert!(rx.recv().unwrap().result.is_ok());
}

#[test]
fn drop_joins_threads() {
    let (tx, rx) = channel();
    let r = Reader::new(&fixture().join("model.colibri.gguf"), 3).unwrap();
    for i in 0..50 {
        r.submit(i, 0, AlignedBuf::new(1 << 20).unwrap(), 1 << 20, &tx);
    }
    drop((r, tx));
    // the threads are gone, and with them every sender
    assert!(rx.iter().count() <= 50);
}

#[test]
fn cancel_takes_back_what_has_not_started() {
    let (tx, rx) = channel();
    let r = Reader::new(&fixture().join("model.colibri.gguf"), 1).unwrap();
    for i in 0..100 {
        r.submit(i, 0, AlignedBuf::new(1 << 20).unwrap(), 1 << 20, &tx);
    }
    let gone: Vec<u64> = r.cancel(|tag| tag % 2 == 0).into_iter().map(|g| g.0).collect();
    assert!(gone.iter().all(|t| t % 2 == 1) && gone.len() > 10);
    let mut all: Vec<u64> = (0..100 - gone.len()).map(|_| rx.recv().unwrap().tag).chain(gone).collect();
    all.sort();
    assert!(all.into_iter().eq(0..100));
}
