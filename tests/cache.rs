mod common;
use colibri_rs::cache::Cache;
use colibri_rs::gguf::Gguf;
use colibri_rs::reader::Reader;
use common::*;
use std::path::Path;
use std::sync::Arc;

fn cache(dir: &Path, slots: usize) -> Cache {
    let g = Arc::new(Gguf::open(dir).unwrap());
    let r = Reader::new(g.path(), 2).unwrap();
    Cache::new(g, r, slots)
}

/// Runs and returns the batches of ids, checking every expert's bytes.
fn run(c: &mut Cache, layer: usize, ids: &[usize]) -> Vec<Vec<usize>> {
    let g = Gguf::open(&fixture()).unwrap();
    let file = std::fs::read(g.path()).unwrap();
    let mut batches = Vec::new();
    c.run(layer, ids, |b| {
        for &(i, bytes) in b {
            let e = g.expert(layer, ids[i]);
            assert!(bytes[..e.bytes] == file[e.offset as usize..][..e.bytes]);
        }
        batches.push(b.iter().map(|b| ids[b.0]).collect());
    })
    .unwrap();
    let mut all: Vec<usize> = batches.concat();
    all.sort();
    let mut want = ids.to_vec();
    want.sort();
    assert_eq!(all, want);
    batches
}

#[test]
fn resident_first() {
    let mut c = cache(&fixture(), 4);
    run(&mut c, 0, &[3, 5]);
    assert_eq!(run(&mut c, 0, &[1, 5, 3])[0], [5, 3]);
    let s = c.stats();
    assert_eq!((s.hits, s.misses), (2, 3));
}

#[test]
fn more_experts_than_slots() {
    let mut c = cache(&fixture(), 2);
    for _ in 0..3 {
        run(&mut c, 1, &[0, 1, 2, 3, 4, 5, 6, 7]);
    }
    assert_eq!((0..8).filter(|&e| c.holds(1, e)).count(), 2);
}

#[test]
fn random_requests_stay_within_the_slots() {
    let mut c = cache(&fixture(), 3);
    let mut x = 1u32;
    for _ in 0..500 {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let (a, b) = ((x >> 8) as usize % 8, (x >> 16) as usize % 7);
        run(&mut c, (x >> 24) as usize % 2, &[a, (a + 1 + b) % 8]);
        assert!((0..2).all(|l| (0..8).filter(|&e| c.holds(l, e)).count() <= 3));
    }
}

#[test]
fn the_most_used_expert_stays() {
    let mut c = cache(&fixture(), 2);
    for _ in 0..4 {
        run(&mut c, 0, &[6]);
    }
    for e in 0..4 {
        run(&mut c, 0, &[e]);
    }
    // the least recently used would have left long ago
    assert!(c.holds(0, 6) && c.holds(0, 3));
}

#[test]
fn shrink_keeps_the_most_used() {
    let mut c = cache(&fixture(), 4);
    run(&mut c, 0, &[0, 1, 2, 3]);
    run(&mut c, 0, &[2]);
    c.resize(1);
    assert!(c.slots() == 1 && c.holds(0, 2) && !c.holds(0, 3));
    run(&mut c, 0, &[0, 1]);
}

#[test]
fn read_error_reaches_the_caller() {
    let d = edited("readerr", |_| ());
    let g = Gguf::open(&d.0).unwrap();
    let mut c = cache(&d.0, 4);
    let last = g.expert(1, 7).offset;
    std::fs::File::options().write(true).open(g.path()).unwrap().set_len(last).unwrap();
    assert!(c.run(1, &[7, 0], |_| ()).is_err());
    assert!(c.run(1, &[7], |_| ()).is_err());
    assert_eq!(run(&mut c, 1, &[0, 1]).concat().len(), 2);
}
