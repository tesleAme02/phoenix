mod common;
use common::*;
use phoenix::cache::Cache;
use phoenix::gguf::Gguf;
use phoenix::reader::Reader;
use std::path::Path;
use std::sync::Arc;

fn cache(dir: &Path, slots: usize) -> Cache {
    let g = Arc::new(Gguf::open(dir).unwrap());
    let r = Reader::new(g.path(), 2).unwrap();
    Cache::new(g, r, slots)
}

/// Runs and returns the batches of ids, checking every expert's bytes.
fn run(c: &mut Cache, layer: usize, ids: &[usize]) -> Vec<Vec<usize>> {
    run_and_guess(c, layer, ids, None)
}

fn run_and_guess(c: &mut Cache, layer: usize, ids: &[usize], guess: Option<(usize, &[usize])>) -> Vec<Vec<usize>> {
    let g = Gguf::open(&fixture()).unwrap();
    let file = std::fs::read(g.path()).unwrap();
    let mut batches = Vec::new();
    c.run(layer, ids, guess.map(|(layer, ids)| (layer, ids.to_vec())), |b| {
        for &(i, bytes) in b {
            let e = g.expert(layer, ids[i]);
            assert!(bytes[..e.bytes] == file[e.offset as usize..][..e.bytes]);
        }
        batches.push(b.iter().map(|b| ids[b.0]).collect());
        None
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
        let guess = [(x >> 4) as usize % 8, 8 - 1 - (x >> 4) as usize % 8];
        run_and_guess(&mut c, (x >> 24) as usize % 2, &[a, (a + 1 + b) % 8], Some(((x >> 25) as usize % 2, &guess)));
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
    assert!(c.run(1, &[7, 0], None, |_| None).is_err());
    assert!(c.run(1, &[7], None, |_| None).is_err());
    assert_eq!(run(&mut c, 1, &[0, 1]).concat().len(), 2);
}

#[test]
fn a_guess_is_read_once_and_is_there_in_time() {
    let mut c = cache(&fixture(), 4);
    let g = Gguf::open(&fixture()).unwrap();
    run_and_guess(&mut c, 0, &[0], Some((1, &[5, 2])));
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert_eq!(run(&mut c, 1, &[2, 5, 7])[0], [2, 5]);
    let s = c.stats();
    assert_eq!((s.hits, s.misses, s.bytes), (2, 2, (g.expert(0, 0).bytes + 3 * g.expert(1, 0).bytes) as u64));
}

/// What is guessed once a batch has been computed is read too.
#[test]
fn a_guess_may_come_after_a_batch() {
    let mut c = cache(&fixture(), 4);
    c.run(0, &[0], None, |_| Some((1, vec![5, 2]))).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(200));
    run(&mut c, 1, &[2, 5, 7]);
    assert_eq!((c.stats().hits, c.stats().misses), (2, 2));
}

#[test]
fn a_guess_leaves_the_most_used() {
    let mut c = cache(&fixture(), 3);
    for _ in 0..3 {
        run(&mut c, 1, &[6]);
    }
    run(&mut c, 1, &[1, 2]);
    run_and_guess(&mut c, 0, &[0], Some((1, &[3, 4])));
    c.resize(3); // waits for what is being read
    assert!(c.holds(1, 6));
    run(&mut c, 1, &[3, 4]);
}

#[test]
fn a_guess_that_cannot_be_read_only_fails_who_needs_it() {
    let d = edited("guesserr", |_| ());
    let g = Gguf::open(&d.0).unwrap();
    let mut c = cache(&d.0, 4);
    let last = g.expert(1, 7).offset;
    std::fs::File::options().write(true).open(g.path()).unwrap().set_len(last).unwrap();
    for _ in 0..20 {
        run_and_guess(&mut c, 0, &[0, 1], Some((1, &[7])));
        run_and_guess(&mut c, 0, &[2, 3], Some((1, &[7])));
    }
    assert!(c.run(1, &[7], None, |_| None).is_err());
    run(&mut c, 1, &[0]);
}
