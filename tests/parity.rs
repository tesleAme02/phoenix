mod common;
use common::*;
use phoenix::Error;
use phoenix::model::{Model, Options};

const PROMPT: [u32; 6] = [3, 11, 29, 7, 41, 19];

fn options() -> Options {
    Options { ram: 1 << 30, context: 600, chunk: 1024, threads: 4 }
}

fn model(o: Options) -> Model {
    Model::load(&fixture(), &o).unwrap()
}

fn go(m: &mut Model, ids: &[u32], pos: usize) -> Vec<f32> {
    m.forward(ids, pos, &mut || false).unwrap().unwrap()
}

/// The prompt and seven greedy tokens: eight rows of scores.
fn rows(m: &mut Model) -> Vec<Vec<f32>> {
    let mut all = vec![go(m, &PROMPT, 0)];
    for i in 0..7 {
        let next = best(&all[i]);
        all.push(go(m, &[next], PROMPT.len() + i));
    }
    all
}

fn best(x: &[f32]) -> u32 {
    (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap() as u32
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

/// The least memory the fixture runs in.
fn least_ram() -> u64 {
    (270 << 20)
        + (0..).map(|i| i * 10_000).find(|&r| Model::load(&fixture(), &Options { ram: (270 << 20) + r, ..options() }).is_ok()).unwrap()
}

#[test]
fn logits_match_c_engine() {
    let want: Vec<f32> = include_bytes!("golden/logits.bin").chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    for (i, (got, want)) in rows(&mut model(options())).iter().zip(want.chunks(512)).enumerate() {
        let d = max_difference(got, want);
        // This model's Q2_K and Q3_K weights meet their activations rounded in blocks of 256, as
        // llama.cpp rounds them, where the C engine rounds per 32. The scores move by that int8
        // rounding's noise, as a change of 5e-8 in eps moves them (0.06), here up to 0.36; the
        // tokens stay the same.
        assert!(d < 0.5, "row {i}: {d}");
        assert_eq!(best(got), best(want));
    }
}

#[test]
fn cache_size_and_threads_do_not_change_output() {
    let want = rows(&mut model(options()));
    let mut small = model(Options { ram: least_ram(), ..options() });
    assert!(small.slots() < 8);
    assert_eq!(rows(&mut small), want);
    assert_eq!(rows(&mut model(Options { threads: 1, ..options() })), want);
}

#[test]
fn chunks_do_not_change_output() {
    let want = go(&mut model(options()), &PROMPT, 0);
    for chunk in [1, 2, 5] {
        assert_eq!(go(&mut model(Options { chunk, ..options() }), &PROMPT, 0), want, "chunks of {chunk}");
    }
}

#[test]
fn a_long_conversation_takes_memory_from_the_experts() {
    let mut m = model(Options { ram: least_ram() + 300_000, ..options() });
    let before = m.slots();
    let ids: Vec<u32> = (0..600).map(|i| i * 37 % 500).collect();
    let long = go(&mut m, &ids, 0);
    assert!(m.slots() < before && m.slots() >= 2, "{before} then {}", m.slots());
    // and the next one gives it back
    let during = m.slots();
    assert_eq!(go(&mut m, &PROMPT, 0), go(&mut model(options()), &PROMPT, 0));
    assert!(m.slots() > during, "{during} then {}", m.slots());
    let mut m = model(Options { chunk: 100, ..options() });
    assert_eq!(go(&mut m, &ids, 0), long);
}

#[test]
fn refuses_what_does_not_fit() {
    let mut m = model(options());
    let mut no = || false;
    assert!(m.forward(&[512], 0, &mut no).is_err());
    assert!(m.forward(&[1; 10], 595, &mut no).is_err());
    assert!(m.forward(&[], 0, &mut no).is_err());
    let e = Model::load(&fixture(), &Options { ram: least_ram() - 100_000, ..options() });
    assert!(matches!(e, Err(Error::OutOfMemory(m)) if m.contains("GB")));
}

#[test]
fn cancel_keeps_prefix() {
    let mut m = model(options());
    go(&mut m, &PROMPT, 0);
    let mut layers = 0;
    let stopped = m.forward(&[1, 2, 3], 6, &mut || {
        layers += 1;
        layers == 2
    });
    assert!(stopped.unwrap().is_none());
    assert_eq!(go(&mut m, &[9], 6), go(&mut model(options()), &[3, 11, 29, 7, 41, 19, 9], 0));
}
