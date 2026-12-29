mod common;
use common::*;
use phoenix::Error;
use phoenix::gguf::Gguf;
use phoenix::model::{Model, Options};

const PROMPT: [u32; 6] = [3, 11, 29, 7, 41, 19];

fn options() -> Options {
    Options { ram: 1 << 30, context: 600, chunk: 1024, threads: 4, readers: 4 }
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

/// `options`, to read `chunk` tokens at a time in the least memory that the fixture does it in, and `more`.
fn little(chunk: usize, more: u64) -> Options {
    let o = options();
    Options { ram: Model::least(&Gguf::open(&fixture()).unwrap(), o.context, chunk) + more, chunk, ..o }
}

#[test]
fn logits_match_c_engine() {
    let want: Vec<f32> = include_bytes!("golden/logits.bin").chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    for (i, (got, want)) in rows(&mut model(options())).iter().zip(want.chunks(512)).enumerate() {
        let d = max_difference(got, want);
        // This model's Q2_K and Q3_K weights meet their activations rounded in blocks of 256, as
        // llama.cpp rounds them, where the C engine rounds per 32; and its conversation is kept in
        // int8, not in f32. The scores move by that rounding's noise, as a change of 5e-8 in eps
        // moves them (0.06), here up to 0.36; the tokens stay the same.
        assert!(d < 0.5, "row {i}: {d}");
        assert_eq!(best(got), best(want));
    }
}

#[test]
fn cache_size_and_threads_do_not_change_output() {
    let want = rows(&mut model(options()));
    let mut small = model(little(2, 0));
    assert!(small.slots() < 8);
    assert_eq!(rows(&mut small), want);
    assert_eq!(rows(&mut model(Options { threads: 1, readers: 1, ..options() })), want);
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
    let mut m = model(little(100, 300_000));
    let before = m.slots();
    let ids: Vec<u32> = (0..600).map(|i| i * 37 % 500).collect();
    let long = go(&mut m, &ids, 0);
    assert!(m.slots() < before && m.slots() >= 2, "{before} then {}", m.slots());
    // and the next one gives it back
    let during = m.slots();
    assert_eq!(go(&mut m, &PROMPT, 0), go(&mut model(options()), &PROMPT, 0));
    assert!(m.slots() > during, "{during} then {}", m.slots());
    let mut m = model(options());
    assert_eq!(go(&mut m, &ids, 0), long);
}

#[test]
fn what_reading_takes_is_the_experts_while_writing() {
    let ids: Vec<u32> = (0..200).map(|i| i * 37 % 500).collect();
    let mut m = model(little(100, 0));
    let read = go(&mut m, &ids, 0);
    let reading = m.slots();
    let wrote = go(&mut m, &[7], 200);
    assert!(m.slots() > reading, "{reading} then {}", m.slots());
    // the next prompt has it back
    assert_eq!(go(&mut m, &ids, 0), read);
    assert_eq!(m.slots(), reading);
    let all = go(&mut model(options()), &[&ids[..], &[7]].concat(), 0);
    assert_eq!(wrote, all);
}

/// Copying a passage, 32 tokens at once, takes no experts away that the next token would read again.
#[test]
fn a_passage_copied_leaves_the_experts() {
    let mut m = model(little(33, 0));
    go(&mut m, &[7], 0);
    let one = m.slots();
    go(&mut m, &(0..32).collect::<Vec<u32>>(), 1);
    assert_eq!(m.slots(), one);
}

#[test]
fn refuses_what_does_not_fit() {
    let mut m = model(options());
    let mut no = || false;
    assert!(m.forward(&[512], 0, &mut no).is_err());
    assert!(m.forward(&[1; 10], 595, &mut no).is_err());
    assert!(m.forward(&[], 0, &mut no).is_err());
    let e = Model::load(&fixture(), &Options { ram: little(1024, 0).ram - 100_000, ..options() });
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
