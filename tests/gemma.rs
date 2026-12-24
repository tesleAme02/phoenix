//! Gemma 4: what its local layers, which keep a ring of positions, and its layers that use others'
//! keys ask of the model.
mod common;
use common::{Edited, family};
use phoenix::model::{Model, Options};

const PROMPT: [u32; 9] = [2, 3, 11, 29, 7, 41, 19, 23, 5];

fn load(dir: &Edited, chunk: usize) -> Model {
    Model::load(&dir.0, &Options { ram: 1 << 30, context: 600, chunk, threads: 2 }).unwrap()
}

fn go(m: &mut Model, ids: &[u32], pos: usize) -> Vec<f32> {
    m.forward(ids, pos, &mut || false).unwrap().unwrap()
}

/// The window is 4: parts of 4 and 3 cut through it.
#[test]
fn gemma_chunked_equals_stepwise() {
    let d = family("gemma4", "chunks");
    let want = go(&mut load(&d, 9), &PROMPT, 0);
    for chunk in [4, 3, 1] {
        assert_eq!(go(&mut load(&d, chunk), &PROMPT, 0), want, "in parts of {chunk}");
    }
    let mut m = load(&d, 9);
    let last = PROMPT.iter().enumerate().map(|(i, &id)| go(&mut m, &[id], i)).last().unwrap();
    assert_eq!(last, want, "a token at a time");
}

/// A part of 590 rows goes through the FFN in blocks of 256: the same as in parts of 7 or 100.
#[test]
fn gemma_blocks_of_rows_change_nothing() {
    let d = family("gemma4", "blocks");
    let ids: Vec<u32> = (0..590u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
    let whole = load(&d, 590).forward_each(&ids, 0, &mut || false).unwrap().unwrap();
    for chunk in [7, 100] {
        let mut m = load(&d, chunk);
        go(&mut m, &ids[..589], 0);
        assert_eq!(go(&mut m, &ids[589..], 589), whole[589 * 512..], "in parts of {chunk}");
    }
    assert_eq!(go(&mut load(&d, 590), &ids, 0), whole[589 * 512..]);
}

/// The layers that use others' keys compute only the rows whose scores are asked for.
#[test]
fn gemma_pruned_shared_layers_same_logits() {
    let d = family("gemma4", "pruned");
    let last = go(&mut load(&d, 9), &PROMPT, 0);
    let each = load(&d, 9).forward_each(&PROMPT, 0, &mut || false).unwrap().unwrap();
    assert_eq!(each.len(), PROMPT.len() * 512);
    assert_eq!(each[8 * 512..], last[..]);
}

/// With parts of 4, the local layers keep 4 + 4 + 256 positions: after 400 tokens, 136 to 399.
#[test]
fn gemma_rewind_past_the_ring() {
    let d = family("gemma4", "ring");
    let ids: Vec<u32> = (0..400u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
    let mut m = load(&d, 4);
    assert!(!m.one_way());
    let whole = go(&mut m, &ids, 0);
    // 398 needs 395 to 397
    assert_eq!(m.rewind(398), 398);
    assert_eq!(go(&mut m, &ids[398..], 398), whole);
    // 139 needs 136 to 138, the oldest; 138 needs 135, which is gone
    assert_eq!(m.rewind(139), 139);
    assert_eq!(m.rewind(138), 0);
    let fresh = go(&mut load(&d, 4), &ids[..30], 0);
    assert_eq!(go(&mut m, &ids[..30], 0), fresh);
}

