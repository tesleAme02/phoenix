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

/// An answer longer than the rings takes from them the prompt's last positions, which `keep` copied:
/// the conversation goes back to the end of the prompt, not to the start.
#[test]
fn gemma_kept_window_outlives_a_long_answer() {
    let d = family("gemma4", "kept");
    let ids: Vec<u32> = (0..400u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
    let other: Vec<u32> = (0..30u32).map(|i| (i * 31 + 7) % 512).collect();
    let mut m = load(&d, 4);
    go(&mut m, &ids[..100], 0);
    m.keep();
    // 300 positions more: the rings, of 264, hold from 136 on
    go(&mut m, &ids[100..], 100);
    // 120 needs 117 to 119, which are gone; the copy has 97 to 99
    assert_eq!(m.rewind(120), 100);
    let fresh = go(&mut load(&d, 4), &[&ids[..100], &other].concat(), 0);
    assert_eq!(go(&mut m, &other, 100), fresh);
}

/// Other tokens before where `keep` copied the window make the copy another conversation's.
#[test]
fn gemma_kept_window_goes_with_its_tokens() {
    let d = family("gemma4", "stale");
    let ids: Vec<u32> = (0..100u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
    let other: Vec<u32> = (0..350u32).map(|i| (i * 31 + 7) % 512).collect();
    let mut m = load(&d, 4);
    go(&mut m, &ids, 0);
    m.keep();
    assert_eq!(m.rewind(50), 50);
    go(&mut m, &other, 50);
    // 100 needs 97 to 99, which the rings no longer hold, and which were others than the copy's
    assert_eq!(m.rewind(100), 0);
}

/// gemma-4-E4B-it against llama.cpp b13660 on the CPU (tests/families/gemma4.py text): given the
/// tokens that llama.cpp wrote after three requests, phoenix's likeliest is llama.cpp's but where
/// llama.cpp's two likeliest are within 0.05 of each other, and the probabilities of the 10 likeliest
/// differ as llama.cpp's on the M1's GPU differ from those on its CPU: by 0.003 at most at half the
/// steps, 0.028 at nine in ten, more than 0.05 at 6 to 8 steps of 200, and 0.115 at most (2026-12-23).
#[test]
#[ignore = "needs gemma-4-E4B-it imported, in PHOENIX_GEMMA4"]
fn gemma_follows_llama() {
    use serde_json::Value;
    let dir = std::path::PathBuf::from(std::env::var("PHOENIX_GEMMA4").unwrap());
    let mut m = Model::load(&dir, &Options { ram: 3_800_000_000, context: 4096, chunk: 1024, threads: 4 }).unwrap();
    let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/families/gemma4-text.json");
    let cases: serde_json::Map<String, Value> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let ids = |v: &Value| v.as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect::<Vec<u32>>();
    for (name, case) in cases {
        let prompt = ids(&case["prompt"]);
        assert_eq!(m.rewind(0), 0);
        let mut scores = go(&mut m, &prompt, 0);
        let (mut worst, mut ties, mut diffs) = (0f64, 0, Vec::new());
        for (i, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let most = scores.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
            let sum: f64 = scores.iter().map(|&s| (s as f64 - most).exp()).sum();
            let p = |id: usize| (scores[id] as f64 - most).exp() / sum;
            let top: Vec<(usize, f64)> =
                step["top"].as_array().unwrap().iter().map(|t| (t[0].as_u64().unwrap() as usize, t[1].as_f64().unwrap().exp())).collect();
            let here = top.iter().map(|&(id, want)| (p(id) - want).abs()).fold(0.0, f64::max);
            (worst, diffs) = (worst.max(here), [diffs, vec![here]].concat());
            let likeliest = (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap();
            if likeliest != top[0].0 {
                assert!(top[0].1 - top[1].1 < 0.05, "{name}, step {i}: {likeliest} and llama.cpp's {:?}", &top[..2]);
                ties += 1;
            }
            let id = step["id"].as_u64().unwrap() as u32;
            scores = go(&mut m, &[id], prompt.len() + i);
        }
        diffs.sort_by(f64::total_cmp);
        let (half, most, over) = (diffs[diffs.len() / 2], diffs[diffs.len() * 9 / 10], diffs.iter().filter(|&&d| d > 0.05).count());
        println!(
            "{name}: {ties} near ties picked otherwise; probabilities within {half:.4} at half the steps, {most:.4} at nine in ten, over 0.05 at {over}, {worst:.4} at most"
        );
        assert!(half <= 0.005 && most <= 0.035 && over <= 10 && worst <= 0.2, "{name}");
    }
}
