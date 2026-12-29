//! Gemma 4: what its local layers, which keep a ring of positions, and its layers that use others'
//! keys ask of the model.
mod common;
use common::mobile::mobile;
use common::{Edited, after, each, family};
use half::f16;
use phoenix::gguf::Gguf;
use phoenix::model::{Model, Options};

const PROMPT: [u32; 9] = [2, 3, 11, 29, 7, 41, 19, 23, 5];

fn load(dir: &Edited, chunk: usize) -> Model {
    Model::load(&dir.0, &Options { ram: 1 << 30, context: 600, chunk, threads: 2, readers: 2 }).unwrap()
}

fn go(m: &mut Model, ids: &[u32], pos: usize) -> Vec<f32> {
    m.forward(ids, pos, &mut || false).unwrap().unwrap()
}

/// The tiny model with the weights of its attention and its FFN as Q8_0 and not as floats: where these
/// were, as they take less.
fn of_int8(test: &str) -> Edited {
    let d = family("gemma4", test);
    let path = d.0.join("model.colibri.gguf");
    let (g, mut b) = (Gguf::open(&d.0).unwrap(), std::fs::read(&path).unwrap());
    let mut weights = 0;
    for l in 0..g.config().layers {
        for name in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
            let name = format!("blk.{l}.{name}.weight");
            let Ok(t) = g.tensor(&name) else { continue };
            let at = t.offset as usize;
            let x: Vec<f32> = b[at..][..4 * t.rows * t.cols].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            for (x, out) in x.chunks_exact(32).zip(b[at..].chunks_exact_mut(34)) {
                let scale = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                out[..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
                out[2..].iter_mut().zip(x).for_each(|(o, x)| *o = (x / scale).round() as i8 as u8);
            }
            // its kind is after how many dimensions it has, and those two
            let kind = after(&b, &name) + 4 + 2 * 8;
            assert_eq!(b[kind..][..4], [0; 4]);
            b[kind] = 8;
            weights += 1;
        }
    }
    assert!(weights > 5);
    std::fs::write(&path, b).unwrap();
    d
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

/// A token at a time, as in writing, with any number of threads: the same scores as the whole
/// prompt. 300 tokens, with parts of 4, go round the local layers' rings, of 264 positions.
#[test]
fn gemma_one_row_with_any_number_of_threads() {
    let d = family("gemma4", "threads");
    let ids: Vec<u32> = (0..300u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
    for threads in [1, 3, 4] {
        let load = |chunk| Model::load(&d.0, &Options { ram: 1 << 30, context: 600, chunk, threads, readers: threads }).unwrap();
        let want = go(&mut load(9), &PROMPT, 0);
        let mut m = load(9);
        let last = PROMPT.iter().enumerate().map(|(i, &id)| go(&mut m, &[id], i)).last().unwrap();
        assert_eq!(last, want, "{threads} threads");
        let want = go(&mut load(300), &ids, 0);
        let mut m = load(4);
        let last = ids.iter().enumerate().map(|(i, &id)| go(&mut m, &[id], i)).last().unwrap();
        assert_eq!(last, want, "300 tokens, {threads} threads");
    }
}

/// A few tokens at a time, as when guesses are checked, with any number of threads: the scores after
/// each token are those of the whole text. Parts of 8 are twice the window, and 300 tokens go round
/// the local layers' rings. With weights of floats, and with weights that round the rows to int8.
#[test]
fn gemma_few_rows_with_any_number_of_threads() {
    let ids: Vec<u32> = (0..300u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
    for d in [family("gemma4", "few"), of_int8("few-int8")] {
        let want = each(&mut load(&d, 300), &ids, 0);
        for threads in [1, 3, 4] {
            let mut m = Model::load(&d.0, &Options { ram: 1 << 30, context: 600, chunk: 8, threads, readers: threads }).unwrap();
            let (mut pos, mut sizes) = (0, (1..=8).cycle());
            while pos < ids.len() {
                let part = &ids[pos..ids.len().min(pos + sizes.next().unwrap())];
                let got = each(&mut m, part, pos);
                assert!(got == want[pos * 512..][..got.len()], "{} tokens after {pos}, {threads} threads", part.len());
                pos += part.len();
            }
        }
        // and only the last one's scores, or none, as in reading the end of a prompt
        let mut m = load(&d, 8);
        assert_eq!(go(&mut m, &ids[..13], 0), want[12 * 512..][..512]);
        // or those of the last two, of the four members' rows
        for n in 3..=8 {
            let mut m = Model::load(&d.0, &Options { ram: 1 << 30, context: 600, chunk: 8, threads: 4, readers: 1 }).unwrap();
            assert_eq!(go(&mut m, &ids[..n], 0), want[(n - 1) * 512..][..512], "the last of {n}");
        }
    }
}

/// A part of 590 rows goes through the FFN in blocks of 256: the same as in parts of 7 or 100.
#[test]
fn gemma_blocks_of_rows_change_nothing() {
    let d = family("gemma4", "blocks");
    let ids: Vec<u32> = (0..590u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
    let whole = each(&mut load(&d, 590), &ids, 0);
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
    let all = each(&mut load(&d, 9), &PROMPT, 0);
    assert_eq!(all.len(), PROMPT.len() * 512);
    assert_eq!(all[8 * 512..], last[..]);
}

/// With parts of 4, the local layers keep 4 + 4 + 256 positions: after 400 tokens, 136 to 399.
#[test]
fn gemma_rewind_past_the_ring() {
    let ids: Vec<u32> = (0..400u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
    for d in [family("gemma4", "ring"), mobile("ring")] {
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
}

/// An answer longer than the rings takes from them the prompt's last positions, which `keep` copied:
/// the conversation goes back to the end of the prompt, not to the start.
#[test]
fn gemma_kept_window_outlives_a_long_answer() {
    let ids: Vec<u32> = (0..400u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
    let other: Vec<u32> = (0..30u32).map(|i| (i * 31 + 7) % 512).collect();
    for d in [family("gemma4", "kept"), mobile("kept")] {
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

/// gemma-4-E4B-it against llama.cpp b13660 (tests/families/gemma4.py text and gpu): given the tokens
/// that llama.cpp wrote on the CPU after three requests, phoenix's likeliest is that of llama.cpp on
/// the M1's GPU, which does not round the activations to int8, but where the GPU's two likeliest are
/// within 0.05 of each other, and its probabilities of the 10 likeliest are within 0.0009 of the
/// GPU's at half the steps, 0.017 at nine in ten and 0.045 at most (2026-12-25). llama.cpp's CPU,
/// which rounds them in blocks of 256, is further: it picks another than its GPU at 7 of the 600
/// steps, near ties there that it widens up to 0.19, and its probabilities differ from the GPU's by
/// 0.028 at nine in ten and 0.115 at most; phoenix's from the CPU's by about as much.
#[test]
#[ignore = "needs gemma-4-E4B-it imported, in PHOENIX_GEMMA4"]
fn gemma_follows_llama() {
    use serde_json::{Map, Value};
    let dir = std::path::PathBuf::from(std::env::var("PHOENIX_GEMMA4").unwrap());
    let mut m = Model::load(&dir, &Options { ram: 3_800_000_000, context: 4096, chunk: 1024, threads: 4, readers: 4 }).unwrap();
    let read = |name: &str| -> Map<String, Value> {
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/families").join(name);
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap()
    };
    let (cpu, gpu) = (read("gemma4-text.json"), read("gemma4-gpu.json"));
    let ids = |v: &Value| v.as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as u32).collect::<Vec<u32>>();
    let top = |s: &Value| -> Vec<(usize, f64)> {
        s["top"].as_array().unwrap().iter().map(|t| (t[0].as_u64().unwrap() as usize, t[1].as_f64().unwrap().exp())).collect()
    };
    for (name, case) in &cpu {
        let prompt = ids(&case["prompt"]);
        assert_eq!(m.rewind(0), 0);
        let mut scores = go(&mut m, &prompt, 0);
        let (mut ties, mut diffs) = (0, [Vec::new(), Vec::new()]);
        for (i, (on_cpu, on_gpu)) in case["steps"].as_array().unwrap().iter().zip(gpu[name]["steps"].as_array().unwrap()).enumerate() {
            assert_eq!(on_cpu["id"], on_gpu["id"]);
            let most = scores.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
            let sum: f64 = scores.iter().map(|&s| (s as f64 - most).exp()).sum();
            let p = |id: usize| (scores[id] as f64 - most).exp() / sum;
            let (on_gpu, wrote) = (top(on_gpu), on_cpu["id"].as_u64().unwrap() as u32);
            for (d, top) in diffs.iter_mut().zip([on_gpu.clone(), top(on_cpu)]) {
                d.push(top.iter().map(|&(id, want)| (p(id) - want).abs()).fold(0.0, f64::max));
            }
            let likeliest = (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b])).unwrap();
            if likeliest != on_gpu[0].0 {
                assert!(on_gpu[0].1 - on_gpu[1].1 < 0.05, "{name}, step {i}: {likeliest} and the GPU's {:?}", &on_gpu[..2]);
                ties += 1;
            }
            scores = go(&mut m, &[wrote], prompt.len() + i);
        }
        let [g, c] = diffs.map(|mut d| {
            d.sort_by(f64::total_cmp);
            (d[d.len() / 2], d[d.len() * 9 / 10], d.iter().filter(|&&d| d > 0.05).count(), d[d.len() - 1])
        });
        println!(
            "{name}: {ties} near ties of the GPU's picked otherwise; from the GPU's probabilities {:.4} at half the steps, {:.4} at nine in ten, over 0.05 at {}, {:.4} at most; from the CPU's {:.4}, {:.4}, {}, {:.4}",
            g.0, g.1, g.2, g.3, c.0, c.1, c.2, c.3
        );
        assert!(g.0 <= 0.003 && g.1 <= 0.025 && g.2 <= 3 && g.3 <= 0.08, "{name}, from the GPU");
        assert!(c.0 <= 0.005 && c.1 <= 0.035 && c.2 <= 10 && c.3 <= 0.2, "{name}, from the CPU");
    }
}
