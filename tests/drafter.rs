//! Gemma 4's drafter, src/gemma/drafter.rs: tiny ones, made here, beside the tiny Gemma of
//! tests/families.
mod common;
use common::mobile::mobile;
use common::{Edited, each, family};
use half::bf16;
use phoenix::draft::Draft;
use phoenix::engine::{Control, Engine, Request, Sink};
use phoenix::gguf::Gguf;
use phoenix::model::{Model, Options};
use phoenix::sample::{Sampler, Sampling, likeliest};
use phoenix::text::Text;
use serde_json::{Map, Value, json};

/// The tiny Gemma's (tests/families/gemma4.py). The drafters' states are as wide.
const D: usize = 64;
const VOCAB: usize = 512;
const PROMPT: [u32; 9] = [2, 3, 11, 29, 7, 41, 19, 23, 5];
/// Tokens in a group.
const GROUP: usize = 8;

/// About normal, and the same on every machine.
struct Random(u64);

impl Random {
    fn many(&mut self, n: usize, centre: f32, spread: f32) -> Vec<f32> {
        let mut uniform = || {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 40) as f32 / (1 << 24) as f32
        };
        (0..n).map(|_| centre + spread * ((0..12).map(|_| uniform()).sum::<f32>() - 6.0)).collect()
    }
}

/// What a drafter's file holds.
struct File {
    tensors: Vec<(String, Vec<usize>, Vec<f32>)>,
    order: Vec<i64>,
}

impl File {
    fn random(seed: u64, sure: f32) -> File {
        File::random_for(D, seed, sure)
    }

    /// Of random numbers, for a Gemma of states as wide as `hidden`. The larger `sure`, the surer it is of what
    /// it guesses.
    fn random_for(hidden: usize, seed: u64, sure: f32) -> File {
        let mut r = Random(seed);
        let mut tensors = Vec::new();
        let mut matrix = |name: &str, rows: usize, cols: usize| {
            tensors.push((format!("{name}.weight"), vec![rows, cols], r.many(rows * cols, 0.0, (cols as f32).sqrt().recip())));
        };
        matrix("pre_projection", D, 2 * hidden);
        matrix("post_projection", hidden, D);
        matrix("model.embed_tokens", VOCAB, D);
        matrix("masked_embedding.centroids", VOCAB / GROUP, D);
        // two local layers and a global one, of two heads
        for (l, hd) in [16, 16, 32].into_iter().enumerate() {
            let n = |s: &str| format!("model.layers.{l}.{s}");
            matrix(&n("self_attn.q_proj"), 2 * hd, D);
            matrix(&n("self_attn.o_proj"), D, 2 * hd);
            matrix(&n("mlp.gate_proj"), 96, D);
            matrix(&n("mlp.up_proj"), 96, D);
            matrix(&n("mlp.down_proj"), D, 96);
        }
        let mut row = |name: String, n: usize, centre: f32| tensors.push((name, vec![n], r.many(n, centre, 0.1 * centre)));
        for (l, hd) in [16, 16, 32].into_iter().enumerate() {
            row(format!("model.layers.{l}.self_attn.q_norm.weight"), hd, 1.0);
            row(format!("model.layers.{l}.layer_scalar"), 1, 0.8);
            for norm in ["input", "post_attention", "pre_feedforward", "post_feedforward"] {
                row(format!("model.layers.{l}.{norm}_layernorm.weight"), D, 1.0);
            }
        }
        row("model.norm.weight".into(), D, sure);
        // an odd step goes through every token
        File { tensors, order: (0..VOCAB as i64).map(|i| (i * 211 + 7) % VOCAB as i64).collect() }
    }

    /// One that knows what follows each token of `text`, as long as a token follows one other only.
    fn of_text(dir: &Edited, text: &[u32]) -> File {
        let gguf = Gguf::open(&dir.0).unwrap();
        let t = gguf.tensor("token_embd.weight").unwrap();
        let embed = &std::fs::read(gguf.path()).unwrap()[t.offset as usize..][..t.bytes];
        let embed: Vec<f32> = embed.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let mut f = File::random(1, 4.0);
        // its state is the last token's embedding, which its layers hardly change
        let first = |i: usize| if i / (2 * D) == i % (2 * D) { 1.0 } else { 0.0 };
        f.edit("pre_projection.weight", |w| *w = (0..2 * D * D).map(first).collect());
        for l in 0..3 {
            f.edit(&format!("model.layers.{l}.layer_scalar"), |s| s[0] = 1.0);
            for norm in ["post_attention", "post_feedforward"] {
                f.edit(&format!("model.layers.{l}.{norm}_layernorm.weight"), |w| w.iter_mut().for_each(|w| *w *= 0.02));
            }
        }
        let mut rows = Vec::new();
        f.edit("model.embed_tokens.weight", |w| {
            for p in text.windows(2) {
                w[p[1] as usize * D..][..D].copy_from_slice(&embed[p[0] as usize * D..][..D]);
            }
            rows = w.clone();
        });
        let order = f.order.clone();
        f.edit("masked_embedding.centroids.weight", |w| {
            for (w, group) in w.chunks_exact_mut(D).zip(order.chunks_exact(GROUP)) {
                (0..D).for_each(|i| w[i] = group.iter().map(|&t| rows[t as usize * D + i]).sum::<f32>());
            }
        });
        f
    }

    fn edit(&mut self, name: &str, f: impl FnOnce(&mut Vec<f32>)) {
        f(&mut self.tensors.iter_mut().find(|t| t.0 == name).unwrap().2);
    }

    fn bytes(&self) -> Vec<u8> {
        let mut data: Vec<u8> = self.order.iter().flat_map(|t| t.to_le_bytes()).collect();
        let mut header = Map::new();
        let order = json!({"dtype": "I64", "shape": [self.order.len()], "data_offsets": [0, data.len()]});
        header.insert("masked_embedding.token_ordering".into(), order);
        for (name, shape, values) in &self.tensors {
            let at = data.len();
            data.extend(values.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()));
            header.insert(name.clone(), json!({"dtype": "BF16", "shape": shape, "data_offsets": [at, data.len()]}));
        }
        let header = serde_json::to_vec(&header).unwrap();
        [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat()
    }

    fn put(&self, dir: &Edited) {
        put(dir, &self.bytes());
    }
}

fn put(dir: &Edited, bytes: &[u8]) {
    std::fs::create_dir_all(dir.0.join("drafter")).unwrap();
    std::fs::write(dir.0.join("drafter/model.safetensors"), bytes).unwrap();
}

fn load(dir: &Edited, threads: usize) -> Model {
    load_with(dir, threads, 64)
}

fn load_with(dir: &Edited, threads: usize, chunk: usize) -> Model {
    Model::load(&dir.0, &Options { ram: 1 << 30, context: 600, chunk, threads, readers: threads }).unwrap()
}

/// `n` tokens after PROMPT, the likeliest or picked with a seed, and what each step computed.
fn write(m: &mut Model, n: usize, seed: Option<u64>) -> (Vec<u32>, Vec<Vec<u32>>) {
    let sampling = Sampling { temperature: if seed.is_some() { 1.0 } else { 0.0 }, ..Default::default() };
    let mut sampler = Sampler::new(seed.unwrap_or(0));
    let (mut draft, mut made, mut steps) = (Draft::new(PROMPT.to_vec()), Vec::new(), Vec::new());
    let mut scores = m.forward(&PROMPT, 0, &mut || false).unwrap().unwrap();
    loop {
        let next = sampler.pick(m.scores(&mut scores, draft.row()), &sampling);
        made.push(next);
        if made.len() == n {
            return (made, steps);
        }
        if !draft.push(next) {
            let (ids, pos) = m.step(&draft, n - made.len(), &[]);
            scores = m.forward_each(&ids, pos, &mut || false).unwrap().unwrap();
            draft.computed(ids.clone());
            steps.push(ids);
        }
    }
}

/// Right guesses, wrong ones and both: what Gemma writes is what it writes alone.
#[test]
fn a_drafter_does_not_change_the_text() {
    let d = family("gemma4", "same-text");
    for seed in [None, Some(5), Some(6)] {
        let (want, alone) = write(&mut load(&d, 2), 150, seed);
        for (threads, chunk) in [(1, 64), (3, 1), (4, 1024)] {
            // it knows most of the text
            File::of_text(&d, &[&PROMPT[8..], &want].concat()).put(&d);
            let (got, steps) = write(&mut load_with(&d, threads, chunk), 150, seed);
            assert_eq!(got, want, "seed {seed:?}, {threads} threads");
            assert!(steps.len() < alone.len() * 2 / 3, "seed {seed:?}: {} steps, and {} alone", steps.len(), alone.len());
            // it is sure, and wrong
            File::random(1, 8.0).put(&d);
            let (got, steps) = write(&mut load_with(&d, threads, chunk), 150, seed);
            assert_eq!(got, want, "seed {seed:?}, {threads} threads, wrong guesses");
            assert!(steps.iter().filter(|s| s.len() > 1).count() > steps.len() / 2);
        }
        std::fs::remove_dir_all(d.0.join("drafter")).unwrap();
    }
}

/// Nor what the mobile version writes, whose table of words has 2 bits a value.
#[test]
fn a_drafter_does_not_change_the_mobile_ones_text() {
    let d = mobile("same-text");
    for seed in [None, Some(5)] {
        let (want, _) = write(&mut load(&d, 2), 60, seed);
        File::random_for(256, 1, 8.0).put(&d);
        let (got, steps) = write(&mut load(&d, 3), 60, seed);
        assert_eq!(got, want, "seed {seed:?}");
        assert!(steps.iter().filter(|s| s.len() > 1).count() > steps.len() / 2);
        std::fs::remove_dir_all(d.0.join("drafter")).unwrap();
    }
}

struct Page(Vec<u8>);
impl Sink for Page {
    fn piece(&mut self, bytes: &[u8]) -> phoenix::Result<()> {
        self.0.extend(bytes);
        Ok(())
    }
    fn control(&mut self) -> phoenix::Result<Option<Control>> {
        Ok(None)
    }
}

/// Conversations that take turns, and come back from the disk with the keys that the drafter reads:
/// each answer is that of a new engine without a drafter, after a wrong guess at every step.
#[test]
fn conversations_with_a_drafter() {
    let (d, alone) = (family("gemma4", "served"), family("gemma4", "served-alone"));
    File::random(1, 8.0).put(&d);
    let new = |d: &Edited| {
        let options = Options { ram: 1 << 30, context: 1500, chunk: 32, threads: 2, readers: 2 };
        Engine::new(Model::load(&d.0, &options).unwrap(), Text::load(&d.0).unwrap().into())
    };
    let mut e = new(&d);
    e.shelve(d.0.join("shelf"), 1 << 30);
    let words =
        |n: usize, from: usize| (0..n).map(|i| ["Hi", " there", ",", " all", " of", " you", ". "][(i * i + from) % 7]).collect::<String>();
    let mut talks = [words(190, 1), words(170, 2), words(180, 3)];
    let mut held = 0;
    for turn in 0..4 {
        for (i, talk) in talks.iter_mut().enumerate() {
            let seed = (turn % 2 == 1).then_some(turn as u64);
            let sampling = Sampling { temperature: if seed.is_some() { 1.0 } else { 0.0 }, ..Default::default() };
            let r = Request { prompt: talk, opening: 0, once: 0, max_tokens: 30, sampling, seed, guide: None };
            let (mut got, mut want) = (Page(Vec::new()), Page(Vec::new()));
            let report = e.answer(&r, &mut got).unwrap();
            new(&alone).answer(&r, &mut want).unwrap();
            assert_eq!(got.0, want.0, "turn {turn} of {i}: {} of {} tokens were held", report.held, report.prompt);
            held += report.held;
            *talk += &format!("{}{}", String::from_utf8_lossy(&got.0), words(12, turn));
        }
    }
    assert!(held > 4000, "{held} tokens were held");
}

/// Calls some of the tokens as Gemma 4 calls its own.
fn call(dir: &Edited, names: &[(u32, &str)]) {
    let path = dir.0.join("tokenizer.json");
    let mut t: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for &(id, name) in names {
        let vocab = t["model"]["vocab"].as_object_mut().unwrap();
        let old = vocab.iter().find(|v| *v.1 == id).unwrap().0.clone();
        vocab.remove(&old);
        vocab.insert(name.into(), id.into());
        // no merge makes it, nor is made of it
        let without = |m: &Value| m.as_str().is_some_and(|m| m.replace(' ', "") != old && m.split(' ').all(|part| part != old));
        t["model"]["merges"].as_array_mut().unwrap().retain(without);
        let added = json!({"id": id, "content": name, "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false});
        t["added_tokens"].as_array_mut().unwrap().push(added);
    }
    std::fs::write(path, t.to_string()).unwrap();
}

/// Gemma may leave a blank line before a call, or close a thought that it did not open, and its template writes
/// neither: the call is the one that comes after the text without them, and the next prompt finds it read.
#[test]
fn a_call_comes_right_after_the_text() {
    let cases = [
        ("call", "", "<channel|>\n\n", false),
        ("call-guessed", "", "<channel|>", true),
        ("call-thought", "<|channel>", "<channel|>\n\n", false),
    ];
    for (test, open, left_out, drafter) in cases {
        let d = family("gemma4", test);
        call(&d, &[(3, "<|channel>")]);
        let new = || Engine::new(load(&d, 2), Text::load(&d.0).unwrap().into());
        let ask = |e: &mut Engine, prompt: &str, max_tokens: usize| {
            let r = Request { prompt, opening: 0, once: 0, max_tokens, sampling: Sampling::default(), seed: None, guide: None };
            let mut page = Page(Vec::new());
            let report = e.answer(&r, &mut page).unwrap();
            (String::from_utf8_lossy(&page.0).into_owned(), report)
        };
        // whatever it writes first are a word, what is left out and a call: tokens that are nowhere else
        let writes = |i: usize| {
            let prompt = "Hi there, all of you. ".repeat(i) + open;
            let ids = Text::load(&d.0).unwrap().prompt(&prompt).unwrap();
            let mut m = load(&d, 2);
            let mut scores = m.forward(&ids, 0, &mut || false).unwrap().unwrap();
            let mut made = Vec::new();
            for pos in ids.len()..ids.len() + 12 {
                made.push(likeliest(&scores));
                scores = m.forward(&made[made.len() - 1..], pos, &mut || false).unwrap().unwrap();
            }
            (prompt, ids, made)
        };
        let alone =
            |(_, ids, made): &(String, Vec<u32>, Vec<u32>)| (0..4).all(|i| !ids.contains(&made[i]) && !made[..i].contains(&made[i]));
        let (prompt, ids, made) = (1..9).map(writes).find(alone).unwrap();
        let names = ["Now", "<channel|>", "\n\n", "<|tool_call>"].into_iter().filter(|n| *n != "\n\n" || left_out.contains(n));
        call(&d, &made.iter().copied().zip(names).collect::<Vec<_>>());
        assert_eq!(Text::load(&d.0).unwrap().prompt(&prompt).unwrap(), ids);
        if drafter {
            File::of_text(&d, &[&ids[ids.len() - 1..], &made].concat()).put(&d);
        }
        let mut e = new();
        let (got, r) = ask(&mut e, &prompt, 12);
        let kept = if open.is_empty() { "Now<|tool_call>" } else { "Now<channel|><|tool_call>" };
        let (want, _) = ask(&mut new(), &format!("{prompt}{kept}"), 8);
        let after = got.strip_prefix(&format!("Now{left_out}<|tool_call>")).unwrap();
        assert!(want.len() > 8 && after.starts_with(&want), "{test}: {after:?}, and not {want:?}");
        assert_eq!(r.steps < 12, drafter, "{test}: {} steps", r.steps);
        let (_, r) = ask(&mut e, &format!("{prompt}{kept}<|channel>"), 1);
        assert_eq!(r.held, r.prompt - 1, "{test}: the call was read again");
    }
}

/// Against a plain version, in floats and a product at a time, which was tried first: with the real
/// drafter, its first guess after each token of eight texts by the real Gemma came right 72 times in
/// 100. The weights' 8 bits change what a drafter of random numbers guesses at a few steps, and at a
/// few more on which side of `SURE` its last guess falls.
#[test]
fn guesses_what_a_plain_version_does() {
    let d = family("gemma4", "plain");
    File::random(1, 8.0).put(&d);
    let (_, steps) = write(&mut load(&d, 2), 24, Some(5));
    #[rustfmt::skip]
    let plain: [&[u32]; 23] = [
        &[386, 254, 319], &[418, 402, 149], &[280, 293, 286, 486], &[94, 409, 174], &[274, 3, 69, 443],
        &[184, 375, 44, 392], &[498, 405, 183, 485], &[483, 350, 62], &[355, 271], &[355, 88, 26], &[155, 55],
        &[136, 431, 253, 486], &[428, 409, 55], &[49, 33, 351], &[411, 182], &[164, 201, 402, 115],
        &[408, 406, 402, 115], &[40, 491, 443, 402], &[407, 281, 130], &[261, 504], &[24, 244], &[444, 11], &[14],
    ];
    assert_eq!(steps.len(), plain.len());
    let alike = |got: &[u32], want: &[u32]| got.len().abs_diff(want.len()) < 2 && got.iter().zip(want).all(|(a, b)| a == b);
    let same = steps.iter().zip(plain).filter(|(got, want)| alike(got, want)).count();
    assert!(same >= 20, "{same} of {}: {steps:?}", plain.len());
}

#[test]
fn guesses_only_what_it_is_sure_of() {
    let d = family("gemma4", "sure");
    File::random(1, 0.01).put(&d);
    let (_, steps) = write(&mut load(&d, 2), 40, Some(5));
    assert!(steps.iter().all(|s| s.len() == 1));
    // and no more than are wanted
    File::random(1, 1000.0).put(&d);
    let mut m = load(&d, 2);
    m.forward(&PROMPT, 0, &mut || false).unwrap();
    let mut draft = Draft::new(PROMPT.to_vec());
    draft.push(7);
    assert_eq!([1, 2, 3, 4, 9].map(|left| m.step(&draft, left, &[]).0.len()), [1, 2, 3, 4, 4]);
}

/// 250 tokens, none of them twice, one of others, and `matched` that repeat from the fifth on.
fn repeated(matched: usize) -> Vec<u32> {
    let passage: Vec<u32> = (0..250).map(|i| (i * 211 + 7) % 512).collect();
    [&passage[..], &[1], &passage[5..5 + matched]].concat()
}

/// A passage is copied, many tokens at once, if it guesses the same tokens; but not past the end of
/// the turn. Otherwise its own guesses count.
#[test]
fn copies_what_it_guesses_too() {
    let d = family("gemma4", "copies");
    let step = |matched: usize, left: usize, stops: &[u32]| {
        let (mut m, text) = (load(&d, 2), repeated(matched));
        let (last, before) = text.split_last().unwrap();
        m.forward(before, 0, &mut || false).unwrap();
        let mut draft = Draft::new(before.to_vec());
        draft.push(*last);
        let ids = m.step(&draft, left, stops).0;
        let copied = ids == text[5 + matched - 1..][..ids.len()];
        (ids.len(), copied)
    };
    let text = repeated(100);
    assert_eq!([1, 20, 50].map(|matched| step(matched, 200, &[])), [(1, true), (1 + 19, true), (1 + 31, true)]);
    File::of_text(&d, &text[..250]).put(&d);
    // before 16 repeat, those that it is sure of
    assert_eq!(step(15, 200, &[]), (1 + 3, true));
    assert_eq!([16, 20, 56].map(|matched| step(matched, 200, &[])), [(1 + 15, true), (1 + 23, true), (1 + 95, true)]);
    assert_eq!([1, 2, 6, 40].map(|left| step(56, left, &[])), [(1, true), (2, true), (6, true), (40, true)]);
    // the last of the 56 is the 60th of the text
    assert_eq!([60, 61, 90].map(|end| step(56, 200, &[text[end]])), [(1 + 95, true), (1, true), (1 + 29, true)]);
    // wrong, whether it is sure or not
    File::random(1, 1000.0).put(&d);
    assert_eq!(step(56, 200, &[]), (1 + 3, false));
    File::random(1, 0.01).put(&d);
    assert_eq!(step(56, 200, &[]), (1, true));
}

/// A passage copied up to its middle, and then other tokens: the scores after each token are those of
/// the text read at once, whatever went wrong before.
#[test]
fn a_copy_that_ends_halfway() {
    let d = family("gemma4", "halfway");
    let text = [repeated(150), (0..60).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect()].concat();
    let want = each(&mut load_with(&d, 2, 500), &text, 0);
    File::of_text(&d, &text[..250]).put(&d);
    for threads in [1, 3] {
        let mut m = load_with(&d, threads, 1);
        let (mut draft, mut steps) = (Draft::new(text[..260].to_vec()), Vec::new());
        let mut scores = m.forward(&text[..260], 0, &mut || false).unwrap().unwrap();
        for (i, &next) in text.iter().enumerate().skip(260) {
            assert!(*m.scores(&mut scores, draft.row()) == want[(i - 1) * VOCAB..][..VOCAB], "after {i} tokens");
            if !draft.push(next) {
                let (ids, pos) = m.step(&draft, 180, &[]);
                scores = m.forward_each(&ids, pos, &mut || false).unwrap().unwrap();
                steps.push(ids.len());
                draft.computed(ids);
            }
        }
        assert!(steps.contains(&96) && steps.len() < 80, "{steps:?}");
    }
}

/// The memory it takes is within the limit, or it is left out.
#[test]
fn a_drafter_has_to_fit() {
    let d = family("gemma4", "room");
    let load = |ram| Model::load(&d.0, &Options { ram, context: 600, chunk: 64, threads: 1, readers: 1 }).unwrap();
    assert_eq!(load(1 << 30).drafter(), None);
    let gguf = Gguf::open(&d.0).unwrap();
    assert_eq!(Model::drafter_bytes(&gguf), 0);
    let least = Model::least(&gguf, 600, 64);
    File::random(1, 8.0).put(&d);
    let bytes = Model::drafter_bytes(&gguf);
    // at least its embedding, 8 bits a value and a scale for every 32
    assert!(bytes > (VOCAB * D * 34 / 32) as u64);
    assert_eq!(load(least + bytes).drafter(), Some(0));
    let mut m = load(least + bytes - 7);
    assert_eq!(m.drafter(), Some(7));
    assert!(write(&mut m, 20, None).1.iter().all(|s| s.len() == 1));
}

#[test]
fn a_file_that_is_no_drafter_of_it() {
    let d = family("gemma4", "wrong");
    let fails = |bytes: &[u8], says: &str| {
        put(&d, bytes);
        let e =
            Model::load(&d.0, &Options { ram: 1 << 30, context: 600, chunk: 64, threads: 1, readers: 1 }).err().expect(says).to_string();
        assert!(e.contains(says) && e.contains("model.safetensors"), "{e}");
    };
    let whole = File::random(1, 8.0).bytes();
    fails(b"", "cut short");
    fails(b"nothing of the kind", "safetensors");
    fails(&whole[..whole.len() - 100], "cut short");
    fails(&[&5u64.to_le_bytes()[..], b"[1,2]"].concat(), "safetensors");
    let edited = |edit: &dyn Fn(&mut File)| {
        let mut f = File::random(1, 8.0);
        edit(&mut f);
        f.bytes()
    };
    fails(&edited(&|f| f.tensors.retain(|t| t.0 != "masked_embedding.centroids.weight")), "masked_embedding.centroids.weight");
    fails(&edited(&|f| f.tensors.retain(|t| !t.0.starts_with("model.layers."))), "model.layers.0");
    // of a model with another state
    let half = |f: &mut File| {
        let t = f.tensors.iter_mut().find(|t| t.0 == "pre_projection.weight").unwrap();
        (t.1[1], t.2) = (D, t.2[..D * D].to_vec());
    };
    fails(&edited(&half), "pre_projection.weight");
    fails(&edited(&|f| f.order[3] = f.order[4]), "token_ordering");
    fails(&edited(&|f| f.order[3] = -1), "token_ordering");
    // of heads that are neither the local layers' nor the others'
    let heads = |f: &mut File| {
        let t = f.tensors.iter_mut().find(|t| t.0 == "model.layers.2.self_attn.q_norm.weight").unwrap();
        (t.1[0], t.2) = (8, t.2[..8].to_vec());
    };
    fails(&edited(&heads), "model.layers.2.self_attn");
}
