//! A tiny model of each family, against what colibri's C engine gives for it, or llama.cpp for Gemma 4.
mod common;
use common::mobile::mobile;
use common::{Edited, family};
use phoenix::draft::Draft;
use phoenix::engine::{Control, Engine, Report, Request, Sink};
use phoenix::model::{Model, Options};
use phoenix::sample::{Sampling, likeliest};
use phoenix::text::Text;
use std::fs::File;
use std::path::{Path, PathBuf};

const PROMPT: [u32; 6] = [3, 11, 29, 7, 41, 19];
/// The last is Gemma 4 as Google's mobile checkpoints have it: its scores are looked at in tests/mobile.rs.
const FAMILIES: [&str; 5] = ["qwen3", "qwen35moe", "qwen35", "gemma4", "mobile"];

fn file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/families").join(name)
}

fn imported(arch: &str, test: &str) -> Edited {
    if arch == "mobile" { mobile(test) } else { family(arch, test) }
}

fn load(dir: &Edited, chunk: usize) -> Model {
    Model::load(&dir.0, &Options { ram: 1 << 30, context: 600, chunk, threads: 2, readers: 2 }).unwrap()
}

fn go(m: &mut Model, ids: &[u32], pos: usize) -> Vec<f32> {
    m.forward(ids, pos, &mut || false).unwrap().unwrap()
}

/// The scores are the C engine's until an activation falls at a rounding tie: there the last bit of
/// a float sends it to another int8, as in tests/parity.rs, and what the DeltaNet layers remember
/// or a tie between two experts carries the difference on. How soon depends on the model.
#[test]
fn the_same_as_the_c_engine() {
    for (arch, steps) in [("qwen3", 9), ("qwen35moe", 9), ("qwen35", 9)] {
        let mut m = load(&imported(arch, "same"), 1024);
        let want = std::fs::read(file(&format!("{arch}.logits"))).unwrap();
        let want: Vec<f32> = want.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let (mut got, mut agree) = (go(&mut m, &PROMPT, 0), 0);
        for (i, want) in want.chunks(512).enumerate() {
            let d = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(d < if i < steps { 1e-5 } else { 1.0 }, "{arch}, step {i}: {d}");
            agree += (likeliest(&got) == likeliest(want)) as usize;
            got = go(&mut m, &[likeliest(want)], PROMPT.len() + i);
        }
        assert!(agree >= 36, "{arch}: {agree} of 40 tokens");
    }
}

/// A prompt is read with the readers, the slow cores among them, and written after with the other
/// threads, whose steps the slow ones would hold back: the same scores as with one team for both.
#[test]
fn prompts_have_threads_of_their_own() {
    for arch in ["qwen35moe", "gemma4"] {
        let d = imported(arch, "readers");
        let ids: Vec<u32> = (0..100u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
        let options = Options { ram: 1 << 30, context: 600, chunk: 64, threads: 2, readers: 3 };
        let (mut m, mut same) = (Model::load(&d.0, &options).unwrap(), load(&d, 64));
        for (from, to, threads) in [(0, 90, 3), (90, 91, 2), (91, 100, 3)] {
            let mut seen = Vec::new();
            let count = &mut || {
                seen.push(rayon::current_num_threads());
                false
            };
            let got = m.forward(&ids[from..to], from, count).unwrap().unwrap();
            assert_eq!(got, go(&mut same, &ids[from..to], from), "{arch}, {} tokens", to - from);
            assert!(!seen.is_empty() && seen.iter().all(|&n| n == threads), "{arch}, {} tokens: {seen:?}", to - from);
        }
    }
}

/// The log-probabilities of llama.cpp b13660 after each prefix of a prompt longer than the window
/// (tests/families/gemma4.py), as near as it leaves them: on the CPU it rounds GELU to f16, the
/// activations of BF16 weights to bf16, and in the attention the queries and the weights to f16,
/// which the M1 adds up in f16 too. They differed by 0.013 after one token, which attends to itself
/// only, and by 0.057 at most; a window one longer, rotating every pair of the global heads, the
/// usual scale of attention or the per-layer table unscaled made it 1.2 to 24.
#[test]
fn gemma4_the_same_as_llama_cpp() {
    const PROMPT: [u32; 9] = [2, 3, 11, 29, 7, 41, 19, 23, 5];
    let want = std::fs::read(file("gemma4.logits")).unwrap();
    let want: Vec<f32> = want.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut m = load(&imported("gemma4", "llama"), 1024);
    let mut scores = m.forward_each(&PROMPT, 0, &mut || false).unwrap().unwrap();
    let got: Vec<f32> = (0..PROMPT.len()).flat_map(|row| m.scores(&mut scores, row).to_vec()).collect();
    assert_eq!(got.len(), want.len());
    for (i, (got, want)) in got.chunks(512).zip(want.chunks(512)).enumerate() {
        let most = got.iter().fold(f32::MIN, |m, &v| m.max(v));
        let sum: f32 = got.iter().map(|v| (v - most).exp()).sum();
        let got: Vec<f32> = got.iter().map(|v| v - most - sum.ln()).collect();
        let d = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(d < 0.1, "after {} tokens: {d}", i + 1);
        assert_eq!(likeliest(&got), likeliest(want), "after {} tokens", i + 1);
    }
}

fn long(n: u32) -> Vec<u32> {
    (0..n).map(|i| (i * i * 7 + i * 13 + 5) % 400).collect()
}

#[test]
fn parts_do_not_change_the_scores() {
    for arch in FAMILIES {
        let dir = imported(arch, "parts");
        let want = go(&mut load(&dir, 1024), &long(50), 0);
        for chunk in [1, 2, 3, 7, 49] {
            assert_eq!(go(&mut load(&dir, chunk), &long(50), 0), want, "{arch} in parts of {chunk}");
        }
    }
}

#[test]
fn going_back() {
    let (text, other) = (long(60), long(90)[60..].to_vec());
    for arch in FAMILIES {
        let dir = imported(arch, "back");
        let fresh = |ids: &[u32]| go(&mut load(&dir, 1024), ids, 0);
        let mut m = load(&dir, 1024);
        let one_way = m.one_way();
        go(&mut m, &text[..40], 0);
        m.keep();
        go(&mut m, &text[40..], 40);
        // where it is, it costs nothing
        assert_eq!((m.reach(&m.place(60), 60), m.rewind(60)), (60, 60));
        // between the copy and here
        let reach = m.reach(&m.place(60), 50);
        let at = m.rewind(50);
        assert_eq!(at, reach);
        assert_eq!(at, if one_way { 40 } else { 50 });
        let whole = [&text[..at], &other].concat();
        assert_eq!(go(&mut m, &other, at), fresh(&whole), "{arch} from {at}");
        // a step that does not end leaves the copy good
        let mut layers = 0;
        let stopped = m.forward(&other, whole.len(), &mut || {
            layers += 1;
            layers == 4
        });
        assert!(stopped.unwrap().is_none());
        assert!(!one_way || m.forward(&other, whole.len(), &mut || false).is_err(), "{arch} went on from half a step");
        let at = m.rewind(whole.len());
        assert_eq!(at, if one_way { 40 } else { whole.len() });
        assert_eq!(go(&mut m, &text[40..45], at), fresh(&[&whole[..at], &text[40..45]].concat()));
        // before the copy: from the start
        let reach = m.reach(&m.place(at + 5), 10);
        let at = m.rewind(10);
        assert_eq!(at, reach);
        assert_eq!(at, if one_way { 0 } else { 10 });
        assert_eq!(go(&mut m, &text[at..30], at), fresh(&text[..30]));
    }
}

/// However many guesses of a step turn out to be right, the scores after them and after what follows are those of a token
/// at a time, to the bit: also where the memory of the conversation cannot go back.
#[test]
fn guesses_leave_no_trace() {
    let text = long(60);
    for arch in FAMILIES {
        let dir = imported(arch, "guesses");
        let mut m = load(&dir, 1024);
        go(&mut m, &text[..20], 0);
        // after the first 21 tokens, the first 22...
        let want: Vec<_> = (20..60).map(|i| go(&mut m, &text[i..=i], i)).collect();
        let mut m = load(&dir, 1024);
        go(&mut m, &text[..20], 0);
        let mut at = 20;
        for (guesses, right) in [(4, 4), (4, 2), (5, 0), (0, 0), (1, 1), (9, 3), (0, 0), (3, 3), (4, 3)] {
            let mut ids = text[at..=at + guesses].to_vec();
            ids[1 + right..].iter_mut().for_each(|id| *id = (*id + 1) % 400);
            let mut scores = m.forward_each(&ids, at, &mut || false).unwrap().unwrap();
            for row in 0..=right {
                assert_eq!(m.scores(&mut scores, row), want[at - 20 + row], "{arch}: {right} of {guesses} guesses after {at}");
            }
            at += 1 + right;
        }
        // the text ends after two of the three guesses that were right, and the next one goes on from there
        at -= 1;
        assert_eq!(m.rewind(at), at, "{arch}");
        let file = File::options().read(true).write(true).create(true).truncate(true).open(dir.0.join("saved")).unwrap();
        let place = m.place(at);
        m.save(&file, 0).unwrap();
        assert_eq!(go(&mut m, &text[at..], at), want[39], "{arch} from {at}");
        // nor do they count once another conversation is taken up, or a step does not end
        let refused = |m: &mut Model, at: usize| !m.one_way() || m.forward(&text[..1], at, &mut || false).is_err();
        m.forward_each(&text[..5], 60, &mut || false).unwrap().unwrap();
        m.restore(&file, &place, at, 0).unwrap();
        assert!(refused(&mut m, at + 1), "{arch}");
        assert_eq!(go(&mut m, &text[at..], at), want[39], "{arch} from {at} again");
        m.forward_each(&text[..5], 60, &mut || false).unwrap().unwrap();
        assert!(m.forward(&text[..1], 61, &mut || true).unwrap().is_none());
        assert!(refused(&mut m, 2), "{arch}");
    }
}

/// A guess costs little when no expert comes from the disk for it, and then a shorter match is enough.
#[test]
fn what_is_in_memory_copies_sooner() {
    for arch in FAMILIES {
        let m = load(&imported(arch, "sooner"), 2);
        let guesses = |matched: u32| m.step(&Draft::new((0..60).chain([99]).chain(5..5 + matched).collect()), 50, &[]).0.len() - 1;
        let least = if arch == "qwen35moe" { 12 } else { 2 };
        assert_eq!([least - 1, least, least + 1].map(guesses), [0, 1, 2], "{arch}");
    }
}

#[derive(Default)]
struct Page {
    text: Vec<u8>,
    /// Layers after which it asks to end.
    patience: Option<usize>,
    steps: usize,
}
impl Sink for Page {
    fn piece(&mut self, bytes: &[u8]) -> phoenix::Result<()> {
        self.text.extend(bytes);
        Ok(())
    }
    fn control(&mut self) -> phoenix::Result<Option<Control>> {
        self.steps += 1;
        Ok(self.patience.filter(|p| self.steps > *p).map(|_| Control::Cancel))
    }
}

/// Every answer is what a new engine gives, whatever happened before.
#[test]
fn conversations_leave_nothing_behind() {
    let words =
        |n: usize, from: usize| (0..n).map(|i| ["Hi", " there", ",", " all", " of", " you", ". "][(i * i + from) % 7]).collect::<String>();
    let (first, other) = (words(60, 0), words(45, 3));
    for arch in FAMILIES {
        let dir = imported(arch, "turns");
        let new = || Engine::new(load(&dir, 32), Text::load(&dir.0).unwrap().into());
        let ask = |e: &mut Engine, prompt: &str, patience| {
            let mut page = Page { patience, ..Default::default() };
            let r = e
                .answer(
                    &Request { prompt, opening: 0, once: 0, max_tokens: 20, sampling: Sampling::default(), seed: None, guide: None },
                    &mut page,
                )
                .unwrap();
            (String::from_utf8_lossy(&page.text).into_owned(), r)
        };
        let mut e = new();
        let (answer, r) = ask(&mut e, &first, None);
        assert_eq!(answer, ask(&mut new(), &first, None).0);
        // the next turn, with the answer written as it was, and then another way
        for next in [format!("{first}{answer} and more"), format!("{first}and not that but more"), other.clone(), first.clone()] {
            // cancelled in the prompt, and in the answer
            for patience in [3, 8 * (r.prompt / 32 + 4)] {
                ask(&mut e, &next, Some(patience));
            }
            assert_eq!(ask(&mut e, &next, None).0, ask(&mut new(), &next, None).0, "{arch}: {next}");
        }
        // what is known is not read again: 16 tokens of the prompt at most
        let mut page = Page::default();
        e.answer(
            &Request { prompt: &first, opening: 0, once: 0, max_tokens: 1, sampling: Sampling::default(), seed: None, guide: None },
            &mut page,
        )
        .unwrap();
        assert!(page.steps <= 8, "{arch}: {} layers", page.steps);
    }
}

/// A sink that wants no more than some pieces.
struct Enough(usize);
impl Sink for Enough {
    fn piece(&mut self, _: &[u8]) -> phoenix::Result<()> {
        self.0 = self.0.saturating_sub(1);
        Ok(())
    }
    fn control(&mut self) -> phoenix::Result<Option<Control>> {
        Ok((self.0 == 0).then_some(Control::Stop))
    }
}

/// Also where the next tokens were guessed already, and right.
#[test]
fn an_answer_ends_where_it_is_told_to() {
    let dir = imported("qwen3", "ends");
    let mut e = Engine::new(load(&dir, 32), Text::load(&dir.0).unwrap().into());
    let mut made = |pieces| {
        let request =
            Request { prompt: "Hi there", opening: 0, once: 0, max_tokens: 60, sampling: Sampling::default(), seed: None, guide: None };
        let r = e.answer(&request, &mut Enough(pieces)).unwrap();
        (r.made, r.steps)
    };
    let (all, steps) = made(1000);
    assert!(all == 60 && steps < 50, "{steps} steps for {all} tokens");
    assert_eq!((1..60).map(|pieces| made(pieces).0).collect::<Vec<_>>(), (1..60).collect::<Vec<_>>());
}

/// An engine that keeps on disk what others displace, in a directory that is not there yet.
struct Shelved {
    dir: Edited,
    engine: Engine,
}

impl Shelved {
    fn new(arch: &str, test: &str, most: impl Fn(&Model) -> u64) -> Shelved {
        let dir = imported(arch, test);
        let mut engine = Shelved::fresh(&dir);
        let most = most(&engine.model);
        engine.shelve(dir.0.join("shelf"), most);
        Shelved { dir, engine }
    }
    fn fresh(dir: &Edited) -> Engine {
        let options = Options { ram: 1 << 30, context: 1500, chunk: 32, threads: 2, readers: 2 };
        Engine::new(Model::load(&dir.0, &options).unwrap(), Text::load(&dir.0).unwrap().into())
    }
    fn wrote(&self) -> bool {
        self.dir.0.join("shelf").exists()
    }
    fn ask(&mut self, prompt: &str) -> (String, Report) {
        self.ask_with(prompt, 0, 0)
    }
    /// The answer has to be that of a new engine.
    fn ask_with(&mut self, prompt: &str, opening: usize, once: usize) -> (String, Report) {
        let request = Request { prompt, opening, once, max_tokens: 12, sampling: Sampling::default(), seed: None, guide: None };
        let (mut page, mut other) = (Page::default(), Page::default());
        let r = self.engine.answer(&request, &mut page).unwrap();
        Shelved::fresh(&self.dir).answer(&request, &mut other).unwrap();
        assert_eq!(page.text, other.text, "{} of {} tokens were held", r.held, r.prompt);
        (String::from_utf8_lossy(&page.text).into_owned(), r)
    }
}

/// Another text for each `which`, always the same.
fn words(n: usize, which: usize) -> String {
    let word = |i: usize| ((i * 64 + which + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
    (0..n).map(|i| ["Hi", " there", ",", " all", " of", " you", ". "][word(i) as usize % 7]).collect()
}

/// Three that take turns. That they would come back cannot be known until the first one does: by
/// then it is lost, and so is the second.
#[test]
fn conversations_come_back() {
    for arch in FAMILIES {
        let mut s = Shelved::new(arch, "shelf", |_| 1 << 30);
        let (mut talks, mut last) = ([words(190, 1), words(170, 2), words(180, 3)], [0; 3]);
        for turn in 0..5 {
            for i in 0..3 {
                let (answer, r) = s.ask(&talks[i]);
                match (turn, i) {
                    (0, _) | (1, 0..=1) => assert!(r.held < 16, "{arch}: {}", r.held),
                    // all that it read the last time, but for its end
                    _ => assert!(r.held + 16 >= last[i], "{arch}, turn {turn} of {i}: {} of {}", r.held, last[i]),
                }
                last[i] = r.prompt;
                // as it was written, and as templates write the answers before
                talks[i] += &if turn % 2 == 0 { format!("{answer}{}", words(12, turn)) } else { words(15, turn + 4) };
            }
        }
        // back to an earlier turn, and then on from there
        let earlier = talks[1][..talks[1].len() - 60].to_string();
        s.ask(&earlier);
        for talk in &talks {
            s.ask(talk);
        }
    }
}

/// What a prompt says for its own answer only, at its end, does not make the next one read again
/// what came before, nor forgets that the conversation goes on.
#[test]
fn what_is_said_once() {
    for arch in FAMILIES {
        let mut s = Shelved::new(arch, "note", |_| 1 << 30);
        let text = Text::load(&s.dir.0).unwrap();
        let (mut talks, mut last) = ([words(190, 1), words(170, 2)], [0; 2]);
        for turn in 0..5 {
            for i in 0..2 {
                let note = words(40, 90 + turn);
                let (answer, r) = s.ask_with(&format!("{}{note}", talks[i]), 0, note.len());
                assert!((turn, i) < (2, 0) || r.held + 18 >= last[i], "{arch}, turn {turn} of {i}: {} of {}", r.held, last[i]);
                last[i] = text.encode(&talks[i]).unwrap().len();
                talks[i] += &format!("{answer}{}", words(12, turn));
            }
        }
    }
}

/// The same instructions and tools before each task.
#[test]
fn beginnings_are_kept_too() {
    for (arch, mark) in FAMILIES.into_iter().flat_map(|arch| [(arch, "<|endoftext|>"), (arch, "")]) {
        let mut s = Shelved::new(arch, "beginning", |_| 1 << 30);
        let start = words(200, 5) + mark;
        let mut read = |i: usize| {
            // another conversation in between
            s.ask(&words(160, 11 + i));
            s.ask(&format!("{start}{}", words(10 + i, i))).1.held
        };
        assert!(read(1) < 16 && read(2) < 16);
        for i in 3..6 {
            let held = read(i);
            assert!(held > 380, "{arch}: {held} tokens were held");
        }
    }
}

/// Told where the instructions end, a model that could not go back to them has them for the second
/// conversation already.
#[test]
fn instructions_are_read_once() {
    for arch in FAMILIES {
        let mut s = Shelved::new(arch, "instructions", |_| 1 << 30);
        let (back, mut others) = (s.engine.model.goes_back(), 40..);
        // the tasks of one agent, and in between something else
        let mut held = |agent: usize, task: usize| {
            let start = words(200, agent) + "<|endoftext|>";
            let held = s.ask_with(&(start.clone() + &words(20, task)), start.len(), 0).1.held;
            s.ask(&words(160, others.next().unwrap()));
            held
        };
        assert!(held(1, 11) < 16);
        if !back {
            let n = held(1, 12);
            assert!(n > 380, "{arch}: {n} tokens were held");
        }
        // a program that says something else each time stops writing: these are the last ones
        for agent in 2..9 {
            assert!(held(agent, 20) < 16);
        }
        assert_eq!((held(2, 30) > 380, held(8, 30) > 380), (!back, false), "{arch}");
        assert!(held(8, 31) > 380, "{arch}: as without being told");
    }
}

/// Of instructions that change half way, what several share is kept as well.
#[test]
fn instructions_that_change() {
    for arch in FAMILIES {
        let mut s = Shelved::new(arch, "change", |_| 1 << 30);
        for i in 0..3 {
            let start = format!("{}<|endoftext|>{}<|endoftext|>", words(200, 1), words(200, 10 + i));
            let held = s.ask_with(&(start.clone() + &words(10, 20 + i)), start.len(), 0).1.held;
            assert_eq!(held > 380, i == 2, "{arch}, {i}: {held} tokens were held");
            s.ask(&words(160, 30 + i));
        }
    }
}

/// A part of the prompt more would ask for the experts of a few tokens apart.
#[test]
fn to_keep_the_instructions_takes_no_longer() {
    for arch in ["qwen35moe", "qwen35"] {
        let start = words(200, 1) + "<|endoftext|>";
        let steps = |opening| {
            // Windows does not remove the files that the first one still has open
            let mut s = Shelved::new(arch, &format!("quick-{opening}"), |_| 1 << 30);
            let (prompt, mut page) = (start.clone() + &words(10, 2), Page::default());
            let sampling = Sampling::default();
            let request = Request { prompt: &prompt, opening, once: 0, max_tokens: 1, sampling, seed: None, guide: None };
            s.engine.answer(&request, &mut page).unwrap();
            assert_eq!(s.wrote(), opening > 0);
            page.steps
        };
        assert_eq!(steps(start.len()), steps(0), "{arch}");
    }
}

/// A disk wears out: what nobody comes back for is not written.
#[test]
fn prompts_that_come_once_write_nothing() {
    for arch in FAMILIES {
        let mut s = Shelved::new(arch, "once", |_| 1 << 30);
        for i in 0..6 {
            s.ask(&words(170 + i, i));
        }
        assert!(!s.wrote(), "{arch}");
    }
}

#[test]
fn a_shelf_has_an_end() {
    for arch in FAMILIES {
        // one conversation at a time
        let mut s = Shelved::new(arch, "end", |m| m.file_bytes(700) + 1);
        for turn in 0..3 {
            for i in 1..4 {
                s.ask(&(words(180, i) + &words(8 * turn, i + 3)));
                assert!(s.engine.shelved() <= s.engine.model.file_bytes(700) + 1);
            }
        }
        assert!(s.wrote(), "{arch}");
        // none
        let mut s = Shelved::new(arch, "none", |m| m.file_bytes(10));
        for turn in 0..3 {
            for i in 1..3 {
                s.ask(&(words(180, i) + &words(8 * turn, i + 3)));
            }
        }
        assert!(!s.wrote(), "{arch}");
        // a place that is no directory
        let mut s = Shelved::new(arch, "broken", |_| 1 << 30);
        std::fs::write(s.dir.0.join("shelf"), "").unwrap();
        for turn in 0..3 {
            for i in 1..3 {
                s.ask(&(words(180, i) + &words(8 * turn, i + 3)));
            }
        }
        assert_eq!(s.engine.shelved(), 0);
    }
}

#[test]
fn a_dense_model_needs_all_of_itself() {
    let dir = imported("qwen3", "ram");
    let e = Model::load(&dir.0, &Options { ram: 50 << 20, context: 600, chunk: 32, threads: 1, readers: 1 }).err().unwrap();
    assert!(e.to_string().contains("this model needs"), "{e}");
}

#[test]
fn the_doctor_knows_them_all() {
    for arch in FAMILIES {
        let dir = imported(arch, "doctor");
        let options = |ram| Options { ram, context: 600, chunk: 32, threads: 1, readers: 1 };
        assert!(phoenix::doctor::check(Some(&dir.0), &options(1 << 30)).unwrap(), "{arch}");
        assert!(!phoenix::doctor::check(Some(&dir.0), &options(1 << 20)).unwrap(), "{arch}");
    }
}
