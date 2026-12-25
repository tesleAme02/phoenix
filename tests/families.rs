//! A tiny model of each family, against what colibri's C engine gives for it, or llama.cpp for Gemma 4.
use phoenix::engine::{Control, Engine, Request, Sink};
use phoenix::import::import;
use phoenix::model::{Model, Options};
use phoenix::sample::{Sampling, likeliest};
use phoenix::text::Text;
use std::path::{Path, PathBuf};

const PROMPT: [u32; 6] = [3, 11, 29, 7, 41, 19];
const FAMILIES: [&str; 4] = ["qwen3", "qwen35moe", "qwen35", "gemma4"];

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/families").join(name)
}

fn imported(arch: &str, test: &str) -> Dir {
    let dir = std::env::temp_dir().join(format!("phoenix-{}-{test}-{arch}", std::process::id()));
    import(&file(&format!("{arch}.gguf")), &dir, |_, _| ()).unwrap();
    Dir(dir)
}

fn load(dir: &Dir, chunk: usize) -> Model {
    Model::load(&dir.0, &Options { ram: 1 << 30, context: 600, chunk, threads: 2 }).unwrap()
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
    let got = m.forward_each(&PROMPT, 0, &mut || false).unwrap().unwrap();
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
        assert_eq!(m.rewind(60), 60);
        // between the copy and here
        let at = m.rewind(50);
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
        let at = m.rewind(10);
        assert_eq!(at, if one_way { 0 } else { 10 });
        assert_eq!(go(&mut m, &text[at..30], at), fresh(&text[..30]));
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
            let r =
                e.answer(&Request { prompt, max_tokens: 20, sampling: Sampling::default(), seed: None, guide: None }, &mut page).unwrap();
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
        e.answer(&Request { prompt: &first, max_tokens: 1, sampling: Sampling::default(), seed: None, guide: None }, &mut page).unwrap();
        assert!(page.steps <= 8, "{arch}: {} layers", page.steps);
    }
}

#[test]
fn a_dense_model_needs_all_of_itself() {
    let dir = imported("qwen3", "ram");
    let e = Model::load(&dir.0, &Options { ram: 100 << 20, context: 600, chunk: 32, threads: 1 }).err().unwrap();
    assert!(e.to_string().contains("this model needs"), "{e}");
}

#[test]
fn the_doctor_knows_them_all() {
    for arch in FAMILIES {
        let dir = imported(arch, "doctor");
        let options = |ram| Options { ram, context: 600, chunk: 32, threads: 1 };
        assert!(phoenix::doctor::check(Some(&dir.0), &options(1 << 30)).unwrap(), "{arch}");
        assert!(!phoenix::doctor::check(Some(&dir.0), &options(1 << 20)).unwrap(), "{arch}");
    }
}
