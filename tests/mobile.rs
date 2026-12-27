//! Gemma 4 as Google's mobile checkpoints have it: whole weights of 4, 8 and 2 bits, and activations
//! rounded with fixed scales.
mod common;
use common::mobile::{Tensor, mobile, write};
use common::{Edited, each, empty};
use phoenix::import::import;
use phoenix::model::{Model, Options};
use phoenix::prompt::Template;
use phoenix::sample::likeliest;
use phoenix::text::Text;
use std::path::PathBuf;
use std::process::Command;

fn load(dir: &Edited, chunk: usize, threads: usize) -> Model {
    Model::load(&dir.0, &Options { ram: 1 << 30, context: 600, chunk, threads, readers: threads }).unwrap()
}

/// The scores after each of nine tokens are those of a pass of its own in plain Python, from the formulas
/// of transformers: tests/families/gemma4-mobile.py. One whole number that fell on the other side would
/// change them by more.
#[test]
fn the_scores_of_the_formulas() {
    const PROMPT: [u32; 9] = [2, 3, 11, 29, 7, 41, 19, 23, 5];
    let want: Vec<f32> =
        include_bytes!("families/gemma4-mobile.logits").chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let got = each(&mut load(&mobile("scores"), 9, 2), &PROMPT, 0);
    assert_eq!(got.len(), want.len());
    for (i, (got, want)) in got.chunks(512).zip(want.chunks(512)).enumerate() {
        let far = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(far < 1e-3, "after {} tokens: {far}", i + 1);
        assert_eq!(likeliest(got), likeliest(want), "after {} tokens", i + 1);
    }
}

/// Whatever the parts of a prompt, and the threads: the same bits.
#[test]
fn parts_and_threads_change_nothing() {
    let d = mobile("parts");
    let ids: Vec<u32> = (0..300u32).map(|i| (i * i * 7 + i * 13 + 5) % 512).collect();
    let want = each(&mut load(&d, 300, 2), &ids, 0);
    for threads in [1, 3, 4] {
        let (mut m, mut pos, mut sizes) = (load(&d, 64, threads), 0, (1..=9).chain([64]).cycle());
        while pos < ids.len() {
            let part = &ids[pos..ids.len().min(pos + sizes.next().unwrap())];
            let got = each(&mut m, part, pos);
            assert!(got == want[pos * 512..][..got.len()], "{} tokens after {pos}, {threads} threads", part.len());
            pos += part.len();
        }
    }
}

#[test]
fn the_other_files() {
    let d = mobile("files");
    let text = Text::load(&d.0).unwrap();
    // those that the model writes for the program to see are text; those that only end a turn are not
    let shown = ["<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>", "<|channel>", "<channel|>"];
    for name in shown.into_iter().chain(["<bos>", "<turn|>", "<|turn>"]) {
        let ids = text.encode(name).unwrap();
        assert_eq!((ids.len(), text.is_special(ids[0])), (1, !shown.contains(&name)), "{name}");
    }
    assert_eq!(text.stops(), [1, 9, 12]);
    assert_eq!(text.prompt("the hello\n\n").unwrap()[0], 2);
    let same = Text::load(&common::family("gemma4", "files-gguf").0).unwrap();
    for t in ["the hello\n\n", " a  at the\ntea <|turn>", "ñ"] {
        assert_eq!(text.encode(t).unwrap(), same.encode(t).unwrap(), "{t:?}");
    }
    let talk = [serde_json::json!({"role": "user", "content": "hello"})];
    assert_eq!(Template::load(&d.0).unwrap().unwrap().render(&talk, None, true, false).unwrap(), "<bos>hello");
}

/// What the command makes has files with the names of those that it reads: it wants another directory.
#[test]
fn the_command_does_not_write_over_its_source() {
    let (from, to) = (empty("command-hf"), empty("command"));
    write(&from.0, |_, _| ());
    let phoenix = |args: &[&PathBuf]| Command::new(env!("CARGO_BIN_EXE_phoenix")).arg("import").args(args).output().unwrap();
    let files = || {
        ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"].map(|f| std::fs::read(from.0.join(f)).unwrap())
    };
    let before = files();
    for args in [&[&from.0][..], &[&from.0, &from.0.join(".")]] {
        let o = phoenix(args);
        let said = String::from_utf8(o.stderr).unwrap();
        assert!(!o.status.success() && said.contains("directory"), "{said}");
        assert!(files() == before && !from.0.join("gguf.json").exists());
    }
    assert!(phoenix(&[&from.0, &to.0]).status.success());
    assert!(to.0.join("gguf.json").exists() && files() == before);
}

/// What it does not take, it says, and leaves no model behind.
#[test]
fn what_is_not_one_of_these() {
    let attempt = |test: &str, edit: fn(&mut serde_json::Value, &mut Vec<Tensor>)| {
        let (from, to) = (empty(&format!("{test}-not-hf")), empty(&format!("{test}-not")));
        write(&from.0, edit);
        let e = import(&from.0, &to.0, |_, _| ()).unwrap_err().to_string();
        assert!(!to.0.join("gguf.json").exists() && !to.0.join("model.colibri.gguf.tmp").exists(), "{e}");
        e
    };
    let e = attempt("plain", |c, _| c["quantization_config"] = serde_json::Value::Null);
    assert!(e.contains("GGUF"), "{e}");
    let e = attempt("lacking", |_, t| t.retain(|t| !t.0.ends_with("layers.2.mlp.up_proj.weight")));
    assert!(e.contains("layers.2.mlp.up_proj.weight"), "{e}");
    let e = attempt("output", |_, t| t.iter_mut().find(|t| t.0 == "lm_head.weight").unwrap().3[77] ^= 1);
    assert!(e.contains("lm_head"), "{e}");
    let e = attempt("scale", |_, t| t.iter_mut().find(|t| t.0.ends_with("3.self_attn.o_proj.output_activation_scale")).unwrap().3.fill(0));
    assert!(e.contains("layers.3.self_attn.o_proj"), "{e}");
    let e = attempt("bits", |_, t| {
        let t = t.iter_mut().find(|t| t.0.ends_with("layers.1.mlp.gate_proj.weight")).unwrap();
        (t.2, t.3) = (vec![320, 64], t.3[..320 * 64].to_vec());
    });
    assert!(e.contains("layers.1.mlp.gate_proj"), "{e}");
}
