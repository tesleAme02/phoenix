//! Says whether this machine can run a model, and how well.

use crate::gguf::Gguf;
use crate::model::{Model, Options};
use crate::prompt::Template;
use crate::reader::Reader;
use crate::sys::{self, AlignedBuf};
use crate::text::Text;
use crate::{Error, Result};
use std::path::Path;
use std::sync::mpsc::channel;
use std::time::Instant;

const SAMPLE: u64 = 1 << 30;

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

/// Prints what it finds. False if something keeps the model from running.
pub fn check(dir: Option<&Path>, options: &Options) -> Result<bool> {
    let mut good = true;
    let mut say = |ok: bool, what: String| {
        good &= ok;
        println!("{} {what}", if ok { "ok  " } else { "FAIL" });
    };
    let kind = match () {
        _ if cfg!(target_arch = "aarch64") => "ARM",
        _ if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) => "x86 with AVX2",
        _ => "",
    };
    if kind.is_empty() {
        println!("slow processor: this build has no fast code for it; models run many times slower");
    } else {
        say(true, format!("processor: {kind}, {} fast cores", sys::fast_cores()));
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    println!(
        "{}",
        match crate::metal::works() {
            true =>
                "ok   graphics: the GPU helps to read prompts, for models with weights of Q4_K, Q6_K or BF16, and Google's mobile Gemma 4",
            false => "note graphics: the GPU does not give the processor's numbers, so it is not used",
        }
    );
    println!("ok   memory: {:.1} GB, {:.1} free now", gb(sys::physical_memory()), gb(sys::available_memory()));
    let Some(dir) = dir else {
        println!("Name a model's directory to check it too.");
        return Ok(good);
    };
    let gguf = match Gguf::open(dir) {
        Ok(g) => g,
        Err(e) => {
            say(false, format!("model: {e}"));
            return Ok(false);
        }
    };
    let c = gguf.config();
    let experts = match c.experts {
        0 => "no experts".into(),
        n => format!("{n} experts a layer, {} of them a token", c.top_k),
    };
    say(true, format!("model: {}, {} layers, {experts}, {:.1} GB", c.arch.name(), c.layers, gb(gguf.size())));
    match Text::load(dir).and_then(|_| Template::load(dir)) {
        Ok(Some(_)) => say(true, "tokenizer and chat template".into()),
        Ok(None) => println!("note tokenizer: good; the model has no chat template, so it cannot chat"),
        Err(e) => say(false, format!("tokenizer: {e}")),
    }
    match Model::plan(&gguf, options) {
        Ok(slots) => {
            let held = match c.experts {
                0 => "all of it in memory".into(),
                n => format!("{slots} experts a layer in memory ({:.0} %)", 100.0 * slots as f64 / n as f64),
            };
            say(true, format!("fits in {:.2} GB with {} tokens of context: {held}", gb(options.ram), options.context.min(c.context)));
            match Model::drafter_lacks(&gguf, options) {
                None => {}
                Some(0) => println!("ok   its drafter fits too, and guesses ahead"),
                Some(n) => println!("note its drafter does not fit: it needs {:.2} GB more (--ram)", (gb(n) * 100.0).ceil() / 100.0),
            }
        }
        Err(Error::OutOfMemory(e)) => say(false, e),
        Err(e) => return Err(e),
    }
    if c.experts == 0 {
        // read once, when it starts
        return Ok(good);
    }
    let speed = disk(&gguf)?;
    let slow =
        if speed < 1.0 { ". Under 1 GB/s most of the time goes in waiting: a faster disk helps more than anything else" } else { "" };
    println!("ok   disk: experts are read at {speed:.1} GB/s{slow}");
    Ok(good)
}

/// GB a second, reading as the engine does.
fn disk(g: &Gguf) -> Result<f64> {
    let reader = Reader::new(g.path(), crate::model::READ_THREADS)?;
    let (tx, rx) = channel();
    let c = g.config();
    let (each, all) = (g.slot_bytes(), c.layers * c.experts);
    let n = (SAMPLE / each as u64).clamp(1, all as u64) as usize;
    let mut buffers = (0..2 * crate::model::READ_THREADS).map(|_| AlignedBuf::new(each)).collect::<std::io::Result<Vec<_>>>()?;
    let (start, mut bytes, mut done, mut next) = (Instant::now(), 0, 0, 0);
    while done < n {
        while next < n {
            let Some(buf) = buffers.pop() else { break };
            // apart from each other, as experts are
            let i = next * (all / n);
            let e = g.expert(i / c.experts, i % c.experts);
            reader.submit(e.bytes as u64, e.offset, buf, e.bytes, &tx);
            next += 1;
        }
        let d = rx.recv().expect("a sender is held here");
        d.result?;
        bytes += d.tag;
        done += 1;
        buffers.push(d.buf);
    }
    Ok(bytes as f64 / 1e9 / start.elapsed().as_secs_f64())
}
