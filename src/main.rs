use colibri_rs::draft::Draft;
use colibri_rs::model::{Model, Options};
use colibri_rs::sample::likeliest;
use colibri_rs::text::Text;
use colibri_rs::{Error, Result, serve, sys};
use std::io::{BufReader, Write};
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "usage: colibri-rs <model directory> --prompt <file> [--tokens N] [--ram GB] [--context N] [--threads N] [--chunk N]
Continues the file's text, picking the likeliest token, and reports the speed.
To serve it: COLI_ENGINE=<this program> coli serve --model <model directory> --ram GB
The model comes from: coli import <model.gguf> <directory> --mode copy";

fn main() {
    let served = std::env::var("SERVE").is_ok_and(|v| v == "1");
    if let Err(e) = if served { run_server() } else { run() } {
        eprintln!("colibri-rs: {e}");
        std::process::exit(1);
    }
}

/// As colibri starts an engine: the settings are in the environment.
fn run_server() -> Result<()> {
    let load = || {
        let set = |name| std::env::var(name).ok().filter(|v| !v.is_empty());
        let bad = |name| Error::Format(format!("{name} is not a number"));
        if set("SERVE_BATCH").as_deref() != Some("1") {
            return Err(Error::Unsupported("this engine needs SERVE_BATCH=1: use coli serve or coli chat".into()));
        }
        let dir = PathBuf::from(set("SNAP").ok_or_else(|| Error::Format("SNAP does not name a model directory".into()))?);
        let mut o = Options { context: 8192, ..Options::default() };
        match set("RAM_GB").filter(|v| v != "auto").map(|v| v.parse::<f64>().map_err(|_| bad("RAM_GB"))).transpose()? {
            Some(gb) if gb > 0.0 => o.ram = (gb * 1e9) as u64,
            _ => {}
        }
        // the name colibri has for this family's context
        if let Some(n) = set("Q36_MAXT") {
            o.context = n.parse().map_err(|_| bad("Q36_MAXT"))?;
        }
        let slots = set("KV_SLOTS").map_or(Ok(1), |v| v.parse().map_err(|_| bad("KV_SLOTS")))?;
        let model = Model::load(&dir, &o)?;
        // coli's first argument is a cache size from its own plan, which is for the C engine
        eprintln!(
            "colibri-rs: {} experts a layer in {:.2} GB, {} tokens of context, {} threads (--ram and --ctx set them, not --cap)",
            model.slots(),
            o.ram as f64 / 1e9,
            model.context(),
            o.threads
        );
        Ok((model, Text::load(&dir)?, slots))
    };
    match load() {
        Ok((model, text, slots)) => serve::serve(model, text, slots, BufReader::new(std::io::stdin()), std::io::stdout()),
        Err(e) => {
            let kind = match e {
                Error::Io(_) => "io",
                Error::Format(_) => "format",
                Error::Unsupported(_) => "unsupported",
                Error::OutOfMemory(_) => "nomem",
            };
            println!("LOAD_FAIL kind={kind} {}", e.to_string().replace('\n', " "));
            Err(e)
        }
    }
}

fn run() -> Result<()> {
    let usage = || Error::Format(USAGE.into());
    let mut args = std::env::args().skip(1);
    let (mut dir, mut prompt, mut tokens, mut o) = (None, None, 64usize, Options::default());
    while let Some(a) = args.next() {
        if !a.starts_with("--") {
            dir = Some(PathBuf::from(a));
            continue;
        }
        let v = args.next().ok_or_else(usage)?;
        let n = || v.parse::<usize>().map_err(|_| usage());
        match a.as_str() {
            "--prompt" => prompt = Some(PathBuf::from(v)),
            "--tokens" => tokens = n()?,
            "--ram" => o.ram = (v.parse::<f64>().map_err(|_| usage())? * 1e9) as u64,
            "--context" => o.context = n()?,
            "--threads" => o.threads = n()?,
            "--chunk" => o.chunk = n()?,
            _ => return Err(usage()),
        }
    }
    let (dir, prompt) = (dir.ok_or_else(usage)?, prompt.ok_or_else(usage)?);

    let start = Instant::now();
    let text = Text::load(&dir)?;
    let ids = text.encode(&std::fs::read_to_string(prompt)?)?;
    let mut model = Model::load(&dir, &o)?;
    eprintln!("loaded in {:.1} s: {} experts a layer, {} threads", start.elapsed().as_secs_f64(), model.slots(), o.threads);

    let start = Instant::now();
    let mut scores = model.forward(&ids, 0, &mut || false)?.unwrap_or_default();
    let first = start.elapsed().as_secs_f64();
    let (read, start) = (model.stats(), Instant::now());
    let (mut made, mut steps) = (0, 0);
    let mut draft = Draft::new(ids.clone());
    let vocab = model.config().vocab;
    let tokens = tokens.min(model.context() + 1 - ids.len());
    let mut out = std::io::stdout().lock();
    loop {
        let next = likeliest(&scores[draft.row() * vocab..][..vocab]);
        if text.stops().contains(&next) {
            break;
        }
        out.write_all(text.piece(next))?;
        out.flush()?;
        made += 1;
        if made == tokens {
            break;
        }
        if !draft.push(next) {
            let (step, pos) = draft.step(tokens - made);
            scores = model.forward_each(&step, pos, &mut || false)?.unwrap_or_default();
            draft.computed(step);
            steps += 1;
        }
    }
    let (t, s) = (start.elapsed().as_secs_f64(), model.stats());
    let after = made.saturating_sub(1).max(1) as f64;
    let (hits, misses) = (s.hits - read.hits, s.misses - read.misses);
    eprintln!(
        "\nprompt: {} tokens in {first:.2} s ({:.1} tok/s), {:.1} GB read, {:.1} s of it waiting\n\
         decode: {:.2} tok/s, {:.0} ms a token ({:.0} waiting for the disk), {:.1} % hits, {:.0} MB read a token, {steps} steps\n\
         peak memory: {:.2} GB",
        ids.len(),
        ids.len() as f64 / first,
        read.bytes as f64 / 1e9,
        read.wait.as_secs_f64(),
        after / t,
        t * 1e3 / after,
        (s.wait - read.wait).as_secs_f64() * 1e3 / after,
        100.0 * hits as f64 / (hits + misses).max(1) as f64,
        (s.bytes - read.bytes) as f64 / 1e6 / after,
        sys::peak_memory() as f64 / 1e9,
    );
    Ok(())
}
