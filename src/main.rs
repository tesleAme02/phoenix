use colibri_rs::model::{Model, Options};
use colibri_rs::text::Text;
use colibri_rs::{Error, Result, sys};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

const USAGE: &str = "usage: colibri-rs <model directory> --prompt <file> [--tokens N] [--ram GB] [--context N] [--threads N] [--chunk N]
Continues the file's text, picking the likeliest token, and reports the speed.
The model comes from: coli import <model.gguf> <directory> --mode copy";

fn main() {
    if let Err(e) = run() {
        eprintln!("colibri-rs: {e}");
        std::process::exit(1);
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
    let mut made = 0;
    let mut out = std::io::stdout().lock();
    loop {
        let next = (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(b.cmp(&a))).unwrap_or(0) as u32;
        if text.stops().contains(&next) {
            break;
        }
        out.write_all(text.piece(next))?;
        out.flush()?;
        made += 1;
        if made == tokens || ids.len() + made > model.context() {
            break;
        }
        scores = model.forward(&[next], ids.len() + made - 1, &mut || false)?.unwrap_or_default();
    }
    let (t, s) = (start.elapsed().as_secs_f64(), model.stats());
    let steps = made.saturating_sub(1).max(1) as f64;
    let (hits, misses) = (s.hits - read.hits, s.misses - read.misses);
    eprintln!(
        "\nprompt: {} tokens in {first:.2} s ({:.1} tok/s), {:.1} GB read, {:.1} s of it waiting\n\
         decode: {:.2} tok/s, {:.0} ms a token ({:.0} waiting for the disk), {:.1} % hits, {:.0} MB read a token\n\
         peak memory: {:.2} GB",
        ids.len(),
        ids.len() as f64 / first,
        read.bytes as f64 / 1e9,
        read.wait.as_secs_f64(),
        steps / t,
        t * 1e3 / steps,
        (s.wait - read.wait).as_secs_f64() * 1e3 / steps,
        100.0 * hits as f64 / (hits + misses).max(1) as f64,
        (s.bytes - read.bytes) as f64 / 1e6 / steps,
        sys::peak_memory() as f64 / 1e9,
    );
    Ok(())
}
