//! The frames a server sends: colibri's docs/serve_protocol.md, "mux".

use std::io::{self, BufRead, Read};

const MAX_HEADER: u64 = 4096;
/// A longer prompt is refused before it takes the memory.
const MAX_PROMPT: u64 = 4 << 20;

#[derive(Debug, PartialEq)]
pub struct Submit {
    pub id: String,
    pub slot: usize,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
}

#[derive(Debug, PartialEq)]
pub enum Command {
    Submit(Submit),
    Cancel(String),
    Stop(String),
    /// What cannot be done, and the answer to it.
    Refuse(String, &'static str),
}

const BAD: &str = "BAD_REQUEST";

/// The next command, or None at the end. An error means that what follows cannot be told apart
/// into frames.
pub fn read(input: &mut impl BufRead) -> io::Result<Option<Command>> {
    loop {
        let mut line = Vec::new();
        input.by_ref().take(MAX_HEADER).read_until(b'\n', &mut line)?;
        let whole = line.pop_if(|b| *b == b'\n').is_some();
        if !whole {
            if line.len() < MAX_HEADER as usize {
                return Ok(None);
            }
            input.skip_until(b'\n')?;
        }
        let line = String::from_utf8_lossy(&line);
        let f: Vec<&str> = line.split_whitespace().collect();
        let id = f.get(1).filter(|id| id.len() < 64).unwrap_or(&"0").to_string();
        let refuse = |why| Ok(Some(Command::Refuse(id.clone(), why)));
        return match (f.first().copied(), f.len()) {
            (Some("SUBMIT" | "CANCEL" | "STOP" | "IMAGE" | "DECIDE"), n) if !whole || n < 2 => refuse(BAD),
            (Some("SUBMIT"), _) => submit(input, id, &f).map(Some),
            (Some("CANCEL"), 2) => Ok(Some(Command::Cancel(id))),
            (Some("STOP"), 2) => Ok(Some(Command::Stop(id))),
            (Some("CANCEL" | "STOP"), _) => refuse(BAD),
            // what follows them has to be skipped, or it would be read as commands
            (Some(kind @ ("IMAGE" | "DECIDE")), _) => {
                let Some(bytes) = number(&f, if kind == "IMAGE" { 2 } else { 3 }) else { return refuse(BAD) };
                skip(input, bytes)?;
                refuse("NOT_SUPPORTED this engine only writes text")
            }
            // a kind of a newer server
            _ => continue,
        };
    }
}

fn number<T: std::str::FromStr>(f: &[&str], i: usize) -> Option<T> {
    f.get(i)?.parse().ok()
}

/// SUBMIT id slot bytes max_tokens temperature top_p [grammar bytes] [key=value ...]
fn submit(input: &mut impl BufRead, id: String, f: &[&str]) -> io::Result<Command> {
    let Some(bytes) = number::<u64>(f, 3) else { return Ok(Command::Refuse(id, BAD)) };
    let mut rest = f.get(7..).unwrap_or_default();
    let mut extra = 0;
    if let Some(n) = number(rest, 0) {
        (extra, rest) = (n, &rest[1..]);
    }
    let mut why = None;
    for key in rest {
        match key.split_once('=') {
            // a hint: the last prompt is always kept
            Some(("pin", "0" | "1")) | Some(("logprobs" | "ids", "0")) => {}
            Some(("logprobs" | "ids" | "seed", n)) if n.parse::<i64>().is_ok() => {
                why = why.or(Some("NOT_SUPPORTED this engine gives no log probabilities and takes no token ids or seed"))
            }
            _ => why = Some(BAD),
        }
    }
    if extra > 0 {
        why = why.or(Some("NOT_SUPPORTED this engine takes no grammar"));
    }
    let values = (|| Some((number(f, 2)?, number(f, 4)?, number(f, 5)?, number(f, 6)?)))();
    let values = values.filter(|&(_, n, t, p): &(usize, usize, f32, f32)| n > 0 && (0.0..=2.0).contains(&t) && p > 0.0 && p <= 1.0);
    if bytes > MAX_PROMPT {
        why = Some("BAD_REQUEST the prompt is over 4 MiB");
    }
    if let (Some((slot, max_tokens, temperature, top_p)), None) = (values, why) {
        let mut prompt = Vec::new();
        input.by_ref().take(bytes).read_to_end(&mut prompt)?;
        skip(input, 0)?;
        return Ok(match String::from_utf8(prompt) {
            Ok(prompt) => Command::Submit(Submit { id, slot, prompt, max_tokens, temperature, top_p }),
            Err(_) => Command::Refuse(id, "BAD_REQUEST the prompt is not UTF-8"),
        });
    }
    skip(input, bytes.saturating_add(extra))?;
    Ok(Command::Refuse(id, why.unwrap_or(BAD)))
}

/// Skips `bytes` and the line end after them.
fn skip(input: &mut impl BufRead, bytes: u64) -> io::Result<()> {
    let n = io::copy(&mut input.by_ref().take(bytes), &mut io::sink())?;
    let mut end = [0];
    if n < bytes {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    input.read_exact(&mut end)?;
    if end != *b"\n" {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "a request longer than it says"));
    }
    Ok(())
}
