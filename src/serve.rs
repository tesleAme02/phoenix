//! Answers colibri's server over stdin and stdout: one request at a time, and the last
//! conversation stays in memory for its next turn.

use crate::draft::Draft;
use crate::model::Model;
use crate::protocol::{self, Command, Submit};
use crate::sample::Sampler;
use crate::text::Text;
use crate::{Error, Result, sys};
use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::sync::mpsc::{Receiver, sync_channel};
use std::time::Instant;

/// Requests that may wait. The server keeps its own queue, so more is a mistake.
const QUEUE: usize = 16;

enum Control {
    Cancel,
    Stop,
}

enum Step {
    Scores(Vec<f32>),
    Stopped(Control),
    Failed(Error),
}

struct Wire<W> {
    commands: Receiver<Command>,
    waiting: VecDeque<Submit>,
    out: W,
}

impl<W: Write> Wire<W> {
    fn say(&mut self, line: std::fmt::Arguments) -> Result<()> {
        writeln!(self.out, "{line}")?;
        Ok(self.out.flush()?)
    }

    /// Takes a command. What it asks of `running`, if it is about that request.
    fn take(&mut self, c: Command, running: Option<&str>) -> Result<Option<Control>> {
        let (id, control) = match c {
            Command::Submit(s) if running == Some(s.id.as_str()) || self.waiting.iter().any(|w| w.id == s.id) => {
                self.say(format_args!("ERROR {} DUPLICATE_ID", s.id))?;
                return Ok(None);
            }
            Command::Submit(s) if self.waiting.len() == QUEUE => {
                self.say(format_args!("ERROR {} SLOT_BUSY", s.id))?;
                return Ok(None);
            }
            Command::Submit(s) => {
                self.waiting.push_back(s);
                return Ok(None);
            }
            Command::Refuse(id, why) => {
                self.say(format_args!("ERROR {id} {why}"))?;
                return Ok(None);
            }
            Command::Cancel(id) => (id, Control::Cancel),
            Command::Stop(id) => (id, Control::Stop),
        };
        if running == Some(id.as_str()) {
            return Ok(Some(control));
        }
        let waits = self.waiting.iter().position(|w| w.id == id);
        match (waits.and_then(|i| self.waiting.remove(i)), control) {
            (None, _) => self.say(format_args!("ERROR {id} NOT_FOUND"))?,
            (_, Control::Cancel) => self.say(format_args!("ERROR {id} CANCELLED"))?,
            (_, Control::Stop) => self.say(format_args!("DONE {id} STAT 0 0.000 0.0 {:.2} 0 0", gb(sys::memory())))?,
        }
        Ok(None)
    }

    /// Reads what has come, without waiting for more.
    fn poll(&mut self, running: &str) -> Result<Option<Control>> {
        while let Ok(c) = self.commands.try_recv() {
            if let Some(c) = self.take(c, Some(running))? {
                return Ok(Some(c));
            }
        }
        Ok(None)
    }
}

/// Serves until the input ends, and finishes what it has then. `slots` is how many conversations
/// the server believes it has: they share one.
pub fn serve(mut model: Model, text: Text, slots: usize, mut input: impl BufRead + Send + 'static, out: impl Write + Send) -> Result<()> {
    let (tx, commands) = sync_channel(QUEUE);
    std::thread::spawn(move || {
        loop {
            match protocol::read(&mut input) {
                Ok(Some(c)) => {
                    if tx.send(c).is_err() {
                        return;
                    }
                }
                Ok(None) => return,
                Err(e) => return eprintln!("colibri-rs: no more requests can be read: {e}"),
            }
        }
    });
    let mut wire = Wire { commands, waiting: VecDeque::new(), out };
    wire.say(format_args!("\x01\x01READY\x01\x01\nCAPS vision=0 concurrent=1\nSTAT 0 0.00 0.0 {:.2}", gb(sys::memory())))?;
    experts_in_memory(&model, &mut wire)?;
    let mut sampler = Sampler::default();
    // the tokens whose keys and values the model holds
    let mut held = Vec::new();
    loop {
        while wire.waiting.is_empty() {
            let Ok(c) = wire.commands.recv() else { return Ok(()) };
            wire.take(c, None)?;
        }
        while let Some(s) = wire.waiting.pop_front() {
            if s.slot >= slots {
                wire.say(format_args!("ERROR {} invalid cache slot", s.id))?;
                continue;
            }
            answer(&mut model, &text, &mut sampler, &mut held, &s, &mut wire)?;
            experts_in_memory(&model, &mut wire)?;
        }
    }
}

/// Computes `ids` after the first `pos` tokens: the scores after each of them if `each`, or only
/// after the last. An error is the server's end of the pipe gone.
fn step<W: Write + Send>(model: &mut Model, ids: &[u32], pos: usize, each: bool, id: &str, wire: &mut Wire<W>) -> Result<Step> {
    let (mut control, mut failed) = (None, None);
    let compute = if each { Model::forward_each } else { Model::forward };
    let scores = compute(model, ids, pos, &mut || {
        match wire.poll(id) {
            Ok(c) => control = c,
            Err(e) => failed = Some(e),
        }
        control.is_some() || failed.is_some()
    });
    if let Some(e) = failed {
        return Err(e);
    }
    Ok(match (scores, control) {
        (Err(e), _) => Step::Failed(e),
        (Ok(Some(scores)), _) => Step::Scores(scores),
        (Ok(None), c) => Step::Stopped(c.unwrap_or(Control::Cancel)),
    })
}

/// One request, whose own errors are its answer. An error here is the server's end of the pipe gone.
fn answer<W: Write + Send>(
    model: &mut Model,
    text: &Text,
    sampler: &mut Sampler,
    held: &mut Vec<u32>,
    s: &Submit,
    wire: &mut Wire<W>,
) -> Result<()> {
    let id = &s.id;
    let ids = match text.encode(&s.prompt) {
        Ok(ids) if ids.is_empty() => return wire.say(format_args!("ERROR {id} EMPTY_PROMPT")),
        Ok(ids) => ids,
        Err(e) => return fail(wire, id, e),
    };
    let (n, room) = (ids.len(), model.context().saturating_sub(ids.len()));
    if room == 0 {
        let (max, context) = (s.max_tokens, model.context());
        return wire.say(format_args!("ERROR {id} CONTEXT_EXCEEDED prompt_tokens={n} requested={max} capacity={context}"));
    }
    wire.say(format_args!("ACCEPT {id} {n}"))?;

    // at least one token has to be computed, to know what follows it
    held.truncate(held.iter().zip(&ids[..n - 1]).take_while(|(a, b)| a == b).count());
    let before = model.clock();
    let mut scores = Vec::new();
    let mut control = None;
    while held.len() < n && control.is_none() {
        // a part at a time, so that a prompt cancelled half way keeps what it read
        let part = held.len()..n.min(held.len() + model.chunk());
        match step(model, &ids[part.clone()], part.start, false, id, wire)? {
            Step::Scores(x) => {
                scores = x;
                held.extend(&ids[part]);
            }
            Step::Stopped(c) => control = Some(c),
            Step::Failed(e) => return fail(wire, id, e),
        }
    }

    let (start, read) = (Instant::now(), model.stats());
    let (mut made, mut limited, mut steps) = (0, false, 1);
    let vocab = model.config().vocab;
    let most = s.max_tokens.min(room);
    let mut draft = Draft::new(std::mem::take(held));
    while control.is_none() {
        let next = sampler.pick(&scores[draft.row() * vocab..][..vocab], s.temperature, s.top_p);
        if text.stops().contains(&next) {
            break;
        }
        // a character may end in the next token: the server joins the bytes
        let piece = text.piece(next);
        writeln!(wire.out, "DATA {id} {}", piece.len())?;
        wire.out.write_all(piece)?;
        wire.say(format_args!(""))?;
        made += 1;
        if made == most {
            limited = true;
            break;
        }
        if draft.push(next) {
            continue;
        }
        let (ids, pos) = draft.step(most - made);
        match step(model, &ids, pos, true, id, wire)? {
            Step::Scores(x) => scores = x,
            Step::Stopped(c) => {
                control = Some(c);
                break;
            }
            Step::Failed(e) => {
                *held = draft.held();
                return fail(wire, id, e);
            }
        }
        draft.computed(ids);
        steps += 1;
    }
    *held = draft.held();
    if let Some(Control::Cancel) = control {
        return wire.say(format_args!("ERROR {id} CANCELLED"));
    }

    let (t, now) = (start.elapsed().as_secs_f64(), model.stats());
    let (hits, misses) = (now.hits - read.hits, now.misses - read.misses);
    let (c, used) = (model.config(), model.used_since(before));
    let mut bits = vec![0u8; used.len().div_ceil(8)];
    for (i, _) in used.iter().enumerate().filter(|u| *u.1) {
        bits[i / 8] |= 1 << (i % 8);
    }
    wire.say(format_args!("HITS {} {} {}", c.layers, c.experts, hex(&bits)))?;
    // only the wait for the disk is timed: the other parts stay at 0
    wire.say(format_args!(
        "PROF {t:.6} {n} {made} 0.000000 {:.6} 0.000000 0.000000 0.000000 {steps}",
        (now.wait - read.wait).as_secs_f64()
    ))?;
    wire.say(format_args!(
        "DONE {id} STAT {made} {:.3} {:.1} {:.2} {n} {}",
        if t > 0.0 { made as f64 / t } else { 0.0 },
        100.0 * hits as f64 / (hits + misses).max(1) as f64,
        gb(sys::memory()),
        limited as u8
    ))
}

fn fail<W: Write>(wire: &mut Wire<W>, id: &str, e: Error) -> Result<()> {
    eprintln!("colibri-rs: request {id}: {e}");
    wire.say(format_args!("ERROR {id} {}", e.to_string().replace('\n', " ")))
}

/// One byte an expert, 0x40 for those in memory: the map of the server's dashboard.
fn experts_in_memory<W: Write>(model: &Model, wire: &mut Wire<W>) -> Result<()> {
    let c = model.config();
    let map: Vec<u8> = model.held().iter().map(|&h| (h as u8) << 6).collect();
    wire.say(format_args!("EMAP {} {} {}", c.layers, c.experts, hex(&map)))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}
