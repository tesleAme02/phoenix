//! Answers colibri's server over stdin and stdout: one request at a time, and the last
//! conversation stays in memory for its next turn.

use crate::engine::{Control, Engine, Failure, Request, Sink};
use crate::protocol::{self, Command, Submit};
use crate::sample::Sampling;
use crate::{Error, Result, sys};
use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::sync::mpsc::{Receiver, sync_channel};

/// Requests that may wait. The server keeps its own queue, so more is a mistake.
const QUEUE: usize = 16;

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
pub fn serve(mut engine: Engine, slots: usize, mut input: impl BufRead + Send + 'static, out: impl Write + Send) -> Result<()> {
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
                Err(e) => return eprintln!("phoenix: no more requests can be read: {e}"),
            }
        }
    });
    let mut wire = Wire { commands, waiting: VecDeque::new(), out };
    wire.say(format_args!("\x01\x01READY\x01\x01\nCAPS vision=0 concurrent=1\nSTAT 0 0.00 0.0 {:.2}", gb(sys::memory())))?;
    experts_in_memory(&engine, &mut wire)?;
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
            answer(&mut engine, &s, &mut wire)?;
            experts_in_memory(&engine, &mut wire)?;
        }
    }
}

/// The answer to `id`, as frames.
struct Frames<'a, W> {
    wire: &'a mut Wire<W>,
    id: &'a str,
}

impl<W: Write + Send> Sink for Frames<'_, W> {
    fn accept(&mut self, prompt_tokens: usize, _held: usize) -> Result<()> {
        self.wire.say(format_args!("ACCEPT {} {prompt_tokens}", self.id))
    }
    fn piece(&mut self, bytes: &[u8]) -> Result<()> {
        writeln!(self.wire.out, "DATA {} {}", self.id, bytes.len())?;
        self.wire.out.write_all(bytes)?;
        self.wire.say(format_args!(""))
    }
    fn control(&mut self) -> Result<Option<Control>> {
        self.wire.poll(self.id)
    }
}

/// One request, whose own errors are its answer. An error here is the server's end of the pipe gone.
fn answer<W: Write + Send>(engine: &mut Engine, s: &Submit, wire: &mut Wire<W>) -> Result<()> {
    let id = &s.id;
    let sampling = Sampling { temperature: s.temperature, top_p: s.top_p, ..Default::default() };
    let request = Request { prompt: &s.prompt, opening: 0, once: 0, max_tokens: s.max_tokens, sampling, seed: None, guide: None };
    let r = match engine.answer(&request, &mut Frames { wire, id }) {
        Ok(r) => r,
        Err(Failure::Sink(e)) => return Err(e),
        Err(Failure::Engine(e)) => return fail(wire, id, e),
        Err(Failure::EmptyPrompt) => return wire.say(format_args!("ERROR {id} EMPTY_PROMPT")),
        Err(Failure::ContextExceeded { prompt, context }) => {
            let max = s.max_tokens;
            return wire.say(format_args!("ERROR {id} CONTEXT_EXCEEDED prompt_tokens={prompt} requested={max} capacity={context}"));
        }
    };
    if r.control == Some(Control::Cancel) {
        return wire.say(format_args!("ERROR {id} CANCELLED"));
    }
    let (c, used) = (engine.model.config(), engine.model.used_since(r.clock));
    let mut bits = vec![0u8; used.len().div_ceil(8)];
    for (i, _) in used.iter().enumerate().filter(|u| *u.1) {
        bits[i / 8] |= 1 << (i % 8);
    }
    wire.say(format_args!("HITS {} {} {}", c.layers, c.experts, hex(&bits)))?;
    let (t, n, made) = (r.time.as_secs_f64(), r.prompt, r.made);
    // only the wait for the disk is timed: the other parts stay at 0
    wire.say(format_args!("PROF {t:.6} {n} {made} 0.000000 {:.6} 0.000000 0.000000 0.000000 {}", r.wait.as_secs_f64(), r.steps))?;
    wire.say(format_args!(
        "DONE {id} STAT {made} {:.3} {:.1} {:.2} {n} {}",
        if t > 0.0 { made as f64 / t } else { 0.0 },
        100.0 * r.hits as f64 / (r.hits + r.misses).max(1) as f64,
        gb(sys::memory()),
        r.limited as u8
    ))
}

fn fail<W: Write>(wire: &mut Wire<W>, id: &str, e: Error) -> Result<()> {
    eprintln!("phoenix: request {id}: {e}");
    wire.say(format_args!("ERROR {id} {}", e.to_string().replace('\n', " ")))
}

/// One byte an expert, 0x40 for those in memory: the map of the server's dashboard.
fn experts_in_memory<W: Write>(engine: &Engine, wire: &mut Wire<W>) -> Result<()> {
    let c = engine.model.config();
    let map: Vec<u8> = engine.model.held().iter().map(|&h| (h as u8) << 6).collect();
    wire.say(format_args!("EMAP {} {} {}", c.layers, c.experts, hex(&map)))
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}
