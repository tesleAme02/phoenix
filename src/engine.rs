//! Writes the answer to one prompt at a time, and keeps the last conversation for its next turn.

use crate::draft::Draft;
use crate::guide::Guide;
use crate::model::Model;
use crate::sample::{Sampler, Sampling};
use crate::shelf::{Shelf, TAIL, common};
use crate::text::Text;
use crate::{Error, Result};
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Tokens too few to be read apart from the rest: each part of a prompt asks the disk for its experts.
const NEAR: usize = 64;

pub struct Request<'a> {
    pub prompt: &'a str,
    /// How many of its first bytes other conversations are likely to start with: what comes before
    /// the first message.
    pub opening: usize,
    /// How many of its last bytes are for this answer only: the next prompt will not have them.
    pub once: usize,
    pub max_tokens: usize,
    pub sampling: Sampling,
    /// The same one gives the same answer.
    pub seed: Option<u64>,
    /// What the answer has to be, if not anything.
    pub guide: Option<&'a Guide>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    /// Nobody waits for the answer any more.
    Cancel,
    /// What is written is enough.
    Stop,
}

/// Where an answer goes. Its errors end the request: nobody is listening.
pub trait Sink: Send {
    /// The prompt fits and is going to be read, all but the tokens that the engine still holds.
    fn accept(&mut self, _prompt_tokens: usize, _held: usize) -> Result<()> {
        Ok(())
    }
    /// The bytes of a token. A character may end in the next one.
    fn piece(&mut self, bytes: &[u8]) -> Result<()>;
    /// Asked every layer.
    fn control(&mut self) -> Result<Option<Control>> {
        Ok(None)
    }
}

/// Why there is no answer.
#[derive(Debug)]
pub enum Failure {
    EmptyPrompt,
    ContextExceeded {
        prompt: usize,
        context: usize,
    },
    /// The engine's own, which can go on with the next request.
    Engine(Error),
    /// The sink's.
    Sink(Error),
}

#[derive(Clone, Copy, Debug)]
pub struct Report {
    pub prompt: usize,
    /// The tokens of the prompt that did not have to be read.
    pub held: usize,
    pub made: usize,
    /// It ended because of `max_tokens` or the context.
    pub limited: bool,
    pub control: Option<Control>,
    /// Writing, once the prompt was read.
    pub time: Duration,
    pub wait: Duration,
    pub hits: u64,
    pub misses: u64,
    pub steps: usize,
    /// The model's clock when it started, for `Model::used_since`.
    pub clock: u64,
}

/// Tokens to try before looking at them all: what the model wants most almost always fits.
const TRIES: usize = 8;

pub struct Engine {
    pub model: Model,
    pub text: Arc<Text>,
    sampler: Sampler,
    /// The tokens whose keys and values the model holds.
    held: Vec<u32>,
    shelf: Option<Shelf>,
}

enum Step {
    Scores(Vec<f32>),
    Stopped(Control),
}

/// Computes `ids` after the first `pos` tokens: the scores after each of them if `each`, or only
/// after the last.
fn step(model: &mut Model, ids: &[u32], pos: usize, each: bool, sink: &mut dyn Sink) -> std::result::Result<Step, Failure> {
    let (mut control, mut failed) = (None, None);
    let compute = if each { Model::forward_each } else { Model::forward };
    let scores = compute(model, ids, pos, &mut || {
        match sink.control() {
            Ok(c) => control = c,
            Err(e) => failed = Some(e),
        }
        control.is_some() || failed.is_some()
    });
    if let Some(e) = failed {
        return Err(Failure::Sink(e));
    }
    Ok(match scores.map_err(Failure::Engine)? {
        Some(scores) => Step::Scores(scores),
        None => Step::Stopped(control.unwrap_or(Control::Cancel)),
    })
}

/// The next token, out of those that `guide` allows: a pick that does not fit is put aside, and the
/// rest are as likely as they were. None if nothing fits.
fn pick(model: &Model, sampler: &mut Sampler, scores: &mut [f32], s: &Sampling, guide: Option<&Guide>, text: &Text) -> Option<u32> {
    let Some(guide) = guide.filter(|g| !g.is_free()) else { return Some(sampler.pick(scores, s)) };
    let fits = |id: u32| if text.stops().contains(&id) { guide.may_end() } else { !text.is_special(id) && guide.allows(text.piece(id)) };
    for _ in 0..TRIES {
        let id = sampler.pick(scores, s);
        if fits(id) {
            return Some(id);
        }
        scores[id as usize] = f32::NEG_INFINITY;
    }
    model.with_threads(|| scores.par_iter_mut().enumerate().filter(|(id, _)| !fits(*id as u32)).for_each(|(_, x)| *x = f32::NEG_INFINITY));
    let id = sampler.pick(scores, s);
    (scores[id as usize] != f32::NEG_INFINITY).then_some(id)
}

/// Where the text that was written after the first `n` of `ids` ends for Gemma's template, which leaves out before a
/// call the blank lines, and the end of a thought that was not open: Gemma writes both at times.
fn end_of_text(text: &Text, ids: &[u32], n: usize) -> usize {
    let piece = |i: usize| text.piece(ids[i]);
    let left_out = |i: usize| match piece(i) {
        b"<channel|>" => (0..i).rev().map(piece).find(|p| [&b"<|channel>"[..], b"<channel|>"].contains(p)) != Some(b"<|channel>"),
        p => p.trim_ascii().is_empty(),
    };
    (n..ids.len()).rev().find(|&i| !left_out(i)).map_or(n, |i| i + 1)
}

impl Engine {
    pub fn new(model: Model, text: Arc<Text>) -> Engine {
        Engine { model, text, sampler: Sampler::default(), held: Vec::new(), shelf: None }
    }

    /// Keeps the conversations that others displace in files of `dir`, of `most` bytes in all.
    pub fn shelve(&mut self, dir: PathBuf, most: u64) {
        self.shelf = Some(Shelf::new(dir, most));
    }

    /// The bytes of those files.
    pub fn shelved(&self) -> u64 {
        self.shelf.as_ref().map_or(0, |s| s.bytes(&self.model))
    }

    pub fn answer(&mut self, r: &Request, sink: &mut dyn Sink) -> std::result::Result<Report, Failure> {
        let (model, held) = (&mut self.model, &mut self.held);
        let ids = self.text.prompt(r.prompt).map_err(Failure::Engine)?;
        let (n, context) = (ids.len(), model.context());
        if n == 0 {
            return Err(Failure::EmptyPrompt);
        }
        if n >= context {
            return Err(Failure::ContextExceeded { prompt: n, context });
        }
        let once = self.text.encode(&r.prompt[r.prompt.len() - r.once..]).map_err(Failure::Engine)?.len();
        let stays = n.saturating_sub(once).max(1);
        let opening = self.text.prompt(&r.prompt[..r.opening]).map_err(Failure::Engine)?.len().min(stays);
        let splits = self.shelf.as_mut().map_or(Vec::new(), |s| s.turn(model, held, &ids[..stays], opening, &self.text));
        // at least one token has to be computed, to know what follows it
        held.truncate(model.rewind(common(held, &ids[..n - 1])));
        let known = held.len();
        sink.accept(n, known).map_err(Failure::Sink)?;
        // the next prompt is this one up to its end, where templates write past answers another way: it
        // goes on from there, or from a beginning that is kept near it
        let end = stays.saturating_sub(TAIL);
        let near = splits.iter().copied().filter(|&at| at <= end && at + NEAR > end).max();
        let mark = if model.one_way() { near.unwrap_or(end) } else { n };
        let clock = model.clock();
        let mut scores = Vec::new();
        let mut control = None;
        while held.len() < n && control.is_none() {
            // a part at a time, so that a prompt cancelled half way keeps what it read
            let end = splits.iter().copied().chain([mark, n]).filter(|&end| end > held.len()).min().unwrap_or(n);
            let part = held.len()..(held.len() + model.chunk()).min(end);
            let r = step(model, &ids[part.clone()], part.start, false, sink);
            if let Ok(Step::Scores(_)) = r {
                held.extend(&ids[part]);
                if let Some(shelf) = self.shelf.as_mut().filter(|_| splits.contains(&held.len())) {
                    shelf.keep(model, held, true, None);
                }
                if held.len() == mark {
                    model.keep();
                }
            } else {
                held.truncate(model.rewind(held.len()));
            }
            match r? {
                Step::Scores(x) => scores = x,
                Step::Stopped(c) => control = Some(c),
            }
        }

        let (start, read) = (Instant::now(), model.stats());
        let (mut made, mut limited, mut steps) = (0, false, 1);
        let most = r.max_tokens.min(context - n);
        let mut seeded = r.seed.map(Sampler::new);
        let sampler = seeded.as_mut().unwrap_or(&mut self.sampler);
        let mut draft = Draft::new(std::mem::take(held));
        let mut failed = None;
        // how many times each token was written
        let mut written: HashMap<u32, f32> = HashMap::new();
        let mut guide = r.guide.cloned();
        // what the guide says to write, whatever the model would
        let mut due = VecDeque::new();
        while control.is_none() {
            let scores_now = model.scores(&mut scores, draft.row());
            for (&id, times) in &written {
                scores_now[id as usize] -= r.sampling.presence + r.sampling.frequency * times;
            }
            if let Some(text) = guide.as_ref().filter(|_| due.is_empty()).and_then(Guide::due) {
                match self.text.encode(text) {
                    Ok(ids) => due.extend(ids),
                    Err(e) => {
                        failed = Some(Failure::Engine(e));
                        break;
                    }
                }
            }
            let next = due.pop_front().or_else(|| pick(model, sampler, scores_now, &r.sampling, guide.as_ref(), &self.text));
            let Some(next) = next.filter(|id| !self.text.stops().contains(id)) else { break };
            let piece = self.text.piece(next);
            if let Err(e) = sink.piece(piece) {
                failed = Some(Failure::Sink(e));
                break;
            }
            made += 1;
            if piece == b"<|tool_call>" {
                // as the next prompt will have it: it would part from this one otherwise, and the call be read again
                let (all, end) = (draft.text().len(), end_of_text(&self.text, draft.text(), n));
                if end < all && model.reach(&model.place(all), end) == end {
                    draft.back_to(end);
                }
            }
            if let Some(g) = &mut guide {
                g.feed(piece);
                if g.over() {
                    break;
                }
            }
            if (r.sampling.presence, r.sampling.frequency) != (0.0, 0.0) {
                *written.entry(next).or_default() += 1.0;
            }
            if made == most {
                limited = true;
                break;
            }
            if draft.push(next) {
                // it may be told to end between two guesses that were right
                match sink.control() {
                    Ok(c) => control = c,
                    Err(e) => {
                        failed = Some(Failure::Sink(e));
                        break;
                    }
                }
                continue;
            }
            let (ids, pos) = model.step(&draft, most - made, self.text.stops());
            // the memory of the scores before goes to the new ones
            drop(std::mem::take(&mut scores));
            match step(model, &ids, pos, true, sink) {
                Ok(Step::Scores(x)) => scores = x,
                Ok(Step::Stopped(c)) => {
                    control = Some(c);
                    break;
                }
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
            draft.computed(ids);
            steps += 1;
        }
        *held = draft.held();
        held.truncate(model.rewind(held.len()));
        if let Some(e) = failed {
            return Err(e);
        }
        let now = model.stats();
        Ok(Report {
            prompt: n,
            held: known,
            made,
            limited,
            control,
            time: start.elapsed(),
            wait: now.wait - read.wait,
            hits: now.hits - read.hits,
            misses: now.misses - read.misses,
            steps,
            clock,
        })
    }
}
