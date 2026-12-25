//! Writes the answer to one prompt at a time, and keeps the last conversation for its next turn.

use crate::draft::Draft;
use crate::model::Model;
use crate::sample::{Sampler, Sampling};
use crate::text::Text;
use crate::{Error, Result};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub struct Request<'a> {
    pub prompt: &'a str,
    pub max_tokens: usize,
    pub sampling: Sampling,
    /// The same one gives the same answer.
    pub seed: Option<u64>,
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

/// Tokens at the end of a prompt that the next one may write otherwise.
const TAIL: usize = 16;

pub struct Engine {
    pub model: Model,
    pub text: Arc<Text>,
    sampler: Sampler,
    /// The tokens whose keys and values the model holds.
    held: Vec<u32>,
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

impl Engine {
    pub fn new(model: Model, text: Arc<Text>) -> Engine {
        Engine { model, text, sampler: Sampler::default(), held: Vec::new() }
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
        // at least one token has to be computed, to know what follows it
        let same = held.iter().zip(&ids[..n - 1]).take_while(|(a, b)| a == b).count();
        held.truncate(model.rewind(same));
        let known = held.len();
        sink.accept(n, known).map_err(Failure::Sink)?;
        // the next prompt is this one up to its end, where templates write past answers another way
        let mark = if model.one_way() { n.saturating_sub(TAIL) } else { n };
        let clock = model.clock();
        let mut scores = Vec::new();
        let mut control = None;
        while held.len() < n && control.is_none() {
            // a part at a time, so that a prompt cancelled half way keeps what it read
            let part = held.len()..(held.len() + model.chunk()).min(if held.len() < mark { mark } else { n });
            let r = step(model, &ids[part.clone()], part.start, false, sink);
            if let Ok(Step::Scores(_)) = r {
                held.extend(&ids[part]);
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
        let vocab = model.config().vocab;
        let most = r.max_tokens.min(context - n);
        let mut seeded = r.seed.map(Sampler::new);
        let sampler = seeded.as_mut().unwrap_or(&mut self.sampler);
        let mut draft = Draft::new(std::mem::take(held));
        let mut failed = None;
        // how many times each token was written
        let mut written: HashMap<u32, f32> = HashMap::new();
        while control.is_none() {
            let scores_now = &mut scores[draft.row() * vocab..][..vocab];
            for (&id, times) in &written {
                scores_now[id as usize] -= r.sampling.presence + r.sampling.frequency * times;
            }
            let next = sampler.pick(scores_now, &r.sampling);
            if self.text.stops().contains(&next) {
                break;
            }
            if let Err(e) = sink.piece(self.text.piece(next)) {
                failed = Some(Failure::Sink(e));
                break;
            }
            made += 1;
            if (r.sampling.presence, r.sampling.frequency) != (0.0, 0.0) {
                *written.entry(next).or_default() += 1.0;
            }
            if made == most {
                limited = true;
                break;
            }
            if draft.push(next) {
                continue;
            }
            // a wrong guess has to be undone, which these cannot
            let (ids, pos) = draft.step(if model.one_way() { 1 } else { most - made });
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
