//! The experts in memory: the same number of slots for every layer, and the least used
//! expert leaves first.

use crate::gguf::Gguf;
use crate::reader::{Done, Reader};
use crate::sys::AlignedBuf;
use crate::{Error, Result};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

/// Tokens after which a use counts half.
const HALF_LIFE: f64 = 8.0;

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub bytes: u64,
    /// Time with nothing to compute until a read ended.
    pub wait: Duration,
}

enum State {
    Empty(Option<AlignedBuf>),
    Reading(usize),
    Ready(usize, AlignedBuf),
}

#[derive(Clone, Copy, Default)]
struct Use {
    score: f64,
    at: u64,
}

struct Layer {
    slots: Vec<State>,
    uses: Vec<Use>,
}

pub struct Cache {
    gguf: Arc<Gguf>,
    reader: Reader,
    tx: Sender<Done>,
    rx: Receiver<Done>,
    layers: Vec<Layer>,
    /// Experts asked for so far: the clock of the scores.
    clock: u64,
    reading: usize,
    stats: Stats,
}

impl Cache {
    pub fn new(gguf: Arc<Gguf>, reader: Reader, slots: usize) -> Cache {
        assert!(slots > 0);
        let c = gguf.config();
        let layer = || Layer { slots: (0..slots).map(|_| State::Empty(None)).collect(), uses: vec![Use::default(); c.experts] };
        let layers = (0..c.layers).map(|_| layer()).collect();
        let (tx, rx) = channel();
        Cache { gguf, reader, tx, rx, layers, clock: 0, reading: 0, stats: Stats::default() }
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    pub fn slots(&self) -> usize {
        self.layers[0].slots.len()
    }

    /// A moment, for `used_since`.
    pub fn clock(&self) -> u64 {
        self.clock
    }

    /// Whether the expert was asked for after `clock`.
    pub fn used_since(&self, layer: usize, id: usize, clock: u64) -> bool {
        self.layers[layer].uses[id].at > clock
    }

    /// Whether the expert is in memory.
    pub fn holds(&self, layer: usize, id: usize) -> bool {
        self.layers[layer].slots.iter().any(|s| matches!(s, State::Ready(e, _) if *e == id))
    }

    fn score(&self, layer: usize, id: usize) -> f64 {
        let u = self.layers[layer].uses[id];
        let c = self.gguf.config();
        u.score * (-((self.clock - u.at) as f64) / (HALF_LIFE * (c.top_k * c.layers) as f64)).exp2()
    }

    /// Hands every expert of `ids` (no repeats) to `compute`, as (index in `ids`, bytes), in
    /// batches: what is in memory first, while the rest is read, then each read as it ends.
    /// `guess` is a layer and those of its experts that will likely be asked for next, and `compute`
    /// may answer with another: they are read when the disk has nothing else to do.
    pub fn run(
        &mut self,
        layer: usize,
        ids: &[usize],
        mut guess: Option<(usize, Vec<usize>)>,
        mut compute: impl FnMut(&[(usize, &[u8])]) -> Option<(usize, Vec<usize>)>,
    ) -> Result<()> {
        // what was guessed wrong and is not being read yet would only be in the way
        self.cancel(|l, id| l == layer && ids.contains(&id));
        while let Ok(d) = self.rx.try_recv() {
            // a guess that failed fails again if it is needed
            let _ = self.arrived(d);
        }
        for &id in ids {
            self.clock += 1;
            let score = self.score(layer, id) + 1.0;
            self.layers[layer].uses[id] = Use { score, at: self.clock };
            match self.holds(layer, id) {
                true => self.stats.hits += 1,
                false => self.stats.misses += 1,
            }
        }
        let mut left: Vec<usize> = (0..ids.len()).collect();
        loop {
            let mut all = true;
            for &i in &left {
                all = self.fetch(layer, ids[i], |id| left.iter().any(|&i| ids[i] == id))?;
                if !all {
                    break;
                }
            }
            if let Some((layer, ids)) = guess.take_if(|_| all) {
                for &id in &ids {
                    if !self.fetch(layer, id, |id| ids.contains(&id))? {
                        break;
                    }
                }
            }
            let ready: Vec<(usize, &[u8])> = left
                .iter()
                .filter_map(|&i| {
                    self.layers[layer].slots.iter().find_map(|s| match s {
                        State::Ready(id, b) if *id == ids[i] => Some((i, &b[..])),
                        _ => None,
                    })
                })
                .collect();
            let mut next = None;
            if !ready.is_empty() {
                guess = compute(&ready).or(guess);
                let done: Vec<usize> = ready.iter().map(|r| r.0).collect();
                left.retain(|i| !done.contains(i));
            } else if left.is_empty() {
                return Ok(());
            } else {
                let t = Instant::now();
                next = Some(self.rx.recv().expect("the cache holds a sender"));
                self.stats.wait += t.elapsed();
            }
            while let Some(d) = next.take().or_else(|| self.rx.try_recv().ok()) {
                match self.arrived(d) {
                    // what else is being read comes back in the next run
                    Err((l, e)) if l == layer => return Err(e),
                    _ => {}
                }
            }
        }
    }

    /// Forgets the guesses that are not being read yet, but those `keep` says.
    fn cancel(&mut self, keep: impl Fn(usize, usize) -> bool) {
        let layers = &self.layers;
        let gone = self.reader.cancel(|tag| {
            let (l, i) = place(tag);
            matches!(layers[l].slots[i], State::Reading(id) if keep(l, id))
        });
        for (tag, buf) in gone {
            let (l, i) = place(tag);
            self.layers[l].slots[i] = State::Empty(Some(buf));
            self.reading -= 1;
            self.stats.bytes -= self.gguf.expert(l, 0).bytes as u64;
        }
    }

    /// Starts to read an expert, unless it is there or on its way. False when no slot is free:
    /// those of `keep` and those being read are not.
    fn fetch(&mut self, layer: usize, id: usize, keep: impl Fn(usize) -> bool) -> Result<bool> {
        let slots = &self.layers[layer].slots;
        if slots.iter().any(|s| matches!(s, State::Ready(e, _) | State::Reading(e) if *e == id)) {
            return Ok(true);
        }
        let victim = (0..slots.len())
            .filter_map(|i| match &slots[i] {
                State::Empty(_) => Some((i, (f64::MIN, 0))),
                State::Ready(e, _) if !keep(*e) => Some((i, (self.score(layer, *e), self.layers[layer].uses[*e].at))),
                _ => None,
            })
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0).then(a.1.1.cmp(&b.1.1)));
        let Some((i, _)) = victim else { return Ok(false) };
        let buf = match std::mem::replace(&mut self.layers[layer].slots[i], State::Empty(None)) {
            State::Ready(_, b) | State::Empty(Some(b)) => b,
            _ => AlignedBuf::new(self.gguf.layer_slot_bytes(layer)).map_err(|e| Error::OutOfMemory(format!("an expert's buffer: {e}")))?,
        };
        let e = self.gguf.expert(layer, id);
        self.layers[layer].slots[i] = State::Reading(id);
        self.reader.submit(tag(layer, i), e.offset, buf, e.bytes, &self.tx);
        self.reading += 1;
        self.stats.bytes += e.bytes as u64;
        Ok(true)
    }

    /// An error comes with the layer it was for.
    fn arrived(&mut self, d: Done) -> std::result::Result<(), (usize, Error)> {
        self.reading -= 1;
        let (layer, i) = place(d.tag);
        let slot = &mut self.layers[layer].slots[i];
        let State::Reading(id) = *slot else { unreachable!("a read for a slot that asked for none") };
        *slot = if d.result.is_ok() { State::Ready(id, d.buf) } else { State::Empty(Some(d.buf)) };
        d.result.map_err(|e| (layer, e))
    }

    /// Makes it `slots` a layer. Fewer keep the most used and give back the memory of the others.
    pub fn resize(&mut self, slots: usize) {
        assert!(slots > 0);
        self.cancel(|_, _| false);
        while self.reading > 0 {
            let d = self.rx.recv().expect("the cache holds a sender");
            let _ = self.arrived(d);
        }
        for l in 0..self.layers.len() {
            let mut all = std::mem::take(&mut self.layers[l].slots);
            let score = |s: &State| match s {
                State::Ready(e, _) => self.score(l, *e),
                _ => f64::MIN,
            };
            all.sort_by(|a, b| score(b).total_cmp(&score(a)));
            all.resize_with(slots, || State::Empty(None));
            self.layers[l].slots = all;
        }
    }
}

/// Where a read goes, as the reader carries it.
fn tag(layer: usize, slot: usize) -> u64 {
    (layer as u64) << 32 | slot as u64
}

fn place(tag: u64) -> (usize, usize) {
    ((tag >> 32) as usize, tag as u32 as usize)
}
