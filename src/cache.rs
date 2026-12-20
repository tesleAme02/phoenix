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
    slot_bytes: usize,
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
        let slot_bytes = gguf.slot_bytes();
        Cache { gguf, reader, tx, rx, layers, slot_bytes, clock: 0, reading: 0, stats: Stats::default() }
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
    pub fn run(&mut self, layer: usize, ids: &[usize], mut compute: impl FnMut(&[(usize, &[u8])])) -> Result<()> {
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
        let mut failed = None;
        loop {
            for &i in &left {
                if failed.is_some() {
                    break;
                }
                match self.fetch(layer, ids[i], |id| left.iter().any(|&i| ids[i] == id)) {
                    Ok(true) => {}
                    Ok(false) => break,
                    // what is being read must still come back
                    Err(e) => failed = Some(e),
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
            if !ready.is_empty() && failed.is_none() {
                compute(&ready);
                let done: Vec<usize> = ready.iter().map(|r| r.0).collect();
                left.retain(|i| !done.contains(i));
                while let Ok(d) = self.rx.try_recv() {
                    failed = failed.or(self.arrived(d).err());
                }
                continue;
            }
            if self.reading == 0 {
                break;
            }
            let t = Instant::now();
            let d = self.rx.recv().expect("the cache holds a sender");
            self.stats.wait += t.elapsed();
            failed = failed.or(self.arrived(d).err());
        }
        match failed {
            Some(e) => Err(e),
            None => Ok(()),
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
            _ => AlignedBuf::new(self.slot_bytes).map_err(|e| Error::OutOfMemory(format!("an expert's buffer: {e}")))?,
        };
        let e = self.gguf.expert(layer, id);
        self.layers[layer].slots[i] = State::Reading(id);
        self.reader.submit((layer as u64) << 32 | i as u64, e.offset, buf, e.bytes, &self.tx);
        self.reading += 1;
        self.stats.bytes += e.bytes as u64;
        Ok(true)
    }

    fn arrived(&mut self, d: Done) -> Result<()> {
        self.reading -= 1;
        let slot = &mut self.layers[(d.tag >> 32) as usize].slots[d.tag as u32 as usize];
        let State::Reading(id) = *slot else { unreachable!("a read for a slot that asked for none") };
        *slot = if d.result.is_ok() { State::Ready(id, d.buf) } else { State::Empty(Some(d.buf)) };
        d.result
    }

    /// Makes it `slots` a layer. Fewer keep the most used and give back the memory of the others.
    pub fn resize(&mut self, slots: usize) {
        assert!(slots > 0 && self.reading == 0);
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
