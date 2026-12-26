//! The next token, from its scores.

use crate::kernels::exp;
use std::hash::{BuildHasher, RandomState};

/// What this many times the temperature under the likeliest is as good as impossible: e^-80.
const FAR: f32 = -80.0;

/// Which of the likely tokens may be next.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// 0 is always the likeliest.
    pub temperature: f32,
    /// The likeliest that add up to this, the one that crosses it included.
    pub top_p: f32,
    /// No more than these of them. 0 is as many as there are.
    pub top_k: usize,
    /// None this many times less likely than the likeliest.
    pub min_p: f32,
    /// What the tokens that are written already lose: once, and for each time.
    pub presence: f32,
    pub frequency: f32,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, min_p: 0.0, presence: 0.0, frequency: 0.0 }
    }
}

pub struct Sampler {
    state: u64,
}

impl Default for Sampler {
    fn default() -> Self {
        // the standard library's random keys: another seed for every run
        Sampler::new(RandomState::new().hash_one(0))
    }
}

impl Sampler {
    pub fn new(seed: u64) -> Sampler {
        Sampler { state: seed }
    }

    /// Uniform in 0..1 (SplitMix64).
    fn random(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.state ^ self.state >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ z >> 31) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// The next token, of those that `s` leaves. The penalties are not its business.
    pub fn pick(&mut self, logits: &[f32], s: &Sampling) -> u32 {
        let best = likeliest(logits);
        let top = logits.get(best as usize).copied().unwrap_or(f32::NAN);
        if s.temperature <= 0.0 || !top.is_finite() {
            return best;
        }
        // the likeliest has 1. What is not a number has none, nor has what a guide forbids
        let p = |x: f32| {
            let d = (x - top) / s.temperature;
            if d >= FAR { exp(d) } else { 0.0 }
        };
        let p: Vec<f32> = logits.iter().map(|&x| p(x)).collect();
        // in lanes, as the vocabulary is long
        let (eights, rest) = p.as_chunks::<8>();
        let mut sums = [0f64; 8];
        eights.iter().for_each(|c| (0..8).for_each(|i| sums[i] += c[i] as f64));
        let mut kept = sums.iter().sum::<f64>() + rest.iter().map(|&p| p as f64).sum::<f64>();
        let most = if s.top_k == 0 { p.len() } else { s.top_k };
        let mut all: Vec<(f32, u32)>;
        if s.top_p < 1.0 || s.min_p > 0.0 || most < p.len() {
            let cut = s.top_p as f64 * kept;
            // those at least so likely, which are few, and then less if they do not reach the cut
            let mut least = 1e-3;
            loop {
                all = likelier(&p, least);
                all.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut n = 0;
                kept = 0.0;
                while n < all.len().min(most) && kept < cut && all[n].0 >= s.min_p {
                    kept += all[n].0 as f64;
                    n += 1;
                }
                if n < all.len() || least == f32::MIN_POSITIVE {
                    all.truncate(n);
                    break;
                }
                least = (least * least).max(f32::MIN_POSITIVE);
            }
        } else {
            all = likelier(&p, f32::MIN_POSITIVE);
        }
        let r = self.random() * kept;
        let mut sum = 0.0;
        for &(p, id) in &all {
            sum += p as f64;
            if sum > r {
                return id;
            }
        }
        best
    }
}

/// The tokens with a probability of `least` or more, and what it is.
fn likelier(p: &[f32], least: f32) -> Vec<(f32, u32)> {
    let mut all = Vec::new();
    for (i, c) in p.chunks(64).enumerate() {
        // most have none
        if c.iter().fold(0.0, |m: f32, &p| m.max(p)) >= least {
            all.extend(c.iter().zip(64 * i as u32..).filter(|(p, _)| **p >= least).map(|(&p, id)| (p, id)));
        }
    }
    all
}

/// The highest score, the lower id among equals. Not a number is no score.
pub fn likeliest(x: &[f32]) -> u32 {
    // the highest, which `max` finds past not-a-numbers several lanes at a time; then where it is
    // first
    let high = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    x.iter().position(|&v| v == high).unwrap_or(0) as u32
}
