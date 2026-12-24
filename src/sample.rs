//! The next token, from its scores.

use std::hash::{BuildHasher, RandomState};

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

    /// Temperature 0 is the likeliest token. Otherwise one of the likeliest that add up to
    /// `top_p`, the one that crosses it included.
    pub fn pick(&mut self, logits: &[f32], temperature: f32, top_p: f32) -> u32 {
        let best = likeliest(logits);
        let top = logits.get(best as usize).copied().unwrap_or(f32::NAN);
        if temperature <= 0.0 || !top.is_finite() {
            return best;
        }
        let p = |x: f32| if x.is_nan() { 0.0 } else { ((x - top) / temperature).exp() as f64 };
        let mut all: Vec<(f64, u32)> = logits.iter().enumerate().map(|(i, &x)| (p(x), i as u32)).collect();
        let total: f64 = all.iter().map(|a| a.0).sum();
        let mut kept = total;
        if top_p < 1.0 {
            let cut = top_p as f64 * total;
            // sorted only as far as the cut: the vocabulary is long and the cut near
            let (mut n, mut sorted) = (0, 0);
            kept = 0.0;
            while kept < cut && n < all.len() {
                if n == sorted {
                    let more = (sorted.max(32) * 2).min(all.len() - sorted);
                    let order = |a: &(f64, u32), b: &(f64, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                    all[sorted..].select_nth_unstable_by(more - 1, order);
                    all[sorted..sorted + more].sort_unstable_by(order);
                    sorted += more;
                }
                kept += all[n].0;
                n += 1;
            }
            all.truncate(n);
        }
        let r = self.random() * kept;
        let mut sum = 0.0;
        for &(p, id) in &all {
            sum += p;
            if sum > r {
                return id;
            }
        }
        best
    }
}

/// The highest score, the lower id among equals. Not a number is no score.
pub fn likeliest(x: &[f32]) -> u32 {
    // the highest, which `max` finds past not-a-numbers several lanes at a time; then where it is
    // first
    let high = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    x.iter().position(|&v| v == high).unwrap_or(0) as u32
}
