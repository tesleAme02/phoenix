//! Gated DeltaNet, what most layers of Qwen3.5 and Qwen3.6 have instead of attention: a matrix a
//! head that each token corrects towards its value for its key, after forgetting a little.

use crate::gguf::Delta as Shape;
use crate::kernels::{Activations, dot, exp, rms_norm};
use rayon::prelude::*;

/// What a layer remembers of a conversation.
pub struct State {
    /// [value head][key_dim][value_dim]
    memory: Vec<f32>,
    /// The projections of the last `conv - 1` tokens, the oldest first: [token][channel]
    recent: Vec<f32>,
    /// The guesses of the last step, which are in none of the above until they are known to be right: the
    /// layer's input for each, and its projections.
    guessed: [Vec<f32>; 2],
}

/// The weights that are floats.
pub struct Gates {
    pub beta: Vec<f32>,
    pub alpha: Vec<f32>,
    /// Each head's logarithm of what it keeps, at a gate of one.
    pub decay: Vec<f32>,
    pub bias: Vec<f32>,
    pub norm: Vec<f32>,
    /// [tap][channel], the oldest token's first
    pub taps: Vec<f32>,
}

impl Clone for State {
    fn clone(&self) -> State {
        State { memory: self.memory.clone(), recent: self.recent.clone(), guessed: Default::default() }
    }
    /// In the room that it has, which the one that is derived would not use.
    fn clone_from(&mut self, from: &State) {
        self.memory.clone_from(&from.memory);
        self.recent.clone_from(&from.recent);
        self.guessed = Default::default();
    }
}

impl State {
    pub fn new(s: &Shape) -> State {
        State {
            memory: vec![0.0; s.value_heads * s.key_dim * s.value_dim],
            recent: vec![0.0; (s.conv - 1) * s.channels()],
            guessed: Default::default(),
        }
    }
    pub fn clear(&mut self) {
        self.memory.fill(0.0);
        self.recent.fill(0.0);
        self.guessed = Default::default();
    }
    /// Its numbers, for a file.
    pub fn parts(&mut self) -> [&mut [f32]; 2] {
        [&mut self.memory, &mut self.recent]
    }
    pub fn bytes(s: &Shape) -> u64 {
        4 * (s.value_heads * s.key_dim * s.value_dim + (s.conv - 1) * s.channels()) as u64
    }
    /// What a guess takes besides, with `hidden` numbers in a row of the layer's input.
    pub fn guess_bytes(s: &Shape, hidden: usize) -> u64 {
        4 * (hidden + s.channels()) as u64
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

/// The layer's output before its last matrix, as activations for it. `h` is the input's rows, and
/// `qkv` and `z` two matrices of the layer times them. The rows after the first `sure` are guesses, and
/// the first `right` of the last step's turned out to be right: the memory takes them up now.
pub fn step(s: &Shape, g: &Gates, state: &mut State, h: &[f32], [qkv, z]: [&[f32]; 2], (right, sure): (usize, usize)) -> Activations {
    let (channels, back, sure) = (s.channels(), s.conv - 1, right + sure);
    let (kd, vd, heads) = (s.key_dim, s.value_dim, s.value_heads);
    let (rows, hidden) = (right + qkv.len() / channels, g.beta.len() / heads);
    // a row of now, or of those guesses, which go first
    let [was_h, was_qkv] = std::mem::take(&mut state.guessed);
    fn row<'a>(was: &'a [f32], now: &'a [f32], right: usize, r: usize, width: usize) -> &'a [f32] {
        match r.checked_sub(right) {
            Some(r) => &now[r * width..][..width],
            None => &was[r * width..][..width],
        }
    }

    // each channel's own convolution over its last tokens
    let recent = &state.recent;
    let token = |t: usize| match t.checked_sub(back) {
        Some(r) => row(&was_qkv, qkv, right, r, channels),
        None => &recent[t * channels..][..channels],
    };
    let mut mixed = vec![0.0; rows * channels];
    mixed.par_chunks_exact_mut(channels).enumerate().for_each(|(r, out)| {
        for t in 0..s.conv {
            for ((o, w), x) in out.iter_mut().zip(&g.taps[t * channels..]).zip(token(r + t)) {
                *o += w * x;
            }
        }
        out.iter_mut().for_each(|x| *x = silu(*x));
    });
    let recent = (sure..sure + back).map(token).collect::<Vec<_>>().concat();

    let scale = 1.0 / (kd as f32).sqrt();
    // a head's rows from `first` on, one for each `vd` of `out`
    let pass = |head: usize, memory: &mut [f32], first: usize, out: &mut [f32]| {
        let (mut q, mut k, mut seen) = (vec![0.0; kd], vec![0.0; kd], vec![0.0; vd]);
        let key = head % s.key_heads;
        for (r, out) in (first..).zip(out.chunks_exact_mut(vd)) {
            let (h, mixed) = (row(&was_h, h, right, r, hidden), &mixed[r * channels..][..channels]);
            let (qs, rest) = mixed.split_at(s.key_heads * kd);
            let (ks, vs) = rest.split_at(s.key_heads * kd);
            let unit = |out: &mut [f32], x: &[f32], by: f32| {
                let n = by / (dot(x, x) + 1e-6).sqrt();
                out.iter_mut().zip(x).for_each(|(o, x)| *o = x * n);
            };
            unit(&mut q, &qs[key * kd..][..kd], scale);
            unit(&mut k, &ks[key * kd..][..kd], 1.0);
            let beta = 1.0 / (1.0 + exp(-dot(h, &g.beta[head * hidden..][..hidden])));
            let gate = dot(h, &g.alpha[head * hidden..][..hidden]) + g.bias[head];
            let kept = exp(g.decay[head] * if gate > 20.0 { gate } else { exp(gate).ln_1p() });

            // forgets, and reads what it has for the key
            seen.fill(0.0);
            for (row, k) in memory.chunks_exact_mut(vd).zip(&k) {
                for (m, s) in row.iter_mut().zip(&mut seen) {
                    *m *= kept;
                    *s += k * *m;
                }
            }
            // what is missing to the value
            seen.iter_mut().zip(&vs[head * vd..]).for_each(|(s, v)| *s = (v - *s) * beta);
            for ((row, k), q) in memory.chunks_exact_mut(vd).zip(&k).zip(&q) {
                for ((m, s), o) in row.iter_mut().zip(&seen).zip(out.iter_mut()) {
                    *m += k * s;
                    *o += q * *m;
                }
            }
            // of a guess that was right the output was given with it
            let Some(r) = r.checked_sub(right) else { continue };
            rms_norm(out, &g.norm, s.eps);
            out.iter_mut().zip(&z[(r * heads + head) * vd..]).for_each(|(o, z)| *o *= silu(*z));
        }
    };
    let one = |head: usize, memory: &mut [f32]| {
        let mut out = vec![0.0; rows * vd];
        let (known, guesses) = out.split_at_mut(sure * vd);
        pass(head, memory, 0, known);
        if !guesses.is_empty() {
            // a guess leaves the memory as it is
            pass(head, &mut memory.to_vec(), sure, guesses);
        }
        out
    };
    let outs: Vec<Vec<f32>> = state.memory.par_chunks_exact_mut(kd * vd).enumerate().map(|(head, m)| one(head, m)).collect();
    let mut y = vec![0.0; (rows - right) * heads * vd];
    for (i, y) in y.chunks_exact_mut(vd).enumerate() {
        y.copy_from_slice(&outs[i % heads][(right + i / heads) * vd..][..vd]);
    }
    state.recent = recent;
    state.guessed = [&h[(sure - right) * hidden..], &qkv[(sure - right) * channels..]].map(<[f32]>::to_vec);
    let mut a = Activations::default();
    a.set(&y, heads * vd);
    a
}
