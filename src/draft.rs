//! Guesses at the tokens that follow, from the text so far, to check several in one step. The
//! experts they share are read once, so copying a long passage is much faster.

/// Tokens that must repeat before anything is guessed.
const LEAST: usize = 16;

/// How many guesses follow a repetition.
#[derive(Clone, Copy)]
pub struct Limits {
    /// After the shortest.
    first: usize,
    /// More, for each token more that repeats.
    each: usize,
    /// Checked at once.
    pub(crate) most: usize,
}

/// For a model by itself. Checking a guess costs over half of what a token does, so it pays only
/// while a passage is being copied; and few after a short match, as that is where most are wrong.
pub const ALONE: Limits = Limits { first: 4, each: 1, most: 31 };
/// For Gemma 4, when its drafter guesses the same: most are right then, and each of a hundred tokens
/// at once costs a sixth of one by itself.
pub const WITH_DRAFTER: Limits = Limits { first: 15, each: 2, most: 95 };

/// What followed the longest earlier match of the end of `text`, `left` tokens at most: the longer
/// the match, the more.
pub fn draft(text: &[u32], left: usize, l: Limits) -> &[u32] {
    let cap = LEAST + l.most;
    let matched = |end: usize| text[..end].iter().rev().zip(text.iter().rev()).take(cap).take_while(|(a, b)| a == b).count();
    // among equals, one with enough after it, and then the latest
    let best = (LEAST..text.len()).map(|end| (matched(end), (text.len() - end).min(l.most), end)).max();
    let guesses = |n: usize| (l.first + (n - LEAST) * l.each).min(l.most).min(left);
    best.filter(|b| b.0 >= LEAST).map_or(&[], |(n, _, end)| &text[end..text.len().min(end + guesses(n))])
}

/// A text being written, and how much of it the model holds.
pub struct Draft {
    text: Vec<u32>,
    guesses: Vec<u32>,
    /// The guesses that came true.
    right: usize,
    held: usize,
}

impl Draft {
    /// After a prompt the model has read.
    pub fn new(text: Vec<u32>) -> Draft {
        Draft { held: text.len(), text, guesses: Vec::new(), right: 0 }
    }

    /// Which row of the last step's scores the next token is picked from.
    pub fn row(&self) -> usize {
        self.right
    }

    /// Adds a token. Whether it had been guessed: the scores after it are in the next row then,
    /// and otherwise it takes another step.
    pub fn push(&mut self, id: u32) -> bool {
        self.text.push(id);
        let guessed = self.guesses.get(self.right) == Some(&id);
        if guessed {
            self.right += 1;
            self.held += 1;
        }
        guessed
    }

    /// What to compute to write `left` tokens more, and after how many: the last token, and
    /// guesses.
    pub fn step(&self, left: usize, limits: Limits) -> (Vec<u32>, usize) {
        let guesses = draft(&self.text, left.saturating_sub(1), limits);
        (self.text.last().into_iter().chain(guesses).copied().collect(), self.held)
    }

    /// The model has computed `ids`, which `step` gave.
    pub fn computed(&mut self, mut ids: Vec<u32>) {
        ids.remove(0);
        (self.guesses, self.right) = (ids, 0);
        self.held += 1;
    }

    /// The tokens that the model holds.
    pub fn held(mut self) -> Vec<u32> {
        self.text.truncate(self.held);
        self.text
    }
}
