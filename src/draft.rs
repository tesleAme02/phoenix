//! Guesses at the tokens that follow, from the text so far, to check several in one step. The
//! experts they share are read once, so copying a long passage is much faster.

/// How many guesses follow a repetition.
#[derive(Clone, Copy)]
pub struct Limits {
    /// Tokens that must repeat before anything is guessed.
    least: usize,
    /// Guesses after those.
    first: usize,
    /// More, for each token more that repeats.
    each: usize,
    /// Checked at once.
    pub(crate) most: usize,
}

/// For a model with experts. The disk brings those of a guess too, and it costs over half of what a token
/// does: it pays only while a passage is being copied, and one is enough to see whether it is.
pub const WITH_EXPERTS: Limits = Limits { least: 12, first: 1, each: 1, most: 31 };
/// For one that is all in memory: the first guess costs a tenth of a token, and pays if one in ten is right.
pub const IN_MEMORY: Limits = Limits { least: 2, ..WITH_EXPERTS };
/// For Gemma 4, when its drafter guesses the same: most are right then, and each of a hundred tokens
/// at once costs a sixth of one by itself.
pub const WITH_DRAFTER: Limits = Limits { least: 16, first: 15, each: 2, most: 95 };

/// What followed the longest earlier match of the end of `text`, `left` tokens at most: the longer
/// the match, the more.
pub fn draft(text: &[u32], left: usize, l: Limits) -> &[u32] {
    let cap = l.least + l.most;
    let matched = |end: usize| text[..end].iter().rev().zip(text.iter().rev()).take(cap).take_while(|(a, b)| a == b).count();
    // among equals, one with enough after it, and then the latest
    let best = (l.least..text.len()).map(|end| (matched(end), (text.len() - end).min(l.most), end)).max();
    let guesses = |n: usize| (l.first + (n - l.least) * l.each).min(l.most).min(left);
    best.filter(|b| b.0 >= l.least).map_or(&[], |(n, _, end)| &text[end..text.len().min(end + guesses(n))])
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

    /// What there is before the token that is picked next, which the model holds.
    pub fn text(&self) -> &[u32] {
        &self.text
    }

    /// Goes back to the first `len` tokens.
    pub fn back_to(&mut self, len: usize) {
        self.text.truncate(len);
        self.held = len;
        self.guesses.clear();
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
