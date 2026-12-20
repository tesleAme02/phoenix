//! Guesses at the tokens that follow, from the text so far, to check several in one step. The
//! experts they share are read once, so copying a long passage is much faster.

/// Guesses checked at once.
const MOST: usize = 31;
/// Tokens that must repeat before anything is guessed. Checking a guess costs over half of what
/// a token does, so it pays only while a passage is being copied.
const LEAST: usize = 16;
/// The guesses after the shortest match: few, as that is where most are wrong.
const FIRST: usize = 4;

/// What followed the longest earlier match of the end of `text`: the longer the match, the more.
pub fn draft(text: &[u32], most: usize) -> &[u32] {
    let cap = LEAST + MOST;
    let matched = |end: usize| text[..end].iter().rev().zip(text.iter().rev()).take(cap).take_while(|(a, b)| a == b).count();
    // among equals, one with enough after it, and then the latest
    let best = (LEAST..text.len()).map(|end| (matched(end), (text.len() - end).min(MOST), end)).max();
    best.filter(|b| b.0 >= LEAST).map_or(&[], |(n, _, end)| &text[end..text.len().min(end + (n - LEAST + FIRST).min(MOST).min(most))])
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
    pub fn step(&self, left: usize) -> (Vec<u32>, usize) {
        let guesses = draft(&self.text, left.saturating_sub(1));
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
