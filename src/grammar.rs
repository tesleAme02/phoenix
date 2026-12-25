//! What may be written next: a grammar, and the places in it where a text may be. It is followed
//! byte by byte, as tokens end anywhere.

use std::sync::Arc;

/// Where a symbol is in its grammar.
pub type Place = u32;
/// The end of a part: what follows is up to who asked for it.
pub const END: Place = 0;
/// Parts inside of others: serde_json reads no more than 128.
const DEEP: usize = 100;
/// The digits of a number, which some models would go on with for ever; and the blanks of a line.
const DIGITS: u32 = 18;
const BLANKS: u32 = 40;

pub enum Symbol {
    Text(Box<[u8]>),
    /// The rest of a JSON string and its closing quote, of so many characters.
    Quoted {
        min: u32,
        max: u32,
    },
    /// A key that is none of these, and the byte that ends it.
    Key {
        not: Vec<Box<[u8]>>,
        end: u8,
    },
    /// Anything up to one of the marks, of so many characters. If it `ends`, so may the whole text,
    /// anywhere in it.
    Until {
        marks: Vec<Mark>,
        ends: bool,
        min: u32,
        max: u32,
    },
    Number {
        integer: bool,
    },
    /// The space that JSON may have, if any: up to two ends of line, and blanks.
    Space,
    /// One of these ways to go on. END is a way too.
    Any(Vec<Place>),
    /// A part that is written elsewhere, perhaps by itself.
    Part(Place),
    /// Things with something between them: the fields, each once and in any order, and any number of
    /// others.
    List {
        /// Where each is, and whether it has to be there.
        fields: Vec<(Place, bool)>,
        other: Option<Place>,
        between: Place,
        min: u32,
        max: u32,
    },
}

/// Its first byte is not in it again: that makes it easy to find.
pub struct Mark {
    pub text: &'static str,
    /// What follows it. None if it may not be written.
    pub then: Option<Place>,
    /// It is a mark only if nothing but space comes before.
    pub first: bool,
}

/// Symbols, each with the place of what follows it.
pub struct Grammar {
    symbols: Vec<(Symbol, Place)>,
}

impl Default for Grammar {
    fn default() -> Self {
        // the end has a place, which nobody looks at
        Grammar { symbols: vec![(Symbol::Space, END)] }
    }
}

impl Grammar {
    /// A symbol before `next`: a grammar is written from its end.
    pub fn add(&mut self, symbol: Symbol, next: Place) -> Place {
        self.symbols.push((symbol, next));
        (self.symbols.len() - 1) as Place
    }
    pub fn text(&mut self, text: &str, next: Place) -> Place {
        if text.is_empty() { next } else { self.add(Symbol::Text(text.as_bytes().into()), next) }
    }
    /// A place for a part that is not written yet, so that it can be in itself.
    pub fn later(&mut self) -> Place {
        self.add(Symbol::Any(Vec::new()), END)
    }
    pub fn now(&mut self, later: Place, part: Place) {
        self.symbols[later as usize].0 = Symbol::Any(vec![part]);
    }

    fn step(&self, stacks: Vec<Vec<At>>, byte: Option<u8>) -> Vec<Vec<At>> {
        let mut out = Vec::with_capacity(stacks.len());
        for stack in stacks {
            self.advance(stack, byte, &mut out);
        }
        out
    }

    /// Where `stack` may be after a byte, added to `out`; or if the text may end there, after None.
    fn advance(&self, mut stack: Vec<At>, byte: Option<u8>, out: &mut Vec<Vec<At>>) {
        loop {
            let Some(&at) = stack.last() else {
                if byte.is_none() {
                    out.push(stack);
                }
                return;
            };
            let (symbol, next) = &self.symbols[at.place as usize];
            // where it is after the byte in this same symbol, or None if it is done with it
            let after = match (symbol, byte) {
                (Symbol::Any(ways), _) => {
                    let Some((last, others)) = ways.split_last() else { return };
                    for way in others {
                        let mut other = stack.clone();
                        go(&mut other, *way);
                        self.advance(other, byte, out);
                    }
                    go(&mut stack, *last);
                    continue;
                }
                (Symbol::Part(part), _) => {
                    go(&mut stack, *next);
                    if stack.len() >= DEEP {
                        return;
                    }
                    stack.push(At::new(*part));
                    continue;
                }
                (Symbol::List { fields, other, between, min, max }, _) => {
                    let unseen = |i: usize| at.seen >> i & 1 == 0;
                    if at.state != BETWEEN && at.n >= *min && !fields.iter().enumerate().any(|(i, f)| f.1 && unseen(i)) {
                        let mut done = stack.clone();
                        go(&mut done, *next);
                        self.advance(done, byte, out);
                    }
                    let more = at.n < *max && (other.is_some() || (0..fields.len()).any(unseen));
                    if !more || stack.len() >= DEEP {
                        return;
                    }
                    let top = stack.len() - 1;
                    if at.state == ITEM && *between != END {
                        stack[top].state = BETWEEN;
                        stack.push(At::new(*between));
                        continue;
                    }
                    stack[top] = At { state: ITEM, n: at.n + 1, ..at };
                    for (i, field) in fields.iter().enumerate().filter(|f| unseen(f.0)) {
                        let mut with = stack.clone();
                        with[top].seen |= 1 << i;
                        with.push(At::new(field.0));
                        self.advance(with, byte, out);
                    }
                    let Some(other) = other else { return };
                    stack.push(At::new(*other));
                    continue;
                }
                // these may be over without saying so
                (Symbol::Space, _) => match byte {
                    Some(b'\n') if at.n == 0 && at.state < 2 => Some(At { state: at.state + 1, ..at }),
                    Some(b' ' | b'\t') if at.n < BLANKS => Some(At { n: at.n + 1, ..at }),
                    _ => {
                        go(&mut stack, *next);
                        continue;
                    }
                },
                (Symbol::Number { integer }, _) => match byte.and_then(|b| number(at, b, *integer)) {
                    None if matches!(at.state, ZERO | WHOLE | PART | POWER) => {
                        go(&mut stack, *next);
                        continue;
                    }
                    None => return,
                    some => some,
                },
                (Symbol::Until { ends, .. }, None) => {
                    if *ends {
                        out.push(stack);
                    }
                    return;
                }
                (_, None) => return,
                (Symbol::Text(text), Some(b)) => {
                    if text[at.n as usize] != b {
                        return;
                    }
                    Some(At { n: at.n + 1, ..at }).filter(|a| (a.n as usize) < text.len())
                }
                (Symbol::Quoted { min, max }, Some(b)) => match string(at, b) {
                    None if b == b'"' && at.state == 0 && at.n >= *min => None,
                    Some(a) if a.n <= *max => Some(a),
                    _ => return,
                },
                (Symbol::Key { not, end }, Some(b)) => {
                    let same = |k: &[u8]| k.get(at.n as usize) == Some(&b);
                    let named = |i: usize| at.n == 0 || at.seen >> i & 1 == 1;
                    if b == *end {
                        if at.n == 0 || not.iter().enumerate().any(|(i, k)| named(i) && k.len() == at.n as usize) {
                            return;
                        }
                        None
                    } else if b.is_ascii_alphanumeric() || b"_-.$".contains(&b) || *end == b'"' && matches!(b, b' '..=b'~') && b != b'\\' {
                        let seen = not.iter().enumerate().filter(|(i, k)| named(*i) && same(k)).fold(0, |s, k| s | 1 << k.0);
                        Some(At { n: at.n + 1, seen, ..at })
                    } else {
                        return;
                    }
                }
                (Symbol::Until { marks, min, max, .. }, Some(b)) => {
                    let begin = |from: u32, begun: bool| {
                        let goes = |(i, m): &(usize, &Mark)| {
                            (from == 0 || at.seen >> i & 1 == 1) && m.text.as_bytes()[from as usize] == b && !(m.first && begun)
                        };
                        marks.iter().enumerate().filter(goes).fold(0u64, |s, m| s | 1 << m.0)
                    };
                    // what looked like a mark and is none was text
                    let (mut seen, mut n, mut begun) = (begin(at.n, at.state == 1), at.n + 1, at.state == 1);
                    if seen == 0 && at.n > 0 {
                        begun = true;
                        (seen, n) = (begin(0, true), 1);
                    }
                    if seen == 0 {
                        begun |= !b.is_ascii_whitespace();
                        n = 0;
                    }
                    // the bytes of a mark are a character each
                    let chars = at.chars + (b & 0xC0 != 0x80) as u32;
                    if chars - n > *max {
                        return;
                    }
                    let whole = marks.iter().enumerate().find(|(i, m)| seen >> i & 1 == 1 && m.text.len() == n as usize);
                    match whole {
                        Some((_, m)) => {
                            let Some(then) = m.then.filter(|_| chars - n >= *min) else { return };
                            go(&mut stack, then);
                            break;
                        }
                        None => Some(At { seen, n, chars, state: begun as u8, ..at }),
                    }
                }
            };
            match after {
                Some(a) => *stack.last_mut().expect("it was there") = a,
                None => go(&mut stack, *next),
            }
            break;
        }
        if !out.contains(&stack) {
            out.push(stack);
        }
    }
}

/// How far a symbol is written. What each number means is up to the symbol.
#[derive(Clone, Copy, PartialEq)]
struct At {
    place: Place,
    n: u32,
    chars: u32,
    state: u8,
    seen: u64,
}

impl At {
    fn new(place: Place) -> At {
        At { place, n: 0, chars: 0, state: 0, seen: 0 }
    }
}

/// Leaves the symbol on top for another, or for what follows its part.
fn go(stack: &mut Vec<At>, next: Place) {
    match stack.last_mut() {
        Some(_) if next == END => drop(stack.pop()),
        Some(top) => *top = At::new(next),
        None => {}
    }
}

/// The states of a list: nothing yet, after one of its things, and after what goes between them.
const ITEM: u8 = 1;
const BETWEEN: u8 = 2;

/// Those of a number where it may end.
const ZERO: u8 = 2;
const WHOLE: u8 = 3;
const PART: u8 = 5;
const POWER: u8 = 8;

fn number(at: At, b: u8, integer: bool) -> Option<At> {
    let go = |state, n| Some(At { state, n, ..at });
    match (at.state, b) {
        (0, b'-') => go(1, 0),
        (0, b'0') => go(ZERO, 0),
        // -0 is not an integer for everybody
        (1, b'0') if !integer => go(ZERO, 0),
        (0 | 1, b'1'..=b'9') => go(WHOLE, 1),
        (WHOLE, b'0'..=b'9') if at.n < DIGITS => go(WHOLE, at.n + 1),
        (ZERO | WHOLE, b'.') if !integer => go(4, 0),
        (4 | PART, b'0'..=b'9') if at.n < DIGITS => go(PART, at.n + 1),
        (ZERO | WHOLE | PART, b'e' | b'E') if !integer => go(6, 0),
        (6, b'+' | b'-') => go(7, 0),
        (6 | 7 | POWER, b'0'..=b'9') if at.n < 2 => go(POWER, at.n + 1),
        _ => None,
    }
}

/// Inside a JSON string: its characters are UTF-8, and its escapes those of JSON, with surrogates
/// only in pairs. None for what cannot follow, and for the quote that closes it.
fn string(at: At, b: u8) -> Option<At> {
    let hex = b.is_ascii_hexdigit();
    let state = match (at.state, b) {
        (0, b'\\') => 1,
        (0, 0x20..=0x7F) if b != b'"' => 0,
        // the bytes that a character still needs: 20 and how many, and those that limit the next
        (0, 0xC2..=0xDF) => 21,
        (0, 0xE0) => 24,
        (0, 0xED) => 25,
        (0, 0xE1..=0xEF) => 22,
        (0, 0xF0) => 26,
        (0, 0xF1..=0xF3) => 23,
        (0, 0xF4) => 27,
        (1, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => 0,
        (1, b'u') => 2,
        // the four digits; after d, the second says whether it is half of a pair
        (2, b'd' | b'D') => 3,
        (2, _) if hex => 4,
        (3, b'0'..=b'7') => 5,
        (3, b'8' | b'9' | b'a' | b'b' | b'A' | b'B') => 7,
        (4 | 5, _) if hex => at.state + 1,
        (6, _) if hex => 0,
        (7 | 8, _) if hex => at.state + 1,
        (9, b'\\') => 10,
        (10, b'u') => 11,
        (11, b'd' | b'D') => 12,
        (12, b'c'..=b'f' | b'C'..=b'F') => 5,
        (21, 0x80..=0xBF) => 0,
        (22 | 23, 0x80..=0xBF) => at.state - 1,
        (24, 0xA0..=0xBF) | (25, 0x80..=0x9F) => 21,
        (26, 0x90..=0xBF) | (27, 0x80..=0x8F) => 22,
        _ => return None,
    };
    Some(At { state, n: at.n + (at.state == 0) as u32, ..at })
}

/// A text that follows a grammar.
#[derive(Clone)]
pub struct Walker {
    grammar: Arc<Grammar>,
    /// Everywhere it may be: the parts it is in, the innermost last. None, and it is nowhere.
    stacks: Vec<Vec<At>>,
}

impl Walker {
    pub fn new(grammar: Grammar, start: Place) -> Walker {
        Walker { grammar: Arc::new(grammar), stacks: vec![vec![At::new(start)]] }
    }
    pub fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.stacks = self.grammar.step(std::mem::take(&mut self.stacks), Some(b));
        }
    }
    pub fn allows(&self, bytes: &[u8]) -> bool {
        let mut stacks = self.stacks.clone();
        bytes.iter().all(|b| {
            stacks = self.grammar.step(std::mem::take(&mut stacks), Some(*b));
            !stacks.is_empty()
        })
    }
    pub fn may_end(&self) -> bool {
        !self.grammar.step(self.stacks.clone(), None).is_empty()
    }
    /// It has to end: nothing can follow.
    pub fn over(&self) -> bool {
        self.stacks.iter().all(Vec::is_empty)
    }
}
