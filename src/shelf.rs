//! The conversations that others take the model from, kept in files until somebody comes back for
//! them: to read one again takes a minute where the disk takes a fraction of a second. The files
//! have no name, and are gone with the program.

use crate::model::{KV_STEP, Model, Place};
use crate::text::Text;
use crate::{Result, sys};
use std::fs::File;
use std::path::PathBuf;

/// Tokens that are worth the disk's time: some 5 seconds of reading.
const LEAST: usize = 256;
/// Tokens at the end of a prompt that the next one may write otherwise.
pub(crate) const TAIL: usize = 16;
/// The conversations whose prompts are remembered, to know when they go on.
const SEEN: usize = 32;
/// The beginnings kept before anybody else started with them, at most: they are of no use where each
/// conversation has other instructions, as when these carry what was found for its question.
const GUESSES: usize = 4;

pub struct Shelf {
    dir: PathBuf,
    /// In bytes.
    most: u64,
    /// The last one used at the end.
    saved: Vec<Saved>,
    made: u64,
    /// The last prompt of each conversation, the latest at the end.
    seen: Vec<Vec<u32>>,
    /// Whether to keep those that nobody has come back to yet: once one of them had to be read again.
    all: bool,
    /// Of the conversation that the model holds: how long its last prompt was,
    prompt: usize,
    /// whether that was not its first,
    going: bool,
    /// and the file where it was, to write there only what is new.
    from: Option<u64>,
}

struct Saved {
    id: u64,
    file: File,
    tokens: Vec<u32>,
    place: Place,
    prompt: usize,
    /// The beginning of several, and the model could not go back to it from a longer one.
    fixed: bool,
    used: bool,
}

pub(crate) fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

/// Whether what shares `same` tokens with a conversation goes on from its prompt.
fn goes_on(prompt: usize, same: usize) -> bool {
    same + TAIL >= prompt && 2 * same >= prompt
}

impl Shelf {
    pub fn new(dir: PathBuf, most: u64) -> Shelf {
        Shelf { dir, most, saved: Vec::new(), made: 0, seen: Vec::new(), all: false, prompt: 0, going: false, from: None }
    }

    /// The bytes of its files.
    pub fn bytes(&self, model: &Model) -> u64 {
        self.saved.iter().map(|s| model.file_bytes(s.tokens.len())).sum()
    }

    /// Before the model reads the prompt `ids`: what it holds is kept if somebody may come back for
    /// it, and what was kept of this conversation is brought back. Where to `keep` what has to be
    /// read again of the beginning that others had too, and of the first `opening` tokens, which
    /// others will have.
    pub fn turn(&mut self, model: &mut Model, held: &mut Vec<u32>, ids: &[u32], opening: usize, text: &Text) -> Vec<usize> {
        // one token has to be computed, to know what follows it
        let most = &ids[..ids.len() - 1];
        let same = common(held, most);
        let here = model.reach(&model.place(held.len()), same);
        let there = |s: &Saved| model.reach(&s.place, common(&s.tokens, most));
        let best = self.saved.iter().map(|s| (there(s), s.id)).max().filter(|b| b.0 >= here + LEAST);
        let known = best.map_or(here, |b| b.0);

        let before = self.seen.iter().rposition(|p| goes_on(p.len(), common(p, ids))).map(|i| self.seen.remove(i));
        self.all |= before.as_ref().is_some_and(|p| common(p, ids) >= known + LEAST);
        if !goes_on(self.prompt, same) && held.len() >= here + LEAST {
            // unless this goes back to what it was
            if (self.going || self.all) && best.is_none_or(|b| Some(b.1) != self.from) {
                self.keep(model, held, false, best.map(|b| b.1));
            }
            self.from = None;
        }
        (self.prompt, self.going) = (ids.len(), before.is_some());
        if let Some(i) = best.and_then(|b| self.saved.iter().position(|s| s.id == b.1)) {
            self.bring(model, held, most, i);
        }

        let shared = self.seen.iter().map(|p| common(p, ids)).max().unwrap_or(0);
        // some can go back to it in the conversation itself
        let guess = !model.goes_back() && self.saved.iter().filter(|s| s.fixed && !s.used).count() < GUESSES;
        self.seen.push(ids.into());
        if self.seen.len() > SEEN {
            self.seen.remove(0);
        }
        let mut places = vec![known];
        for shared in [shared, if guess { opening } else { 0 }] {
            // where the message in which they part starts: others will part somewhere else in it
            let start = ids[..shared].iter().rposition(|&id| text.is_special(id)).map_or(0, |i| i + 1);
            let at = if shared < start + LEAST { start } else { shared - TAIL };
            if at >= places[places.len() - 1] + LEAST {
                places.push(at);
            }
        }
        places.split_off(1)
    }

    /// Writes what the model holds: a conversation, or the `beginning` of several. What was used the
    /// longest ago makes room for it, all but `spare`.
    pub fn keep(&mut self, model: &mut Model, held: &[u32], beginning: bool, spare: Option<u64>) {
        let fixed = beginning && !model.goes_back();
        let old = self.from.filter(|_| !fixed).and_then(|id| self.saved.iter().position(|s| s.id == id)).map(|i| self.saved.remove(i));
        let bytes = model.file_bytes(held.len());
        while self.bytes(model) + bytes > self.most {
            let Some(i) = self.saved.iter().position(|s| Some(s.id) != spare) else { return };
            // nobody came back for it: they may not come back for the next ones either
            self.all &= self.saved.remove(i).used;
        }
        let id = self.made;
        let write = || -> Result<Saved> {
            let mut s = match old {
                Some(s) => s,
                None => Saved {
                    id,
                    file: sys::nameless(&self.dir, id)?,
                    tokens: Vec::new(),
                    place: Place::default(),
                    prompt: 0,
                    fixed,
                    used: false,
                },
            };
            s.file.set_len(bytes)?;
            model.save(&s.file, common(&s.tokens, held) / KV_STEP)?;
            (s.tokens, s.place, s.prompt) = (held.into(), model.place(held.len()), if beginning { held.len() } else { self.prompt });
            Ok(s)
        };
        match write() {
            Ok(s) => {
                self.made += 1;
                if !fixed {
                    self.from = Some(s.id);
                }
                self.saved.push(s);
            }
            Err(e) => {
                eprintln!("phoenix: conversations are no longer kept on disk, and are read again when they come back: {e}");
                (self.most, self.from) = (0, None);
            }
        }
    }

    /// Brings back what `ids` can use of the conversation `i`.
    fn bring(&mut self, model: &mut Model, held: &mut Vec<u32>, ids: &[u32], i: usize) {
        let mut s = self.saved.remove(i);
        let same = common(&s.tokens, ids);
        let len = model.reach(&s.place, same);
        match model.restore(&s.file, &s.place, len, common(held, &s.tokens) / KV_STEP) {
            Ok(()) => {
                held.clone_from(&s.tokens);
                held.truncate(model.rewind(same));
                self.from = (!s.fixed && goes_on(s.prompt, len)).then_some(s.id);
                s.used = true;
                self.saved.push(s);
            }
            Err(e) => {
                eprintln!("phoenix: a conversation cannot be brought back, and is read again: {e}");
                held.truncate(model.rewind(0));
                self.from = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Options;
    use std::path::Path;

    struct Dir(PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The scores after `ids`, as `Engine::answer` gets them.
    fn read(m: &mut Model, held: &mut Vec<u32>, ids: &[u32]) -> Vec<f32> {
        held.truncate(m.rewind(common(held, &ids[..ids.len() - 1])));
        let scores = m.forward(&ids[held.len()..], held.len(), &mut || false).unwrap().unwrap();
        *held = ids.to_vec();
        scores
    }

    #[test]
    fn what_cannot_be_brought_back_is_read_again() {
        for arch in ["qwen3", "qwen35moe", "qwen35", "gemma4"] {
            let dir = Dir(std::env::temp_dir().join(format!("phoenix-{}-lost-{arch}", std::process::id())));
            let gguf = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/families/{arch}.gguf"));
            crate::import::import(&gguf, &dir.0, |_, _| ()).unwrap();
            let load = || Model::load(&dir.0, &Options { ram: 1 << 30, context: 700, chunk: 64, threads: 2, readers: 2 }).unwrap();
            let (text, mut m) = (Text::load(&dir.0).unwrap(), load());
            let mut shelf = Shelf::new(dir.0.join("shelf"), 1 << 30);
            let talk = |i: u32, turn: u32| (0..300 + 20 * turn).map(|t| (t * t * i + t * 7 + i) % 400).collect::<Vec<u32>>();
            let mut held = Vec::new();
            // the first one is lost: until it came back, nobody knew that it would
            for turn in 0..4 {
                for i in [1, 2] {
                    shelf.turn(&mut m, &mut held, &talk(i, turn), 0, &text);
                    assert_eq!((turn, i) > (1, 1), common(&held, &talk(i, turn)) > 256, "{arch}, turn {turn} of {i}");
                    read(&mut m, &mut held, &talk(i, turn));
                }
            }
            assert_eq!(shelf.saved.len(), 2, "{arch}");
            shelf.saved.iter().for_each(|s| s.file.set_len(5000).unwrap());
            shelf.turn(&mut m, &mut held, &talk(1, 4), 0, &text);
            assert!(held.is_empty(), "{arch}");
            assert_eq!(read(&mut m, &mut held, &talk(1, 4)), read(&mut load(), &mut Vec::new(), &talk(1, 4)), "{arch}");
        }
    }
}
