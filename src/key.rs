//! The keys that `phoenix key` makes for the server's clients. What is kept of each only
//! recognizes it, its SHA-256: who reads the file cannot use it.

use crate::serve::hex;
use crate::{Error, Result};
use std::fmt::Display;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// As OpenAI's begin, for the clients that look at it.
const PREFIX: &str = "sk-phoenix-";

pub struct Key {
    pub name: String,
    /// In seconds since 1970.
    pub made: u64,
    hash: String,
}

impl Key {
    pub fn is(&self, key: &str) -> bool {
        same(&self.hash, &sha256(key.as_bytes()))
    }
}

/// The file that keeps them, a line each: its name, when it was made and its hash.
pub struct Keys(PathBuf);

impl Keys {
    pub fn at(file: PathBuf) -> Keys {
        Keys(file)
    }

    /// The user's own.
    pub fn own() -> Option<Keys> {
        std::env::home_dir().filter(|h| h.is_absolute()).map(|h| Keys(h.join(".phoenix").join("keys")))
    }

    /// What it means that none is left.
    pub fn closed(&self) -> String {
        format!(
            "There are no keys left: nobody can use the server until phoenix key new NAME makes one. \
             To serve without keys, delete {} and start it again.",
            self.0.display()
        )
    }

    fn wrong(&self, why: impl Display) -> Error {
        Error::Format(format!("{}: {why}", self.0.display()))
    }

    /// None if there has never been one. With none left there is a list, and nobody in it.
    pub fn list(&self) -> Result<Option<Vec<Key>>> {
        let text = match fs::read_to_string(&self.0) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            r => r.map_err(|e| self.wrong(e))?,
        };
        let key = |(i, line): (usize, &str)| {
            let key = match line.split(' ').collect::<Vec<_>>()[..] {
                [name, made, hash] if hash.len() == 64 => made.parse().ok().map(|made| Key { name: name.into(), made, hash: hash.into() }),
                _ => None,
            };
            key.ok_or_else(|| self.wrong(format!("line {} is damaged: delete it, and make that key again", i + 1)))
        };
        text.lines().enumerate().map(key).collect::<Result<_>>().map(Some)
    }

    /// The new key, which is not kept: this is the only time it can be seen.
    pub fn make(&self, name: &str) -> Result<String> {
        if name.is_empty() || name.chars().count() > 64 || name.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(Error::Format("a key's name is one word, of up to 64 letters".into()));
        }
        let mut keys = self.list()?.unwrap_or_default();
        if keys.iter().any(|k| k.name == name) {
            return Err(Error::Format(format!("there is a key called {name} already: revoke it first, or choose another name")));
        }
        let mut random = [0; 32];
        getrandom::fill(&mut random).map_err(|e| Error::Unsupported(format!("the system gives no random numbers: {e}")))?;
        let key = format!("{PREFIX}{}", hex(&random));
        let made = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        keys.push(Key { name: name.into(), made, hash: sha256(key.as_bytes()) });
        self.write(&keys)?;
        Ok(key)
    }

    /// How many are left.
    pub fn revoke(&self, name: &str) -> Result<usize> {
        let mut keys = self.list()?.unwrap_or_default();
        let i = keys.iter().position(|k| k.name == name).ok_or_else(|| Error::Format(format!("there is no key called {name}")))?;
        keys.remove(i);
        self.write(&keys)?;
        Ok(keys.len())
    }

    // shortcut: of two changes at the same time one is lost; lock the file if programs come to make keys
    fn write(&self, keys: &[Key]) -> Result<()> {
        let (mut dir, mut open) = (DirBuilder::new(), OpenOptions::new());
        dir.recursive(true);
        open.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
            dir.mode(0o700);
            open.mode(0o600);
        }
        let text: String = keys.iter().map(|k| format!("{} {} {}\n", k.name, k.made, k.hash)).collect();
        // changed in one step, so that the server never reads half of it
        let new = self.0.with_extension("new");
        let write = || {
            dir.create(self.0.parent().unwrap_or(&self.0))?;
            let mut file = open.open(&new)?;
            file.write_all(text.as_bytes())?;
            file.sync_all()?;
            fs::rename(&new, &self.0)
        };
        write().map_err(|e| self.wrong(e))
    }
}

/// Compared whole, so that the time it takes tells nothing of where it differs.
pub fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

/// FIPS 180-4's, in hexadecimal.
fn sha256(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut padded = data.to_vec();
    padded.push(0x80);
    padded.resize((data.len() + 9).next_multiple_of(64) - 8, 0);
    padded.extend((data.len() as u64 * 8).to_be_bytes());
    for block in padded.chunks(64) {
        let mut w = [0; 64];
        for (w, b) in w.iter_mut().zip(block.chunks(4)) {
            *w = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let (a, b) = (w[i - 15], w[i - 2]);
            let a = a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3);
            let b = b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10);
            w[i] = a.wrapping_add(b).wrapping_add(w[i - 16]).wrapping_add(w[i - 7]);
        }
        let mut now = h;
        for i in 0..64 {
            let [a, b, c, d, e, f, g, last] = now;
            let s = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let one = last.wrapping_add(s).wrapping_add((e & f) ^ (!e & g)).wrapping_add(K[i]).wrapping_add(w[i]);
            let s = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let two = s.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            now = [one.wrapping_add(two), a, b, c, d.wrapping_add(one), e, f, g];
        }
        for (h, now) in h.iter_mut().zip(now) {
            *h = h.wrapping_add(now);
        }
    }
    h.iter().map(|h| format!("{h:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::sha256;

    #[test]
    fn sha256_as_published() {
        let a = |n: usize| "a".repeat(n);
        for (text, hash) in [
            // FIPS 180-4's examples
            (String::new(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            ("abc".into(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (
                "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".into(),
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (a(1_000_000), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"),
            // around the lengths that need one more block, as `shasum -a 256` gives them
            (a(55), "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"),
            (a(56), "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"),
            (a(63), "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34"),
            (a(64), "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"),
            (a(65), "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0"),
        ] {
            assert_eq!(sha256(text.as_bytes()), hash, "{} letters", text.len());
        }
    }
}
