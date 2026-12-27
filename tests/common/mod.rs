#![allow(dead_code)]
pub mod mobile;
use phoenix::model::Model;
use std::path::{Path, PathBuf};

pub fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixture")
}

/// A copy of the fixture with its model file edited, removed when dropped.
pub struct Edited(pub PathBuf);
impl Drop for Edited {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub fn edited(name: &str, edit: impl FnOnce(&mut Vec<u8>)) -> Edited {
    let dir = std::env::temp_dir().join(format!("phoenix-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for e in std::fs::read_dir(fixture()).unwrap() {
        let p = e.unwrap().path();
        std::fs::copy(&p, dir.join(p.file_name().unwrap())).unwrap();
    }
    let model = dir.join("model.colibri.gguf");
    let mut b = std::fs::read(&model).unwrap();
    edit(&mut b);
    std::fs::write(&model, b).unwrap();
    Edited(dir)
}

/// An empty directory, removed when dropped.
pub fn empty(name: &str) -> Edited {
    let dir = std::env::temp_dir().join(format!("phoenix-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    Edited(dir)
}

/// The position just after the first `key` in the file.
pub fn after(b: &[u8], key: &str) -> usize {
    b.windows(key.len()).position(|w| w == key.as_bytes()).unwrap() + key.len()
}

/// A tiny model of tests/families, imported; removed when dropped.
pub fn family(arch: &str, test: &str) -> Edited {
    let dir = std::env::temp_dir().join(format!("phoenix-{}-{test}-{arch}", std::process::id()));
    let gguf = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/families").join(format!("{arch}.gguf"));
    phoenix::import::import(&gguf, &dir, |_, _| ()).unwrap();
    Edited(dir)
}

/// The scores after each of `ids`, which go on after `pos` tokens.
pub fn each(m: &mut Model, ids: &[u32], pos: usize) -> Vec<f32> {
    let mut scores = m.forward_each(ids, pos, &mut || false).unwrap().unwrap();
    (0..ids.len()).flat_map(|row| m.scores(&mut scores, row).to_vec()).collect()
}
