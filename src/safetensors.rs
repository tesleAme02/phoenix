//! A file of tensors as Hugging Face's safetensors writes them: the length of the header, the header, in
//! JSON, and the values.

use crate::formats::Kind;
use crate::{Error, Result, kernels as k, reader};
use serde_json::Value;
use std::fs::File;
use std::path::PathBuf;

pub(crate) struct Tensors {
    file: File,
    path: PathBuf,
    pub(crate) header: Value,
    /// Where the values start, and end.
    data: u64,
    size: u64,
}

impl Tensors {
    pub(crate) fn open(path: PathBuf) -> Result<Tensors> {
        let bad = |why: &str| Error::Format(format!("{}: {why}", path.display()));
        let file = File::open(&path).map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let size = file.metadata()?.len();
        let mut n = [0; 8];
        reader::read(&file, 0, &mut n, 8).map_err(|_| bad("the file is cut short"))?;
        let n = u64::from_le_bytes(n);
        if n > size - 8 {
            return Err(bad("this is no safetensors file, or it is cut short"));
        }
        let mut header = vec![0; n as usize];
        reader::read(&file, 8, &mut header, n as usize)?;
        let header: Value = serde_json::from_slice(&header).map_err(|_| bad("this is no safetensors file"))?;
        if !header.is_object() {
            return Err(bad("this is no safetensors file"));
        }
        Ok(Tensors { file, path, header, data: 8 + n, size })
    }

    pub(crate) fn bad(&self, why: String) -> Error {
        Error::Format(format!("{}: {why}", self.path.display()))
    }

    /// The rows and columns of a tensor.
    pub(crate) fn shape(&self, name: &str) -> Result<[usize; 2]> {
        let shape = self.header[name]["shape"].as_array().ok_or_else(|| self.bad(format!("no {name}")))?;
        let n = |i: usize| shape[i].as_u64().map(|n| n as usize);
        match shape.len() {
            0 => Some([1, 1]),
            1 => n(0).map(|cols| [1, cols]),
            2 => n(0).zip(n(1)).map(|(rows, cols)| [rows, cols]),
            _ => None,
        }
        .filter(|s| s[0] > 0 && s[1] > 0)
        .ok_or_else(|| self.bad(format!("{name} is no matrix")))
    }

    /// Where a tensor of this type and shape is in the file.
    fn find(&self, name: &str, ty: &str, value: usize, [rows, cols]: [usize; 2]) -> Result<u64> {
        let shape = self.shape(name)?;
        let t = &self.header[name];
        if shape != [rows, cols] || t["dtype"] != ty {
            let [r, c] = shape;
            return Err(self.bad(format!("{name} is {r} x {c} of {}, not {rows} x {cols} of {ty}", t["dtype"])));
        }
        let [from, to] = [0, 1].map(|i| t["data_offsets"][i].as_u64().unwrap_or(0));
        if to.checked_sub(from) != Some((rows * cols * value) as u64) || self.data.checked_add(to).is_none_or(|to| to > self.size) {
            return Err(self.bad(format!("the file is cut short: {name} ends after it")));
        }
        Ok(self.data + from)
    }

    /// `each` of the rows of a tensor whose values take so many bytes, with its number, as they are in
    /// the file, read some 1 MB at a time.
    pub(crate) fn bytes(
        &self,
        name: &str,
        (ty, value): (&str, usize),
        [rows, cols]: [usize; 2],
        mut each: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let (at, row) = (self.find(name, ty, value, [rows, cols])?, value * cols);
        let some = ((1 << 20) / row).clamp(1, rows);
        let mut buf = vec![0; some * row];
        for first in (0..rows).step_by(some) {
            let n = some.min(rows - first) * row;
            reader::read(&self.file, at + (first * row) as u64, &mut buf, n)?;
            buf[..n].chunks_exact(row).enumerate().try_for_each(|(r, b)| each(first + r, b))?;
        }
        Ok(())
    }

    /// The same of a tensor of BF16, or F32.
    pub(crate) fn rows(&self, name: &str, shape: [usize; 2], mut each: impl FnMut(usize, &[f32])) -> Result<()> {
        let (ty, kind) = if self.header[name]["dtype"] == "F32" { (("F32", 4), Kind::F32) } else { (("BF16", 2), Kind::Bf16) };
        let mut x = vec![0.0; shape[1]];
        self.bytes(name, ty, shape, |r, b| {
            k::dequantize(kind, b, &mut x)?;
            each(r, &x);
            Ok(())
        })
    }

    pub(crate) fn floats(&self, name: &str, shape: [usize; 2]) -> Result<Vec<f32>> {
        let mut v = Vec::new();
        self.rows(name, shape, |_, x| v.extend_from_slice(x))?;
        Ok(v)
    }
}
