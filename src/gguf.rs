//! GGUF files, and the packed one that `phoenix import` writes: dense tensors as they were, and each
//! layer's experts packed in aligned slots (gate, up, down), one read each.

use crate::{Error, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

pub const ALIGN: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
}

impl Kind {
    fn from_ggml(id: u32) -> Option<Kind> {
        Some(match id {
            0 => Kind::F32,
            10 => Kind::Q2K,
            11 => Kind::Q3K,
            12 => Kind::Q4K,
            13 => Kind::Q5K,
            14 => Kind::Q6K,
            _ => return None,
        })
    }
    /// Values in a block, and the block's bytes.
    pub const fn block(self) -> (usize, usize) {
        match self {
            Kind::F32 => (1, 4),
            Kind::Q2K => (256, 84),
            Kind::Q3K => (256, 110),
            Kind::Q4K => (256, 144),
            Kind::Q5K => (256, 176),
            Kind::Q6K => (256, 210),
        }
    }
    /// Bytes of a row, or None if the row is not whole blocks.
    pub fn row_bytes(self, cols: usize) -> Option<usize> {
        let (n, b) = self.block();
        if cols.is_multiple_of(n) { (cols / n).checked_mul(b) } else { None }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub vocab: usize,
    pub context: usize,
    pub theta: f32,
    pub eps: f32,
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub kind: Kind,
    pub rows: usize,
    pub cols: usize,
    pub offset: u64,
    pub bytes: usize,
}

/// One expert: where it is, and its gate, up and down one after the other.
#[derive(Clone, Copy, Debug)]
pub struct ExpertSlot {
    pub offset: u64,
    pub bytes: usize,
    pub kinds: [Kind; 3],
    pub parts: [usize; 3],
}

struct PackedLayer {
    offset: u64,
    stride: u64,
    kinds: [Kind; 3],
    parts: [usize; 3],
}

pub struct Gguf {
    path: PathBuf,
    size: u64,
    config: Config,
    tensors: HashMap<String, Tensor>,
    packed: Vec<PackedLayer>,
}

fn bad(m: impl Into<String>) -> Error {
    Error::Format(m.into())
}

pub(crate) enum Value {
    Int(u64),
    Float(f64),
    Bool(bool),
    Str(String),
    Ints(Vec<u64>),
    Strs(Vec<String>),
    Other,
}

struct Header<R> {
    r: R,
    /// Bytes not read yet: every count in the file is checked against it before it is believed.
    left: u64,
}

impl<R: Read> Header<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0; N];
        self.take(N as u64)?;
        self.r.read_exact(&mut b)?;
        Ok(b)
    }
    fn take(&mut self, n: u64) -> Result<()> {
        self.left = self.left.checked_sub(n).ok_or_else(|| bad("GGUF: the file is cut short"))?;
        Ok(())
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn skip(&mut self, n: u64) -> Result<()> {
        self.take(n)?;
        std::io::copy(&mut (&mut self.r).take(n), &mut std::io::sink())?;
        Ok(())
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        self.take(n)?;
        let mut b = Vec::new();
        (&mut self.r).take(n).read_to_end(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
    fn value(&mut self, ty: u32, keep: bool) -> Result<Value> {
        Ok(match ty {
            0 => Value::Int(self.bytes::<1>()?[0] as u64),
            7 => Value::Bool(self.bytes::<1>()?[0] != 0),
            2 => Value::Int(u16::from_le_bytes(self.bytes()?) as u64),
            4 => Value::Int(self.u32()? as u64),
            10 => Value::Int(self.u64()?),
            5 => Value::Int(u64::try_from(i32::from_le_bytes(self.bytes()?)).unwrap_or(u64::MAX)),
            11 => Value::Int(u64::try_from(i64::from_le_bytes(self.bytes()?)).unwrap_or(u64::MAX)),
            6 => Value::Float(f32::from_le_bytes(self.bytes()?) as f64),
            12 => Value::Float(f64::from_le_bytes(self.bytes()?)),
            8 => Value::Str(self.string()?),
            1 => self.skip(1).map(|_| Value::Other)?,
            3 => self.skip(2).map(|_| Value::Other)?,
            9 => {
                let (ety, n) = (self.u32()?, self.u64()?);
                let size = match ety {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    10..=12 => 8,
                    8 => {
                        let mut v = Vec::new();
                        for _ in 0..n {
                            if keep {
                                v.push(self.string()?);
                            } else {
                                let len = self.u64()?;
                                self.skip(len)?;
                            }
                        }
                        return Ok(if keep { Value::Strs(v) } else { Value::Other });
                    }
                    _ => return Err(bad(format!("GGUF: array of unknown type {ety}"))),
                };
                let total = n.checked_mul(size).filter(|&t| t <= self.left).ok_or_else(|| bad("GGUF: the file is cut short"))?;
                if !keep || !matches!(ety, 4 | 5 | 10) {
                    self.skip(total)?;
                    return Ok(Value::Other);
                }
                let mut v = Vec::new();
                for _ in 0..n {
                    v.push(if ety == 10 { self.u64()? } else { self.u32()? as u64 });
                }
                Value::Ints(v)
            }
            _ => return Err(bad(format!("GGUF: value of unknown type {ty}"))),
        })
    }
}

pub(crate) struct Info {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    /// From the start of the data.
    pub offset: u64,
}

/// What a file's header says, before anything is made of it.
pub(crate) struct Raw {
    pub size: u64,
    pub kv: HashMap<String, Value>,
    pub kv_count: u64,
    /// The end of the metadata, which starts at byte 24.
    pub kv_end: u64,
    pub infos: Vec<Info>,
    /// Where the data starts.
    pub data: u64,
}

impl Raw {
    /// `keep` says which arrays are wanted.
    pub fn read(path: &Path, keep: impl Fn(&str) -> bool) -> Result<Raw> {
        let file = File::open(path).map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let size = file.metadata()?.len();
        let mut h = Header { r: BufReader::with_capacity(1 << 20, file), left: size };
        if &h.bytes::<4>()? != b"GGUF" {
            return Err(bad(format!("{}: not a GGUF file", path.display())));
        }
        let version = h.u32()?;
        if version != 3 && version != 2 {
            return Err(Error::Unsupported(format!("GGUF version {version}")));
        }
        let (n_tensors, kv_count) = (h.u64()?, h.u64()?);
        let mut kv = HashMap::new();
        for _ in 0..kv_count {
            let key = h.string()?;
            let ty = h.u32()?;
            let v = h.value(ty, keep(&key))?;
            kv.insert(key, v);
        }
        let kv_end = size - h.left;
        let mut infos = Vec::new();
        for _ in 0..n_tensors {
            let name = h.string()?;
            let nd = h.u32()?;
            if nd > 4 {
                return Err(bad(format!("{name}: {nd} dimensions")));
            }
            let dims = (0..nd).map(|_| h.u64()).collect::<Result<Vec<_>>>()?;
            infos.push(Info { name, dims, ty: h.u32()?, offset: h.u64()? });
        }
        let align = match kv.get("general.alignment") {
            Some(Value::Int(a)) if a.is_power_of_two() && *a <= 1 << 20 => *a,
            None => 32,
            _ => return Err(bad("GGUF: bad general.alignment")),
        };
        let data = (size - h.left).next_multiple_of(align);
        Ok(Raw { size, kv, kv_count, kv_end, infos, data })
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        match self.kv.get(key) {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }
    pub fn int(&self, key: &str) -> Option<u64> {
        match self.kv.get(key) {
            Some(Value::Int(v)) => Some(*v),
            _ => None,
        }
    }
    pub fn float(&self, key: &str) -> Option<f64> {
        match self.kv.get(key) {
            Some(Value::Float(v)) => Some(*v),
            _ => None,
        }
    }
}

impl Gguf {
    /// `dir` holds gguf.json and the model it names.
    pub fn open(dir: &Path) -> Result<Gguf> {
        let manifest = dir.join("gguf.json");
        let text = std::fs::read_to_string(&manifest).map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!("{}: {e}. Import the model with: phoenix import <model.gguf> <directory>", manifest.display()),
            )
        })?;
        let j: serde_json::Value = serde_json::from_str(&text).map_err(|e| bad(format!("{}: {e}", manifest.display())))?;
        if j["mode"] != "copy" {
            return Err(Error::Unsupported(format!(
                "{}: the experts are not packed. Import the model again with: phoenix import",
                dir.display()
            )));
        }
        if j["parts"].as_u64().unwrap_or(1) != 1 {
            return Err(Error::Unsupported("models in several files are not supported".into()));
        }
        let name = j["gguf"].as_str().ok_or_else(|| bad(format!("{}: no \"gguf\"", manifest.display())))?;
        Self::read(dir.join(name))
    }

    fn read(path: PathBuf) -> Result<Gguf> {
        let raw = Raw::read(&path, |key| key.starts_with("colibri."))?;
        let (size, data, kv, infos) = (raw.size, raw.data, raw.kv, raw.infos);
        Self::index(path, size, data, &kv, infos)
    }

    fn index(path: PathBuf, size: u64, data: u64, kv: &HashMap<String, Value>, infos: Vec<Info>) -> Result<Gguf> {
        match kv.get("general.architecture") {
            Some(Value::Str(a)) if a == "qwen3moe" => {}
            Some(Value::Str(a)) => return Err(Error::Unsupported(format!("architecture {a}: this engine runs qwen3moe"))),
            _ => return Err(bad("GGUF: no general.architecture")),
        }
        match kv.get("colibri.layout") {
            Some(Value::Str(l)) if l == "expert-packed-v1" => {}
            _ => return Err(Error::Unsupported("the experts are not packed. Import the model again with: phoenix import".into())),
        }
        let int = |k: &str, max: u64| match kv.get(&format!("qwen3moe.{k}")) {
            Some(Value::Int(v)) if (1..=max).contains(v) => Ok(*v as usize),
            Some(Value::Int(v)) => Err(bad(format!("GGUF: {k} = {v} is out of range"))),
            _ => Err(bad(format!("GGUF: no {k}"))),
        };
        let float = |k: &str| match kv.get(&format!("qwen3moe.{k}")) {
            Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => Ok(*v as f32),
            _ => Err(bad(format!("GGUF: no valid {k}"))),
        };
        let mut config = Config {
            layers: int("block_count", 1024)?,
            hidden: int("embedding_length", 1 << 16)?,
            heads: int("attention.head_count", 1024)?,
            kv_heads: int("attention.head_count_kv", 1024)?,
            head_dim: int("attention.key_length", 4096)?,
            experts: int("expert_count", 4096)?,
            top_k: int("expert_used_count", 64)?,
            inter: int("expert_feed_forward_length", 1 << 18)?,
            vocab: 0,
            context: int("context_length", 1 << 24)?,
            theta: float("rope.freq_base")?,
            eps: float("attention.layer_norm_rms_epsilon")?,
        };
        if !config.heads.is_multiple_of(config.kv_heads) || !config.head_dim.is_multiple_of(4) || config.top_k > config.experts {
            return Err(bad("GGUF: the attention or expert counts disagree"));
        }

        let ints = |k: &str, n: usize| match kv.get(k) {
            Some(Value::Ints(v)) if v.len() == n => Ok(v),
            _ => Err(bad(format!("GGUF: {k} disagrees with the layer count"))),
        };
        let (n, shape) = (config.layers, [(config.hidden, config.inter), (config.hidden, config.inter), (config.inter, config.hidden)]);
        let types = ints("colibri.expert_types", 3 * n)?;
        let bytes = ints("colibri.expert_bytes", 3 * n)?;
        let strides = ints("colibri.expert_stride", n)?;
        let dims = ints("colibri.expert_dims", 6 * n)?;

        let mut tensors = HashMap::new();
        let mut packed: Vec<Option<PackedLayer>> = (0..n).map(|_| None).collect();
        for t in infos {
            let over = || bad(format!("{}: its data is outside the file", t.name));
            let offset = data.checked_add(t.offset).ok_or_else(over)?;
            let inside = |bytes: u64| offset.checked_add(bytes).filter(|&e| e <= size).map(|_| ()).ok_or_else(over);
            let layer = t.name.strip_prefix("blk.").and_then(|s| s.strip_suffix(".ffn_exps_colibri")).and_then(|s| s.parse::<usize>().ok());
            if let Some(l) = layer {
                let stride = *strides.get(l).ok_or_else(|| bad(format!("{}: no such layer", t.name)))?;
                if t.dims != [stride, config.experts as u64] || stride % ALIGN != 0 || offset % ALIGN != 0 {
                    return Err(bad(format!("{}: disagrees with the container's layout", t.name)));
                }
                inside(stride.checked_mul(config.experts as u64).ok_or_else(over)?)?;
                let mut kinds = [Kind::F32; 3];
                let mut parts = [0; 3];
                for k in 0..3 {
                    let (cols, rows) = shape[k];
                    kinds[k] = kind(&t.name, types[3 * l + k])?;
                    parts[k] = kinds[k].row_bytes(cols).and_then(|b| b.checked_mul(rows)).unwrap_or(0);
                    if parts[k] == 0
                        || kinds[k] == Kind::F32
                        || parts[k] as u64 != bytes[3 * l + k]
                        || dims[6 * l + 2 * k..][..2] != [cols as u64, rows as u64]
                    {
                        return Err(bad(format!("{}: matrix {k} disagrees with the container's layout", t.name)));
                    }
                }
                if parts.iter().sum::<usize>() as u64 > stride {
                    return Err(bad(format!("{}: the matrices do not fit their slot", t.name)));
                }
                packed[l] = Some(PackedLayer { offset, stride, kinds, parts });
                continue;
            }
            let (cols, rows) = match t.dims[..] {
                [c] => (c, 1),
                [c, r] => (c, r),
                _ => return Err(Error::Unsupported(format!("{}: {} dimensions", t.name, t.dims.len()))),
            };
            let kind = kind(&t.name, t.ty as u64)?;
            let bytes = usize::try_from(cols)
                .ok()
                .and_then(|c| kind.row_bytes(c))
                .and_then(|b| b.checked_mul(usize::try_from(rows).ok()?))
                .ok_or_else(over)?;
            inside(bytes as u64)?;
            tensors.insert(t.name, Tensor { kind, rows: rows as usize, cols: cols as usize, offset, bytes });
        }
        let packed = packed
            .into_iter()
            .enumerate()
            .map(|(l, p)| p.ok_or_else(|| bad(format!("layer {l} has no packed experts"))))
            .collect::<Result<Vec<_>>>()?;
        config.vocab = tensors.get("token_embd.weight").ok_or_else(|| bad("GGUF: no token_embd.weight"))?.rows;
        Ok(Gguf { path, size, config, tensors, packed })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }
    /// The file's bytes.
    pub fn size(&self) -> u64 {
        self.size
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| bad(format!("GGUF: no {name}")))
    }
    /// The dense tensors.
    pub fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.tensors.values()
    }
    pub fn expert(&self, layer: usize, id: usize) -> ExpertSlot {
        let p = &self.packed[layer];
        assert!(id < self.config.experts);
        ExpertSlot { offset: p.offset + p.stride * id as u64, bytes: p.parts.iter().sum(), kinds: p.kinds, parts: p.parts }
    }
    /// The bytes a buffer needs for any expert of any layer.
    pub fn slot_bytes(&self) -> usize {
        self.packed.iter().map(|p| p.stride as usize).max().unwrap_or(0)
    }
}

pub(crate) fn kind(name: &str, id: u64) -> Result<Kind> {
    u32::try_from(id)
        .ok()
        .and_then(Kind::from_ggml)
        .ok_or_else(|| Error::Unsupported(format!("{name}: ggml type {id} is not supported (F32 and Q2_K to Q6_K are)")))
}
