//! GGUF files, and the packed one that `phoenix import` writes: dense tensors as they were, and each
//! layer's experts packed in aligned slots (gate, up, down), one read each.

pub use crate::formats::Kind;
use crate::{Error, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

pub const ALIGN: u64 = 4096;

/// The families of models, by the names that GGUFs give them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    /// Qwen3 and Qwen3-Coder with experts: attention everywhere.
    Qwen3Moe,
    /// The same without experts.
    Qwen3,
    /// Qwen3.5 and Qwen3.6 with experts: attention in one layer of four, DeltaNet in the others.
    Qwen35Moe,
    /// The same without experts.
    Qwen35,
    /// Gemma 4: layers that attend to the last positions only, a few that attend to all, an
    /// embedding of each token for every layer, and the last layers using others' keys.
    Gemma4,
}

impl Arch {
    pub const ALL: [Arch; 5] = [Arch::Qwen3Moe, Arch::Qwen3, Arch::Qwen35Moe, Arch::Qwen35, Arch::Gemma4];
    pub fn name(self) -> &'static str {
        match self {
            Arch::Qwen3Moe => "qwen3moe",
            Arch::Qwen3 => "qwen3",
            Arch::Qwen35Moe => "qwen35moe",
            Arch::Qwen35 => "qwen35",
            Arch::Gemma4 => "gemma4",
        }
    }
    pub fn from_name(name: &str) -> Result<Arch> {
        Arch::ALL.into_iter().find(|a| a.name() == name).ok_or_else(|| {
            let all: Vec<&str> = Arch::ALL.iter().map(|a| a.name()).collect();
            Error::Unsupported(format!("architecture {name}: phoenix runs {} so far", all.join(", ")))
        })
    }
    pub fn has_experts(self) -> bool {
        matches!(self, Arch::Qwen3Moe | Arch::Qwen35Moe)
    }
    pub fn has_delta(self) -> bool {
        matches!(self, Arch::Qwen35Moe | Arch::Qwen35)
    }
}

/// The sizes of the DeltaNet layers.
#[derive(Clone, Debug, PartialEq)]
pub struct Delta {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Tokens that the convolution spans.
    pub conv: usize,
    pub eps: f32,
}

impl Delta {
    /// Of a token's queries, keys and values together.
    pub fn channels(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }
}

/// What only Gemma 4 has.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma {
    /// The positions a local layer sees: its own and those before it.
    pub window: usize,
    /// Whether each layer is local.
    pub local: Vec<bool>,
    /// The layers that keep keys and values: the ones after use those of the last of their kind.
    pub own_kv: usize,
    /// The local layers' heads, which turn with the position whole, at `theta_local`.
    pub head_dim_local: usize,
    pub theta_local: f32,
    /// The width of a token's embedding for each layer.
    pub per_layer: usize,
    /// The scores are `softcap · tanh(score / softcap)`; 0 for none.
    pub softcap: f32,
    /// Whether the weights of its attention are of whole numbers, which round to 8 bits what they take
    /// and what they give. See `Config::codes`.
    pub codes: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub arch: Arch,
    pub layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// How much of a head turns with the position.
    pub rotary: usize,
    /// 0 without experts, as `top_k` and `inter`.
    pub experts: usize,
    pub top_k: usize,
    pub inter: usize,
    /// The width of what every token goes through: the whole layer's without experts, or that of
    /// the expert all share; 0 for none.
    pub shared: usize,
    pub vocab: usize,
    pub context: usize,
    pub theta: f32,
    pub eps: f32,
    pub delta: Option<Delta>,
    /// One layer of this many attends, the last of them.
    pub attention_every: usize,
    pub gemma: Option<Gemma>,
}

impl Config {
    pub fn attends(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.attention_every)
    }
    /// How many layers do.
    pub fn attending(&self) -> usize {
        self.layers / self.attention_every
    }
    /// The size of layer `l`'s heads.
    pub fn head_dim_of(&self, l: usize) -> usize {
        self.gemma.as_ref().filter(|g| g.local[l]).map_or(self.head_dim, |g| g.head_dim_local)
    }
    /// Whether a conversation's keys and values are kept in int8, and not in f16: in the models that passed the
    /// exam so (docs/benchmark.md), as it changes the text.
    pub fn codes(&self) -> bool {
        self.arch == Arch::Qwen3Moe || self.gemma.as_ref().is_some_and(|g| g.codes)
    }
    /// The layer whose keys and values layer `l` uses.
    pub fn kv_source(&self, l: usize) -> usize {
        match &self.gemma {
            // the last layer of its kind that keeps them, as llama.cpp's gemma4.cpp
            Some(g) if l >= g.own_kv => g.own_kv - if g.local[l] { 2 } else { 1 },
            _ => l,
        }
    }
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
                if !keep || !matches!(ety, 4 | 5 | 7 | 10) {
                    self.skip(total)?;
                    return Ok(Value::Other);
                }
                let mut v = Vec::new();
                for _ in 0..n {
                    v.push(match ety {
                        10 => self.u64()?,
                        7 => self.bytes::<1>()?[0] as u64,
                        _ => self.u32()? as u64,
                    });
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
        Self::parse(BufReader::with_capacity(1 << 20, file), size, path, keep)
    }

    /// `read` of the `size` bytes that `r` gives, of the file at `path`.
    pub fn parse(r: impl Read, size: u64, path: &Path, keep: impl Fn(&str) -> bool) -> Result<Raw> {
        let mut h = Header { r, left: size };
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
        let raw = Raw::read(&path, |key| key.starts_with("colibri.") || wanted(key))?;
        let (size, data, kv, infos) = (raw.size, raw.data, raw.kv, raw.infos);
        Self::index(path, size, data, &kv, infos)
    }

    fn index(path: PathBuf, size: u64, data: u64, kv: &HashMap<String, Value>, infos: Vec<Info>) -> Result<Gguf> {
        let arch = match kv.get("general.architecture") {
            Some(Value::Str(a)) => Arch::from_name(a)?,
            _ => return Err(bad("GGUF: no general.architecture")),
        };
        match kv.get("colibri.layout") {
            Some(Value::Str(l)) if l == "expert-packed-v1" => {}
            _ => return Err(Error::Unsupported("this GGUF was not prepared. Import the model with: phoenix import".into())),
        }
        let mut config = config(arch, kv)?;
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
                    if parts[k] == 0 || parts[k] as u64 != bytes[3 * l + k] || dims[6 * l + 2 * k..][..2] != [cols as u64, rows as u64] {
                        return Err(bad(format!("{}: matrix {k} disagrees with the container's layout", t.name)));
                    }
                }
                if parts.iter().sum::<usize>() as u64 > stride {
                    return Err(bad(format!("{}: the matrices do not fit their slot", t.name)));
                }
                packed[l] = Some(PackedLayer { offset, stride, kinds, parts });
                continue;
            }
            if !used(&t.name, n) {
                continue;
            }
            let (cols, rows) = t.dims.split_first().ok_or_else(over)?;
            let (cols, rows) = (*cols, rows.iter().try_fold(1u64, |n, d| n.checked_mul(*d)).ok_or_else(over)?);
            let kind = kind(&t.name, t.ty as u64)?;
            let bytes = usize::try_from(cols)
                .ok()
                .and_then(|c| kind.row_bytes(c))
                .and_then(|b| b.checked_mul(usize::try_from(rows).ok()?))
                .ok_or_else(over)?;
            inside(bytes as u64)?;
            tensors.insert(t.name, Tensor { kind, rows: rows as usize, cols: cols as usize, offset, bytes });
        }
        let missing = |(l, p): (usize, Option<PackedLayer>)| p.ok_or_else(|| bad(format!("layer {l} has no packed experts")));
        let packed = match arch.has_experts() {
            true => packed.into_iter().enumerate().map(missing).collect::<Result<Vec<_>>>()?,
            false => Vec::new(),
        };
        config.vocab = tensors.get("token_embd.weight").ok_or_else(|| bad("GGUF: no token_embd.weight"))?.rows;
        if let Some(g) = &mut config.gemma {
            g.codes = tensors.get("blk.0.attn_q.weight").is_some_and(|t| t.kind.is_whole());
        }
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
    /// The bytes a buffer needs for an expert of `layer`: layers of other kinds differ.
    pub fn layer_slot_bytes(&self, layer: usize) -> usize {
        self.packed.get(layer).map_or(0, |p| p.stride as usize)
    }
}

/// The arrays of the model's metadata that are read.
pub(crate) fn wanted(key: &str) -> bool {
    key.ends_with("head_count_kv") || key.ends_with("sliding_window_pattern")
}

/// Whether a tensor belongs to what is run here: some files bring the parts that see pictures or
/// guess tokens too.
fn used(name: &str, layers: usize) -> bool {
    match name.strip_prefix("blk.").and_then(|n| n.split_once('.')) {
        Some((l, _)) => l.parse::<usize>().is_ok_and(|l| l < layers),
        None => matches!(
            name,
            "token_embd.weight"
                | "output.weight"
                | "output_norm.weight"
                | "per_layer_token_embd.weight"
                | "per_layer_model_proj.weight"
                | "per_layer_proj_norm.weight"
                | "rope_freqs.weight"
        ),
    }
}

/// What the metadata says of the model, all but the vocabulary's size.
pub(crate) fn config(arch: Arch, kv: &HashMap<String, Value>) -> Result<Config> {
    let get = |k: &str| kv.get(&format!("{}.{k}", arch.name()));
    let or = |k: &str, max: u64, default: Option<u64>| {
        let v = match get(k) {
            Some(Value::Int(v)) => Some(*v),
            // some converters write one a layer, and 0 where it does not attend
            Some(Value::Ints(v)) => v.iter().max().copied(),
            _ => default,
        };
        match v {
            Some(v) if (1..=max).contains(&v) => Ok(v as usize),
            Some(v) => Err(bad(format!("GGUF: {k} = {v} is out of range"))),
            None => Err(bad(format!("GGUF: no {k}"))),
        }
    };
    let int = |k: &str, max: u64| or(k, max, None);
    let float = |k: &str| match get(k) {
        Some(Value::Float(v)) if v.is_finite() && *v > 0.0 => Ok(*v as f32),
        _ => Err(bad(format!("GGUF: no valid {k}"))),
    };
    let eps = float("attention.layer_norm_rms_epsilon")?;
    let head_dim = int("attention.key_length", 4096)?;
    let delta = match arch.has_delta() {
        false => None,
        true => {
            let (value_heads, inner) = (int("ssm.time_step_rank", 1024)?, int("ssm.inner_size", 1 << 18)?);
            let (key_heads, key_dim, conv) = (int("ssm.group_count", 1024)?, int("ssm.state_size", 4096)?, int("ssm.conv_kernel", 64)?);
            if inner % value_heads != 0 || value_heads % key_heads != 0 || conv < 2 {
                return Err(bad("GGUF: the sizes of the DeltaNet layers disagree"));
            }
            Some(Delta { key_heads, value_heads, key_dim, value_dim: inner / value_heads, conv, eps })
        }
    };
    // the last ones only guess tokens
    let guessing = match get("nextn_predict_layers") {
        Some(Value::Int(n)) => *n as usize,
        _ => 0,
    };
    let experts = arch.has_experts();
    let shared = match arch {
        Arch::Qwen3Moe => 0,
        Arch::Qwen35Moe => or("expert_shared_feed_forward_length", 1 << 18, Some(int("expert_feed_forward_length", 1 << 18)? as u64))?,
        Arch::Qwen3 | Arch::Qwen35 | Arch::Gemma4 => int("feed_forward_length", 1 << 18)?,
    };
    let layers = int("block_count", 1024)?.checked_sub(guessing).filter(|n| *n > 0).ok_or_else(|| bad("GGUF: no layers"))?;
    let gemma = match arch {
        Arch::Gemma4 => {
            let local: Vec<bool> = match get("attention.sliding_window_pattern") {
                Some(Value::Ints(v)) if v.len() == layers => v.iter().map(|&b| b != 0).collect(),
                _ => return Err(bad("GGUF: attention.sliding_window_pattern does not say every layer")),
            };
            let shared = match get("attention.shared_kv_layers") {
                Some(Value::Int(n)) => *n as usize,
                _ => 0,
            };
            let own_kv = layers.checked_sub(shared);
            let head_dim_local = int("attention.key_length_swa", 4096)?;
            let g = Gemma {
                window: int("attention.sliding_window", 1 << 24)?,
                own_kv: own_kv.filter(|&n| n >= 2).ok_or_else(|| bad("GGUF: fewer than 2 layers keep keys"))?,
                head_dim_local,
                theta_local: float("rope.freq_base_swa")?,
                per_layer: int("embedding_length_per_layer_input", 1 << 16)?,
                softcap: float("final_logit_softcapping").unwrap_or(0.0),
                codes: false,
                local,
            };
            // what the computation takes for granted: values as wide as keys, whole heads turning,
            // and layers of both kinds before the shared ones
            let same = |k: &str, v: usize| or(k, 4096, Some(v as u64)).is_ok_and(|x| x == v);
            let shared_from = |local: bool| g.own_kv < layers && g.local[g.own_kv - if local { 2 } else { 1 }] != local;
            if !same("attention.value_length", head_dim) || !same("attention.value_length_swa", head_dim_local) {
                return Err(Error::Unsupported("Gemma 4 with values of another size than keys".into()));
            }
            if !same("rope.dimension_count_swa", head_dim_local) || shared_from(true) || shared_from(false) {
                return Err(Error::Unsupported("this Gemma 4's layers".into()));
            }
            Some(g)
        }
        _ => None,
    };
    let c = Config {
        arch,
        layers,
        hidden: int("embedding_length", 1 << 16)?,
        heads: int("attention.head_count", 1024)?,
        kv_heads: int("attention.head_count_kv", 1024)?,
        head_dim,
        rotary: or("rope.dimension_count", 4096, Some(if delta.is_some() { head_dim / 4 } else { head_dim } as u64))?,
        experts: if experts { int("expert_count", 4096)? } else { 0 },
        top_k: if experts { int("expert_used_count", 64)? } else { 0 },
        inter: if experts { int("expert_feed_forward_length", 1 << 18)? } else { 0 },
        shared,
        vocab: 0,
        context: int("context_length", 1 << 24)?,
        theta: float("rope.freq_base")?,
        eps,
        attention_every: if delta.is_some() { or("full_attention_interval", 1024, Some(4))? } else { 1 },
        delta,
        gemma,
    };
    let whole = [c.hidden, c.heads * c.head_dim, c.inter, c.shared].iter().all(|n| n.is_multiple_of(32));
    if !c.heads.is_multiple_of(c.kv_heads) || !c.head_dim.is_multiple_of(4) || c.top_k > c.experts || !whole {
        return Err(bad("GGUF: the attention or expert counts disagree"));
    }
    if c.rotary > c.head_dim || !c.rotary.is_multiple_of(2) {
        return Err(bad("GGUF: the rotation does not fit its heads"));
    }
    // what the queries that share keys give is rounded by itself, in 32s
    let odd = |hd: usize| !hd.is_multiple_of(4) || !(c.heads / c.kv_heads * hd).is_multiple_of(32);
    if let Some(g) = c.gemma.as_ref().filter(|g| odd(head_dim) || odd(g.head_dim_local)) {
        return Err(Error::Unsupported(format!("Gemma 4 with heads of {head_dim} and {} values", g.head_dim_local)));
    }
    if let Some(d) = c.delta.as_ref().filter(|d| !(d.value_heads * d.value_dim).is_multiple_of(32)) {
        return Err(Error::Unsupported(format!("DeltaNet layers of {} x {}", d.value_heads, d.value_dim)));
    }
    Ok(c)
}

pub(crate) fn kind(name: &str, id: u64) -> Result<Kind> {
    u32::try_from(id)
        .ok()
        .and_then(Kind::from_ggml)
        .ok_or_else(|| Error::Unsupported(format!("{name}: weights of ggml's type {id} are not supported")))
}
