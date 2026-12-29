//! The formats that GGUFs hold weights in, and all of them as one: 256 values in 16 groups, each
//! value a small integer times its group's scale, less its group's min.

/// ggml's names, and three of phoenix's own at the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
    Nvfp4,
    Q1_0,
    Q2_0,
    /// 256 values of 2 bits, from -2 to 1, and a scale in f32: `two_bits`.
    Q2F,
    /// Whole numbers of 4 bits, for activations of 8 bits rounded with one scale for all, and outputs too:
    /// every product is a whole number times its row's scale. Eight rows go together, as
    /// `kernels::eight_whole` has them.
    W4a8,
    /// The same with 8 bits.
    W8a8,
}

impl Kind {
    /// With their numbers in the files; phoenix's own from 1000 on.
    pub const ALL: [(u32, Kind); 31] = [
        (0, Kind::F32),
        (1, Kind::F16),
        (2, Kind::Q4_0),
        (3, Kind::Q4_1),
        (6, Kind::Q5_0),
        (7, Kind::Q5_1),
        (8, Kind::Q8_0),
        (10, Kind::Q2K),
        (11, Kind::Q3K),
        (12, Kind::Q4K),
        (13, Kind::Q5K),
        (14, Kind::Q6K),
        (16, Kind::Iq2Xxs),
        (17, Kind::Iq2Xs),
        (18, Kind::Iq3Xxs),
        (19, Kind::Iq1S),
        (20, Kind::Iq4Nl),
        (21, Kind::Iq3S),
        (22, Kind::Iq2S),
        (23, Kind::Iq4Xs),
        (29, Kind::Iq1M),
        (30, Kind::Bf16),
        (34, Kind::Tq1_0),
        (35, Kind::Tq2_0),
        (39, Kind::Mxfp4),
        (40, Kind::Nvfp4),
        (41, Kind::Q1_0),
        (42, Kind::Q2_0),
        (1002, Kind::Q2F),
        (1004, Kind::W4a8),
        (1008, Kind::W8a8),
    ];

    pub fn from_ggml(id: u32) -> Option<Kind> {
        Kind::ALL.iter().find(|k| k.0 == id).map(|k| k.1)
    }

    /// Its number in the files.
    pub(crate) fn id(self) -> u32 {
        Kind::ALL.iter().find(|k| k.1 == self).expect("they are all there").0
    }

    /// Values in a block, and the block's bytes. Rows of whole numbers have 8 more each.
    pub const fn block(self) -> (usize, usize) {
        match self {
            Kind::F32 => (1, 4),
            Kind::F16 | Kind::Bf16 => (1, 2),
            Kind::Q4_0 | Kind::Iq4Nl => (32, 18),
            Kind::Q4_1 => (32, 20),
            Kind::Q5_0 => (32, 22),
            Kind::Q5_1 => (32, 24),
            Kind::Q8_0 => (32, 34),
            Kind::Mxfp4 => (32, 17),
            Kind::Nvfp4 => (64, 36),
            Kind::Q2_0 => (64, 18),
            Kind::Q1_0 => (128, 18),
            Kind::Q2K => (256, 84),
            Kind::Q3K | Kind::Iq3S => (256, 110),
            Kind::Q4K => (256, 144),
            Kind::Q5K => (256, 176),
            Kind::Q6K => (256, 210),
            Kind::Iq2Xxs | Kind::Tq2_0 => (256, 66),
            Kind::Iq2Xs => (256, 74),
            Kind::Iq3Xxs => (256, 98),
            Kind::Iq1S => (256, 50),
            Kind::Iq2S => (256, 82),
            Kind::Iq4Xs => (256, 136),
            Kind::Iq1M => (256, 56),
            Kind::Tq1_0 => (256, 54),
            Kind::Q2F => (256, 68),
            Kind::W4a8 => (32, 16),
            Kind::W8a8 => (32, 32),
        }
    }

    /// Bytes of a row, or None if the row is not whole blocks.
    pub fn row_bytes(self, cols: usize) -> Option<usize> {
        let (n, b) = self.block();
        let bytes = if cols.is_multiple_of(n) { (cols / n).checked_mul(b) } else { None };
        bytes?.checked_add(if self.is_whole() { 8 } else { 0 })
    }

    /// Weights and activations are whole numbers, with a scale for a row and one for all.
    pub const fn is_whole(self) -> bool {
        matches!(self, Kind::W4a8 | Kind::W8a8)
    }

    /// Kept as floats, not in blocks.
    pub const fn is_float(self) -> bool {
        matches!(self, Kind::F32 | Kind::F16 | Kind::Bf16)
    }

    pub(crate) const fn has_min(self) -> bool {
        matches!(self, Kind::Q4_1 | Kind::Q5_1 | Kind::Q2K | Kind::Q4K | Kind::Q5K)
    }

    /// The bytes of 256 values.
    pub(crate) const fn span(self) -> usize {
        let (n, b) = self.block();
        256 / n * b
    }
}

/// Calls `$f::<N>($args)`, N being `$kind`'s place in `Kind::ALL`: the compiler then writes the loops
/// of each format apart, several times faster than ones that ask which it is.
macro_rules! for_kind {
    ($kind:expr, $f:ident($($arg:expr),*)) => {
        crate::formats::for_kind!(@ $kind, $f($($arg),*), 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 22 23 24 25 26 27 28)
    };
    (@ $kind:expr, $f:ident $args:tt, $($n:literal)*) => {
        match $kind {
            $(k if k == Kind::ALL[$n].1 => crate::formats::for_kind!(! $f, $n, $args),)*
            k => unreachable!("{k:?} is not in blocks"),
        }
    };
    (! $f:ident, $n:literal, ($($arg:expr),*)) => { $f::<$n>($($arg),*) };
}
pub(crate) use for_kind;

/// value = scale * code - min, a scale and a min per 16.
#[derive(Clone)]
pub(crate) struct Block {
    /// Of an i8 each.
    pub codes: [u8; 256],
    pub scales: [f32; 16],
    pub mins: [f32; 16],
}

impl Block {
    pub const ZERO: Block = Block { codes: [0; 256], scales: [0.0; 16], mins: [0.0; 16] };
}

const GRIDS: &[u8; 33920] = include_bytes!("grids.bin");

/// Codebooks of 8 values an entry, as numbers whose first byte is the first value.
const fn eights<const N: usize>(at: usize) -> [u64; N] {
    let mut t = [0; N];
    let mut i = 0;
    while i < 8 * N {
        t[i / 8] |= (GRIDS[at + i] as u64) << (8 * (i % 8));
        i += 1;
    }
    t
}

const fn fours<const N: usize>(at: usize) -> [u32; N] {
    let mut t = [0; N];
    let mut i = 0;
    while i < 4 * N {
        t[i / 4] |= (GRIDS[at + i] as u32) << (8 * (i % 4));
        i += 1;
    }
    t
}

static IQ2XXS: [u64; 256] = eights(0);
static IQ2XS: [u64; 512] = eights(2048);
static IQ2S: [u64; 1024] = eights(6144);
pub(crate) static IQ3XXS: [u32; 256] = fours(14336);
static IQ3S: [u32; 512] = fours(15360);
static IQ1S: [u64; 2048] = eights(17408);
/// Seven signs, and the eighth that makes them even.
const SIGNS: usize = 33792;
pub(crate) const IQ4: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
const FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// A byte of ones for every bit.
static MASKS: [u64; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 2048 {
        if (i / 8) >> (i % 8) & 1 == 1 {
            t[i / 8] |= 0xFF << (8 * (i % 8));
        }
        i += 1;
    }
    t
};

/// Eight signs as bytes of 1 and -1: the seven that are the index, and the eighth that makes them even.
#[cfg(target_arch = "aarch64")]
pub(crate) static EVEN: [u64; 128] = {
    let mut t = [0; 128];
    let mut i = 0;
    while i < 128 {
        t[i] = MASKS[GRIDS[SIGNS + i] as usize] | 0x0101_0101_0101_0101;
        i += 1;
    }
    t
};

/// Four values of 2 bits, less 1.
static QUARTERS: [u32; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 1024 {
        t[i / 4] |= (((i / 4) as u32 >> (2 * (i % 4)) & 3).wrapping_sub(1) & 255) << (8 * (i % 4));
        i += 1;
    }
    t
};

/// Eight positive values, negated where `signs` has a bit.
#[inline(always)]
fn signed(values: u64, signs: u8) -> [u8; 8] {
    let m = MASKS[signs as usize];
    // -v = !v + 1, and as no v is 0 no byte carries into the next
    ((values ^ m) + (m & 0x0101_0101_0101_0101)).to_le_bytes()
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
fn f16_at(b: &[u8], at: usize) -> f32 {
    // not `to_f32`, which asks every time what the processor has
    half::f16::from_bits(u16_at(b, at)).to_f32_const()
}

/// The eight scales and the eight mins, of 6 bits each, of Q4_K and Q5_K.
#[inline(always)]
pub(crate) fn six_bits(b: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (x, y, high) = (u32_at(b, 4), u32_at(b, 8), u32_at(b, 12));
    // the last four of each keep two bits over the first four, and four in `high`
    let join = |first: u32, last: u32| (first & 0x3F3F_3F3F) as u64 | ((last & 0x0F0F_0F0F | first >> 2 & 0x3030_3030) as u64) << 32;
    (join(x, high).to_le_bytes(), join(y, high >> 4).to_le_bytes())
}

/// d, dmin, and the 16 groups' scales and mins as the integers they are, of a block of a K kind
/// (Q3_K's and Q6_K's mins and dmin are zeros; Q4_K's and Q5_K's groups go two to a scale), or of Q2F,
/// which has d alone.
#[inline(always)]
pub(crate) fn small_k(kind: Kind, b: &[u8]) -> (f32, f32, [i32; 16], [i32; 16]) {
    let (mut s, mut m) = ([0; 16], [0; 16]);
    match kind {
        Kind::Q2K => {
            for g in 0..16 {
                (s[g], m[g]) = ((b[g] & 15) as i32, (b[g] >> 4) as i32);
            }
            return (f16_at(b, 80), f16_at(b, 82), s, m);
        }
        Kind::Q4K | Kind::Q5K => {
            let (x, y) = six_bits(b);
            for g in 0..16 {
                (s[g], m[g]) = (x[g / 2] as i32, y[g / 2] as i32);
            }
            return (f16_at(b, 0), f16_at(b, 2), s, m);
        }
        Kind::Q6K => {
            for g in 0..16 {
                s[g] = b[192 + g] as i8 as i32;
            }
            return (f16_at(b, 208), 0.0, s, m);
        }
        Kind::Q2F => return (f32::from_bits(u32_at(b, 0)), 0.0, [1; 16], m),
        _ => debug_assert_eq!(kind, Kind::Q3K),
    }
    let sc = &b[96..108];
    for g in 0..16 {
        let lo = if g < 8 { sc[g] & 15 } else { sc[g - 8] >> 4 };
        let hi = (sc[8 + g % 4] >> (2 * (g / 4))) & 3;
        s[g] = (lo | hi << 4) as i32 - 32;
    }
    (f16_at(b, 108), 0.0, s, m)
}

/// The scales and mins of a block of the K kinds.
#[inline(always)]
fn k_scales(kind: Kind, b: &[u8]) -> ([f32; 16], [f32; 16]) {
    let (mut s, mut m) = ([0.0; 16], [0.0; 16]);
    match kind {
        Kind::Q2K | Kind::Q3K => {
            let (d, dmin, si, mi) = small_k(kind, b);
            for g in 0..16 {
                (s[g], m[g]) = (d * si[g] as f32, dmin * mi[g] as f32);
            }
        }
        Kind::Q4K | Kind::Q5K => {
            let (d, dmin) = (f16_at(b, 0), f16_at(b, 2));
            let (x, y) = six_bits(b);
            for g in 0..16 {
                s[g] = d * x[g / 2] as f32;
                m[g] = dmin * y[g / 2] as f32;
            }
        }
        _ => {
            let d = f16_at(b, 208);
            for g in 0..16 {
                s[g] = d * (b[192 + g] as i8) as f32;
            }
        }
    }
    (s, m)
}

/// Sixteen bytes as the 32 values their low halves and then their high ones stand for.
#[inline(always)]
fn halves(out: &mut [u8], b: &[u8], f: impl Fn(usize, u8) -> u8) {
    for (j, (out, b)) in out[..16].iter_mut().zip(&b[..16]).enumerate() {
        *out = f(j, b & 15);
    }
    for (j, (out, b)) in out[16..32].iter_mut().zip(&b[..16]).enumerate() {
        *out = f(16 + j, b >> 4);
    }
}

/// The scale of eight levels that are halves apart.
fn half_step(d: f32, level: u32, unit: f32) -> f32 {
    d * (0.5 + level as f32) * unit
}

/// 256 values from -2 to 1 and their scale, as Q2F: the scale, and 16 bytes for each 64 values, whose
/// lowest two bits are the first 16, and so on.
pub fn two_bits(codes: &[i8], scale: f32, out: &mut [u8]) {
    out[..4].copy_from_slice(&scale.to_le_bytes());
    for (codes, out) in codes.chunks_exact(64).zip(out[4..68].chunks_exact_mut(16)) {
        for (i, out) in out.iter_mut().enumerate() {
            *out = (0..4).fold(0, |b, k| b | (codes[16 * k + i] as u8 & 3) << (2 * k));
        }
    }
}

/// Unpacks 256 values into `u`, which was `Block::ZERO` or the same kind's. At the end of a row
/// there may be fewer: the rest are zeros.
#[inline(always)]
pub(crate) fn unpack(kind: Kind, b: &[u8], u: &mut Block) {
    let (values, bytes) = kind.block();
    if b.len() < kind.span() {
        *u = Block::ZERO;
    }
    if values < 256 {
        for (i, b) in b.chunks_exact(bytes).enumerate() {
            let (g, n) = (i * values / 16, values / 16);
            small(kind, b, &mut u.codes[i * values..][..values], &mut u.scales[g..][..n], &mut u.mins[g..][..n]);
        }
        return;
    }
    if matches!(kind, Kind::Q2K | Kind::Q3K | Kind::Q4K | Kind::Q5K | Kind::Q6K) {
        (u.scales, u.mins) = k_scales(kind, b);
    }
    // said once, so that it is not asked again at every value
    let b = &b[..bytes];
    let c = &mut u.codes;
    match kind {
        Kind::Q2K | Kind::Q3K | Kind::Tq2_0 => {
            let (at, less) = match kind {
                Kind::Q2K => (16, 0),
                Kind::Q3K => (32, 4),
                _ => (0, 1),
            };
            for r in 0..8 {
                let (q, shift) = (&b[at + 32 * (r / 4)..][..32], 2 * (r % 4));
                for (c, q) in c[32 * r..][..32].iter_mut().zip(q) {
                    *c = ((q >> shift) & 3).wrapping_sub(less);
                }
                if kind == Kind::Q3K {
                    for (c, h) in c[32 * r..][..32].iter_mut().zip(&b[..32]) {
                        *c = c.wrapping_add(((h >> r) & 1) << 2);
                    }
                }
            }
            if kind == Kind::Tq2_0 {
                u.scales = [f16_at(b, 64); 16];
            }
        }
        Kind::Q2F => {
            for (c, q) in c.chunks_exact_mut(64).zip(b[4..].chunks_exact(16)) {
                for (k, c) in c.chunks_exact_mut(16).enumerate() {
                    // the two bits at the top, and then down with their sign
                    c.iter_mut().zip(q).for_each(|(c, q)| *c = ((q << (6 - 2 * k)) as i8 >> 6) as u8);
                }
            }
            u.scales = [f32::from_bits(u32_at(b, 0)); 16];
        }
        Kind::Q4K | Kind::Q5K => {
            let at = if kind == Kind::Q4K { 16 } else { 48 };
            for r in 0..8 {
                let (q, shift) = (&b[at + 32 * (r / 2)..][..32], 4 * (r % 2));
                for (c, q) in c[32 * r..][..32].iter_mut().zip(q) {
                    *c = (q >> shift) & 15;
                }
                if kind == Kind::Q5K {
                    for (c, h) in c[32 * r..][..32].iter_mut().zip(&b[16..48]) {
                        *c |= ((h >> r) & 1) << 4;
                    }
                }
            }
        }
        Kind::Q6K => {
            for r in 0..8 {
                let (half, row) = (r / 4, r % 4);
                let low = &b[64 * half + 32 * (row % 2)..][..32];
                let high = &b[128 + 32 * half..][..32];
                let (a, z) = (4 * (row / 2), 2 * row);
                for ((c, l), h) in c[32 * r..][..32].iter_mut().zip(low).zip(high) {
                    *c = (((l >> a) & 15) | ((h >> z) & 3) << 4).wrapping_sub(32);
                }
            }
        }
        Kind::Iq2Xxs => {
            let d = f16_at(b, 0);
            for i in 0..8 {
                let (index, rest) = (u32_at(b, 2 + 8 * i), u32_at(b, 6 + 8 * i));
                u.scales[2 * i..][..2].fill(half_step(d, rest >> 28, 0.25));
                for l in 0..4 {
                    let signs = GRIDS[SIGNS + (rest >> (7 * l) & 127) as usize];
                    c[32 * i + 8 * l..][..8].copy_from_slice(&signed(IQ2XXS[(index >> (8 * l) & 255) as usize], signs));
                }
            }
        }
        Kind::Iq2Xs => {
            let d = f16_at(b, 0);
            for k in 0..32 {
                let q = u16_at(b, 2 + 2 * k) as usize;
                c[8 * k..][..8].copy_from_slice(&signed(IQ2XS[q & 511], GRIDS[SIGNS + (q >> 9)]));
            }
            for g in 0..16 {
                u.scales[g] = half_step(d, (b[66 + g / 2] >> (4 * (g % 2)) & 15) as u32, 0.25);
            }
        }
        Kind::Iq2S => {
            let d = f16_at(b, 0);
            for k in 0..32 {
                let index = b[2 + k] as usize | (b[66 + k / 4] as usize >> (2 * (k % 4)) & 3) << 8;
                c[8 * k..][..8].copy_from_slice(&signed(IQ2S[index], b[34 + k]));
            }
            for g in 0..16 {
                u.scales[g] = half_step(d, (b[74 + g / 2] >> (4 * (g % 2)) & 15) as u32, 0.25);
            }
        }
        Kind::Iq3Xxs => {
            let d = f16_at(b, 0);
            for i in 0..8 {
                u.scales[2 * i..][..2].fill(half_step(d, u32_at(b, 66 + 4 * i) >> 28, 0.5));
            }
            iq3xxs_codes(c, b);
        }
        Kind::Iq3S => {
            let d = f16_at(b, 0);
            let grid = |k: usize| IQ3S[b[2 + k] as usize | (b[66 + k / 8] as usize >> (k % 8) & 1) << 8] as u64;
            for k in 0..32 {
                c[8 * k..][..8].copy_from_slice(&signed(grid(2 * k) | grid(2 * k + 1) << 32, b[74 + k]));
            }
            for g in 0..16 {
                let level = b[106 + g / 4] >> (4 * (g / 2 % 2)) & 15;
                u.scales[g] = d * (1 + 2 * level) as f32;
            }
        }
        Kind::Iq1S => {
            let d = f16_at(b, 0);
            for i in 0..8 {
                let h = u16_at(b, 34 + 2 * i) as usize;
                u.scales[2 * i..][..2].fill(d * (2 * (h >> 12 & 7) + 1) as f32 * 0.125);
                for l in 0..4 {
                    let index = b[2 + 4 * i + l] as usize | (h >> (3 * l) & 7) << 8;
                    ternary(&mut c[32 * i + 8 * l..][..8], index, h >> 15 == 1);
                }
            }
        }
        Kind::Iq1M => {
            let s: [u16; 4] = std::array::from_fn(|i| u16_at(b, 48 + 2 * i));
            // the scale's own bits are the high halves of the others'
            let d = half::f16::from_bits(s[0] >> 12 | s[1] >> 8 & 0xF0 | s[2] >> 4 & 0xF00 | s[3] & 0xF000).to_f32();
            for k in 0..32 {
                let h = b[32 + k / 2] >> (4 * (k % 2)) & 15;
                ternary(&mut c[8 * k..][..8], b[k] as usize | (h as usize & 7) << 8, h & 8 != 0);
            }
            for g in 0..16 {
                u.scales[g] = d * (2 * (s[g / 4] >> (3 * (g % 4)) & 7) + 1) as f32 * 0.125;
            }
        }
        Kind::Iq4Xs => {
            let (d, high) = (f16_at(b, 0), u16_at(b, 2));
            for i in 0..8 {
                let level = b[4 + i / 2] >> (4 * (i % 2)) & 15 | ((high >> (2 * i) & 3) as u8) << 4;
                u.scales[2 * i..][..2].fill(d * (level as i32 - 32) as f32);
                looked_up(&mut c[32 * i..][..32], &b[8 + 16 * i..][..16], &IQ4);
            }
        }
        Kind::Tq1_0 => {
            // five values a byte, as the digits of a number in base 3
            let mut at = 0;
            for (from, n, digits) in [(0, 32, 5), (32, 16, 5), (48, 4, 4)] {
                let mut power = 1u8;
                for _ in 0..digits {
                    for (c, q) in c[at..][..n].iter_mut().zip(&b[from..][..n]) {
                        *c = (((q.wrapping_mul(power) as u16 * 3) >> 8) as u8).wrapping_sub(1);
                    }
                    at += n;
                    power = power.wrapping_mul(3);
                }
            }
            u.scales = [f16_at(b, 52); 16];
        }
        _ => unreachable!("{kind:?} has other blocks"),
    }
}

/// The codes of an IQ3_XXS block: for each byte of indexes, four values of the grid, negated
/// where their signs have a bit. 32 values a time, with the four sign bytes of each 32 made from
/// their seven bits in vectors.
#[inline(always)]
fn iq3xxs_codes(c: &mut [u8; 256], b: &[u8]) {
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    {
        use std::arch::aarch64::*;
        let b = &b[..98];
        // the sign byte of each eight values, in the lowest byte of each lane, eight times over
        const SPREAD: [u8; 32] = [0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12];
        const BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        const SHIFT: [i32; 4] = [0, -7, -14, -21];
        // SAFETY: NEON is part of aarch64; the block holds the 98 bytes read, and `c` the 256 written.
        unsafe {
            let (spread, bit, shift) =
                ([vld1q_u8(SPREAD.as_ptr()), vld1q_u8(SPREAD.as_ptr().add(16))], vld1q_u8(BIT.as_ptr()), vld1q_s32(SHIFT.as_ptr()));
            for i in 0..8 {
                let q = &b[2 + 8 * i..][..8];
                let two = |k: usize| vcreate_u32(IQ3XXS[q[k] as usize] as u64 | (IQ3XXS[q[k + 1] as usize] as u64) << 32);
                let values = [vcombine_u32(two(0), two(2)), vcombine_u32(two(4), two(6))].map(|v| vreinterpretq_u8_u32(v));
                // the four indexes of seven signs, and the eighth that makes each even
                let seven = vreinterpretq_u8_u32(vandq_u32(vshlq_u32(vdupq_n_u32(u32_at(b, 66 + 4 * i)), shift), vdupq_n_u32(127)));
                let signs = vorrq_u8(seven, vshlq_n_u8::<7>(vcntq_u8(seven)));
                for h in 0..2 {
                    let m = vtstq_u8(vqtbl1q_u8(signs, spread[h]), bit);
                    // -v = (v ^ -1) - -1
                    vst1q_u8(c.as_mut_ptr().add(32 * i + 16 * h), vsubq_u8(veorq_u8(values[h], m), m));
                }
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let grid = |k: usize| IQ3XXS[b[2 + k] as usize] as u64;
        for i in 0..8 {
            let rest = u32_at(b, 66 + 4 * i);
            for l in 0..4 {
                let k = 8 * i + 2 * l;
                let signs = GRIDS[SIGNS + (rest >> (7 * l) & 127) as usize];
                c[4 * k..][..8].copy_from_slice(&signed(grid(k) | grid(k + 1) << 32, signs));
            }
        }
    }
}

/// Eight values of -1, 0 or 1 as eighths, moved one up or down.
#[inline(always)]
fn ternary(out: &mut [u8], index: usize, down: bool) {
    const LOW: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    let eighths = IQ1S[index & 2047] << 3 & 0xF8F8_F8F8_F8F8_F8F8;
    let shift = if down { u64::MAX } else { 0x0101_0101_0101_0101 };
    // each byte by itself: the top bits are added apart, so that none carries
    out.copy_from_slice(&(((eighths & LOW) + (shift & LOW)) ^ ((eighths ^ shift) & !LOW)).to_le_bytes());
}

/// The blocks of fewer than 256 values.
#[inline(always)]
fn small(kind: Kind, b: &[u8], c: &mut [u8], scales: &mut [f32], mins: &mut [f32]) {
    match kind {
        Kind::Q4_0 => halves(c, &b[2..], |_, q| q.wrapping_sub(8)),
        Kind::Q4_1 => halves(c, &b[4..], |_, q| q),
        Kind::Q5_0 | Kind::Q5_1 => {
            let (at, less) = if kind == Kind::Q5_0 { (2, 16) } else { (4, 0) };
            five_bits(c, &b[at..], less);
        }
        Kind::Q8_0 => c[..32].copy_from_slice(&b[2..34]),
        Kind::Iq4Nl => looked_up(c, &b[2..], &IQ4),
        Kind::Mxfp4 => looked_up(c, &b[1..], &FP4),
        Kind::Nvfp4 => {
            for g in 0..4 {
                let q = &b[4 + 8 * g..][..8];
                for j in 0..8 {
                    c[16 * g + j] = FP4[(q[j] & 15) as usize] as u8;
                    c[16 * g + 8 + j] = FP4[(q[j] >> 4) as usize] as u8;
                }
                let (e, m) = (b[g] >> 3 & 15, b[g] & 7);
                scales[g] = match b[g] {
                    0 | 0x7F => 0.0,
                    _ if e == 0 => m as f32 / 1024.0,
                    _ => (8 + m) as f32 * f32::from_bits((e as u32 + 127 - 11) << 23),
                };
            }
            return;
        }
        Kind::Q1_0 => {
            for (c, b) in c.chunks_exact_mut(8).zip(&b[2..]) {
                // 1 where there is a bit, and -1 where not
                c.copy_from_slice(&(!MASKS[*b as usize] | 0x0101_0101_0101_0101).to_le_bytes());
            }
        }
        _ => c.chunks_exact_mut(4).zip(&b[2..]).for_each(|(c, b)| c.copy_from_slice(&QUARTERS[*b as usize].to_le_bytes())),
    }
    scales.fill(if kind == Kind::Mxfp4 {
        // half of 2^(e - 127), as the table's values are doubled
        f32::from_bits(if b[0] < 2 { 0x0020_0000 << b[0] } else { (b[0] as u32 - 1) << 23 })
    } else {
        f16_at(b, 0)
    });
    if kind.has_min() {
        mins.fill(-f16_at(b, 2));
    }
}

/// `halves` of five bits, less `less`: the fifth bits are the four bytes before the sixteen.
#[inline(always)]
fn five_bits(out: &mut [u8], b: &[u8], less: u8) {
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    {
        use std::arch::aarch64::*;
        // each byte of the fifths eight times over, and the bit of each value in its byte
        const SPREAD: [u8; 32] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
        const BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let (b, out) = (&b[..20], &mut out[..32]);
        // SAFETY: NEON is part of aarch64, and the slices above hold what is read and written.
        unsafe {
            let (q, high) = (vld1q_u8(b.as_ptr().add(4)), vreinterpretq_u8_u32(vdupq_n_u32(u32_at(b, 0))));
            let fifth = |h: usize| {
                let spread = vqtbl1q_u8(high, vld1q_u8(SPREAD.as_ptr().add(16 * h)));
                vandq_u8(vtstq_u8(spread, vld1q_u8(BIT.as_ptr())), vdupq_n_u8(16))
            };
            let less = vdupq_n_u8(less);
            vst1q_u8(out.as_mut_ptr(), vsubq_u8(vorrq_u8(vandq_u8(q, vdupq_n_u8(15)), fifth(0)), less));
            vst1q_u8(out.as_mut_ptr().add(16), vsubq_u8(vorrq_u8(vshrq_n_u8::<4>(q), fifth(1)), less));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let high = u32_at(b, 0);
        halves(out, &b[4..], |j, q| (q | ((high >> j & 1) as u8) << 4).wrapping_sub(less));
    }
}

/// `halves`, through a table.
#[inline(always)]
fn looked_up(out: &mut [u8], b: &[u8], table: &[i8; 16]) {
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    {
        use std::arch::aarch64::*;
        let (b, out) = (&b[..16], &mut out[..32]);
        // SAFETY: NEON is part of aarch64, and the slices above hold what is read and written.
        unsafe {
            let (q, t) = (vld1q_u8(b.as_ptr()), vld1q_s8(table.as_ptr()));
            vst1q_s8(out.as_mut_ptr().cast(), vqtbl1q_s8(t, vandq_u8(q, vdupq_n_u8(15))));
            vst1q_s8(out.as_mut_ptr().add(16).cast(), vqtbl1q_s8(t, vshrq_n_u8::<4>(q)));
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[allow(unsafe_code)]
    {
        use std::arch::x86_64::*;
        let (b, out) = (&b[..16], &mut out[..32]);
        // SAFETY: built for AVX2, which has SSSE3, and the slices above hold what is read and written.
        unsafe {
            let (q, t, m) = (_mm_loadu_si128(b.as_ptr().cast()), _mm_loadu_si128(table.as_ptr().cast()), _mm_set1_epi8(15));
            _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_shuffle_epi8(t, _mm_and_si128(q, m)));
            _mm_storeu_si128(out.as_mut_ptr().add(16).cast(), _mm_shuffle_epi8(t, _mm_and_si128(_mm_srli_epi16::<4>(q), m)));
        }
    }
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
    halves(out, b, |_, q| table[q as usize] as u8);
}
