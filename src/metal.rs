//! The GPU of an Apple chip, for the products of a prompt: it makes those of the first weight rows
//! while the CPU makes the rest, in the same memory and to the same bits. Its program is `metal.metal`.
//!
//! It is there for speed alone. Without a GPU, until its program is ready, or if the program does not
//! give what the CPU does, the CPU makes all the products.
// shortcut: Q4_K and Q6_K, those of the usual Q4_K_M files, and W4a8; the other kinds, once a model wants them
#![allow(unsafe_code)]

use crate::formats::Kind;
use crate::kernels::{self as k, Activations};
use crate::model::Weight;
use crate::sys::{AlignedBuf, Room};
use half::f16;
use rayon::prelude::*;
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The GPU takes whole multiples of these weight rows and activation rows.
const ROWS: usize = 24;
const TILE: usize = 48;
/// The seconds that the GPU takes to start, once it is asked.
const START: f32 = 0.4e-3;
const PAGE: usize = 16384;

type Id = *mut c_void;

#[repr(C)]
struct Size(usize, usize, usize);

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> *const c_void;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
}
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

/// `msg!(object, "message:with:", argument: its type, ... => what it returns)`
macro_rules! msg {
    ($to:expr, $name:literal $(, $arg:expr => $ty:ty)* ; $ret:ty) => {{
        // SAFETY: the types are those of the message in Metal's headers, and the object is of a class
        // that takes it, or null, which takes any.
        unsafe {
            let send: unsafe extern "C" fn(Id, *const c_void $(, $ty)*) -> $ret =
                std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            send($to, sel_registerName($name.as_ptr()) $(, $arg)*)
        }
    }};
}

/// An object that is ours until the end.
pub(crate) struct Held(Id);
// SAFETY: Metal lets any thread use the objects held here; a command, one thread at a time, as `Work`
// does.
unsafe impl Send for Held {}
// SAFETY: as above.
unsafe impl Sync for Held {}

impl Held {
    fn new(object: Id) -> Option<Held> {
        (!object.is_null()).then_some(Held(object))
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        msg!(self.0, c"release"; ());
    }
}

/// What `f` gives, without the objects that Metal makes for a moment in it.
fn pooled<T>(f: impl FnOnce() -> T) -> T {
    // SAFETY: the pool is taken away on the same thread, after those made inside.
    let pool = unsafe { objc_autoreleasePoolPush() };
    let t = f();
    // SAFETY: as above.
    unsafe { objc_autoreleasePoolPop(pool) };
    t
}

fn class(name: &CStr) -> Id {
    // SAFETY: the name is a C string.
    unsafe { objc_getClass(name.as_ptr()) }
}

struct Gpu {
    device: Held,
    queue: Held,
    library: Held,
}

/// The GMAC/s that the GPU and the CPU made last time, to share the next product so that both end at
/// once: of activations' codes, and of floats. Those of an M1, to begin with; the GPU's are none once
/// it has failed.
static SPEEDS: [[AtomicU32; 2]; 2] = [speeds(650.0, 450.0), speeds(300.0, 100.0)];

const fn speeds(gpu: f32, cpu: f32) -> [AtomicU32; 2] {
    [AtomicU32::new(gpu.to_bits()), AtomicU32::new(cpu.to_bits())]
}

/// Whether there is a program for some of the model's weights.
pub(crate) static HELPS: AtomicBool = AtomicBool::new(false);

/// What the weights are multiplied by.
#[derive(Clone, Copy)]
pub(crate) enum By<'a> {
    Codes(&'a Activations),
    /// Rows of so many floats as they are, for weights of floats.
    Floats(&'a [f32], usize),
}

impl By<'_> {
    fn rows(self) -> usize {
        match self {
            By::Codes(a) => a.rows(),
            By::Floats(x, cols) => x.len() / cols,
        }
    }

    /// The values in a row, filled up to whole blocks.
    fn cols(self) -> usize {
        match self {
            By::Codes(a) => a.parts().0.len() / a.rows(),
            By::Floats(_, cols) => cols,
        }
    }

    fn speeds(self) -> &'static [AtomicU32; 2] {
        &SPEEDS[matches!(self, By::Floats(..)) as usize]
    }

    /// What a program takes after the weights: where it is, and its bytes.
    fn inputs(self) -> Vec<(*const c_void, usize)> {
        fn bytes<T>(v: &[T]) -> (*const c_void, usize) {
            (v.as_ptr().cast(), size_of_val(v))
        }
        match self {
            By::Codes(a) => {
                let (codes, scale, offset) = a.parts();
                vec![bytes(codes), bytes(scale), bytes(offset)]
            }
            By::Floats(x, _) => vec![bytes(x)],
        }
    }

    /// The outputs of the weight rows from `first` for the rows from `from`, a slice of `y` for each
    /// of these, by the CPU.
    fn part(self, w: &Weight, y: Vec<&mut [f32]>, from: usize, first: usize) {
        match self {
            By::Codes(a) => w.matmul_part(y, a, from, first),
            By::Floats(x, cols) => {
                let (row, rows, x) = (w.data().len() / w.rows, y.first().map_or(0, |y| y.len()), &x[from * cols..][..y.len() * cols]);
                k::floats_part(y, x, cols, &w.data()[first * row..][..rows * row], w.kind);
            }
        }
    }
}

impl Gpu {
    fn get() -> Option<&'static Gpu> {
        static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
        GPU.get_or_init(|| {
            // SAFETY: it takes nothing, and gives an object that is ours or null.
            let device = Held::new(unsafe { MTLCreateSystemDefaultDevice() })?;
            let source = concat!(include_str!("metal.metal"), "\0");
            let source = msg!(class(c"NSString"), c"stringWithUTF8String:", source.as_ptr().cast() => *const c_char; Id);
            let options = Held::new(msg!(class(c"MTLCompileOptions"), c"new"; Id))?;
            // or it would not round as the CPU does
            msg!(options.0, c"setFastMathEnabled:", false => bool; ());
            let library = msg!(device.0, c"newLibraryWithSource:options:error:",
                source => Id, options.0 => Id, std::ptr::null_mut() => *mut Id; Id);
            Some(Gpu { queue: Held::new(msg!(device.0, c"newCommandQueue"; Id))?, library: Held::new(library)?, device })
        })
        .as_ref()
    }

    /// `len` bytes at `p` for the GPU, where they are: the whole pages that hold them, and where in
    /// these they are.
    fn show(&self, p: *const c_void, len: usize) -> Option<(Held, usize)> {
        let (at, start) = (p as usize % PAGE, p as usize / PAGE * PAGE);
        let buffer = msg!(self.device.0, c"newBufferWithBytesNoCopy:length:options:deallocator:",
            start as Id => Id, (at + len).next_multiple_of(PAGE) => usize, 0 => usize, std::ptr::null_mut() => Id; Id);
        Some((Held::new(buffer)?, at))
    }

    /// Pages for the GPU, which knows them from then on.
    fn pages(&self, pages: &AlignedBuf) -> Option<Id> {
        if pages.shown.get().is_none() {
            let (held, _) = self.show(pages.as_ptr().cast(), pages.len())?;
            pages.shown.get_or_init(|| held);
        }
        pages.shown.get().map(|held| held.0)
    }
}

/// The GPU's program for weights of a kind and rows of a width.
struct Program {
    gpu: &'static Gpu,
    pipeline: Held,
    /// The weight rows and the activation rows that a group of threads takes.
    tile: (usize, usize),
}

/// The program for `kind` and rows of `cols` values, once it is ready. It is made the first time that
/// it is asked for, on a thread of its own: a quarter of a second, and next to nothing from then on, as
/// the system keeps it.
fn program(kind: Kind, cols: usize) -> Option<&'static Program> {
    type Made = Vec<((Kind, usize), Option<&'static Program>)>;
    static MADE: Mutex<Made> = Mutex::new(Vec::new());
    let fits = match kind {
        Kind::Q4K | Kind::Q6K | Kind::Bf16 => cols % 16 == 0,
        // its sums, of products up to 2^10, have to fit in a float
        Kind::W4a8 => cols % 32 == 0 && cols <= 1 << 14,
        _ => false,
    };
    if !fits {
        return None;
    }
    let find = move |made: &Made| made.iter().position(|m| m.0 == (kind, cols));
    let mut made = MADE.lock().unwrap();
    if let Some(i) = find(&made) {
        return made[i].1;
    }
    made.push(((kind, cols), None));
    std::thread::spawn(move || {
        // a pool of one thread, or it would make one of all the cores to see if the program is right
        let one = rayon::ThreadPoolBuilder::new().num_threads(1).build();
        if let Some(program) = one.ok().and_then(|one| one.install(|| pooled(|| Program::new(kind, cols)))) {
            let mut made = MADE.lock().unwrap();
            let i = find(&made).expect("it is there since it was asked for");
            made[i].1 = Some(Box::leak(Box::new(program)));
            HELPS.store(true, Relaxed);
        }
    });
    None
}

/// Whether this Mac's GPU gives the CPU's bits, for `doctor`.
pub(crate) fn works() -> bool {
    static WORKS: OnceLock<bool> = OnceLock::new();
    *WORKS.get_or_init(|| [Kind::Q4K, Kind::Q6K, Kind::W4a8, Kind::Bf16].iter().all(|&kind| pooled(|| Program::new(kind, 256)).is_some()))
}

/// Random numbers of 24 bits.
fn random() -> impl FnMut() -> u32 {
    let mut seed = 7u32;
    move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 8
    }
}

/// Random rows, as floats and as activations, and weights: any codes and scales, and steps and floats
/// of a usual size.
fn sample(kind: Kind, rows: usize, cols: usize, n: usize) -> (Vec<f32>, Activations, Vec<u8>) {
    let mut random = random();
    let mut floats = |n: usize| -> Vec<f32> { (0..n).map(|_| (random() as f32 - 8_388_608.0) * 1e-6).collect() };
    let x = floats(n * cols);
    let mut a = Activations::default();
    a.set_with(&x, cols, false);
    if kind == Kind::Bf16 {
        let w = floats(rows * cols).iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        return (x, a, w);
    }
    let row = kind.row_bytes(cols).expect("whole blocks");
    let mut w: Vec<u8> = (0..rows * row).map(|_| random() as u8).collect();
    if kind.is_whole() {
        // some of the outputs past the ends of 8 bits
        let (input, output) = (0.07, 0.1234f32);
        a.set_fixed(&x, cols, input);
        for eight in w.chunks_exact_mut(8 * row) {
            let head = (0..8).map(|_| (random() % 1000 + 1) as f32 * 1e-5).chain([input, output]);
            eight.chunks_exact_mut(4).zip(head).for_each(|(w, v)| w.copy_from_slice(&v.to_le_bytes()));
        }
        return (x, a, w);
    }
    for block in w.chunks_exact_mut(kind.span()) {
        for at in if kind == Kind::Q4K { 0..4 } else { 208..210 }.step_by(2) {
            let d = f16::from_f32((random() % 1000 + 1) as f32 * 1e-5);
            block[at..at + 2].copy_from_slice(&d.to_le_bytes());
        }
    }
    (x, a, w)
}

impl Program {
    fn new(kind: Kind, cols: usize) -> Option<Program> {
        const UINT: usize = 33;
        let gpu = Gpu::get()?;
        let of_row = cols as u32;
        let constants = Held::new(msg!(class(c"MTLFunctionConstantValues"), c"new"; Id))?;
        msg!(constants.0, c"setConstantValue:type:atIndex:",
            (&raw const of_row).cast() => *const c_void, UINT => usize, 0 => usize; ());
        let (name, tile) = match kind {
            Kind::Q4K => (c"q4k", (ROWS, TILE)),
            Kind::Q6K => (c"q6k", (ROWS, TILE)),
            Kind::W4a8 => (c"w4a8", (ROWS, TILE)),
            _ => (c"bf16", (12, 8)),
        };
        let name = msg!(class(c"NSString"), c"stringWithUTF8String:", name.as_ptr() => *const c_char; Id);
        let function = Held::new(msg!(gpu.library.0, c"newFunctionWithName:constantValues:error:",
            name => Id, constants.0 => Id, std::ptr::null_mut() => *mut Id; Id))?;
        let pipeline = Held::new(msg!(gpu.device.0, c"newComputePipelineStateWithFunction:error:",
            function.0 => Id, std::ptr::null_mut() => *mut Id; Id))?;
        let program = Program { gpu, pipeline, tile };
        // the program counts on groups of 32 threads
        let threads = msg!(program.pipeline.0, c"threadExecutionWidth"; usize);
        (threads == 32 && program.right(kind, cols)).then_some(program)
    }

    /// Whether it gives the CPU's bits for some random numbers, in two seconds: the GPU of GitHub's
    /// virtual Macs never ends.
    fn right(&self, kind: Kind, cols: usize) -> bool {
        let (x, a, sample) = sample(kind, ROWS, cols, TILE);
        let (w, y) = (Weight::of(kind, ROWS, &sample), Room::new(ROWS * TILE));
        let by = if kind.is_float() { By::Floats(&x, cols) } else { By::Codes(&a) };
        let mut want = vec![0f32; ROWS * TILE];
        by.part(&w, want.chunks_exact_mut(ROWS).collect(), 0, 0);
        let part = Part { program: self, w: w.pages(), y: y.pages(), of: ROWS, rows: ROWS };
        let Some(work) = Work::start(&[part], by) else { return false };
        let since = Instant::now();
        while !work.ended() {
            if since.elapsed() > Duration::from_secs(2) {
                // it may still write there
                std::mem::forget((work, w, x, a, y));
                return false;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
        work.wait().is_some() && y.iter().zip(&want).all(|(y, want)| y.to_bits() == want.to_bits())
    }
}

/// The first `rows` rows of a weight that `eights` reordered, some way into its pages, and those
/// where the outputs go: `of` for each activation row.
struct Part<'a> {
    program: &'a Program,
    w: (&'a AlignedBuf, usize),
    y: &'a AlignedBuf,
    of: usize,
    rows: usize,
}

/// Products that the GPU is making. What they take and give has to be there until it ends.
struct Work {
    command: Held,
    _inputs: Vec<(Held, usize)>,
}

impl Work {
    /// Asks for the products of each part and the activation rows, but for those after the last whole
    /// `TILE` of them.
    fn start(parts: &[Part], by: By) -> Option<Work> {
        let gpu = parts.first()?.program.gpu;
        pooled(|| {
            let inputs = by.inputs().into_iter().map(|(p, len)| gpu.show(p, len)).collect::<Option<Vec<_>>>()?;
            let of_part = |p: &Part| Some(((gpu.pages(p.w.0)?, p.w.1), (gpu.pages(p.y)?, 0)));
            let of_parts = parts.iter().map(of_part).collect::<Option<Vec<_>>>()?;
            // both are Metal's until the pool goes, so the command is held
            let command = msg!(gpu.queue.0, c"commandBuffer"; Id);
            let command = Held::new(msg!(command, c"retain"; Id))?;
            let encoder = msg!(command.0, c"computeCommandEncoder"; Id);
            let buffer = |(b, at): (Id, usize), i: usize| msg!(encoder, c"setBuffer:offset:atIndex:", b => Id, at => usize, i => usize; ());
            inputs.iter().zip(1..).for_each(|((b, at), i)| buffer((b.0, *at), i));
            for (p, (w, y)) in parts.iter().zip(of_parts) {
                msg!(encoder, c"setComputePipelineState:", p.program.pipeline.0 => Id; ());
                buffer(w, 0);
                buffer(y, 4);
                let of = p.of as u32;
                msg!(encoder, c"setBytes:length:atIndex:", (&raw const of).cast() => *const c_void, 4 => usize, 5 => usize; ());
                let (rows, tile) = p.program.tile;
                // see metal.metal for the order
                msg!(encoder, c"dispatchThreadgroups:threadsPerThreadgroup:",
                    Size(TILE / tile, p.rows / rows, by.rows() / TILE) => Size, Size(32, 1, 1) => Size; ());
            }
            msg!(encoder, c"endEncoding"; ());
            msg!(command.0, c"commit"; ());
            Some(Work { command, _inputs: inputs })
        })
    }

    fn ended(&self) -> bool {
        const COMPLETED: usize = 4;
        msg!(self.command.0, c"status"; usize) >= COMPLETED
    }

    /// Waits for the end: the seconds that the GPU took, or none if it failed.
    fn wait(&self) -> Option<f32> {
        pooled(|| {
            msg!(self.command.0, c"waitUntilCompleted"; ());
            let took = msg!(self.command.0, c"GPUEndTime"; f64) - msg!(self.command.0, c"GPUStartTime"; f64);
            msg!(self.command.0, c"error"; Id).is_null().then_some(took as f32)
        })
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        // nothing it uses may go before it ends, not even in a panic
        self.wait();
    }
}

/// y[i][s][r] = row r of `ws[i]` . row s, by the CPU and the GPU; or false, and nothing made, where
/// the GPU does not pay.
pub(crate) fn products(ws: &[&Weight], by: By, y: &mut [Room]) -> bool {
    let (n, giga) = (by.rows(), by.cols() as f32 * 1e-9);
    if n < TILE {
        return false;
    }
    let [gpu, cpu] = by.speeds().each_ref().map(|s| f32::from_bits(s.load(Relaxed)));
    let all = (ws.iter().map(|w| w.rows).sum::<usize>() * n) as f32 * giga;
    // both end at once, with what the CPU makes until the GPU starts
    let quota = (all - cpu * START) * gpu / (gpu + cpu) / ((n / TILE * TILE) as f32 * giga);
    quota >= ROWS as f32 && shared(ws, by, y, quota as usize)
}

/// `products`, with about `quota` weight rows for the GPU.
fn shared(ws: &[&Weight], by: By, y: &mut [Room], mut quota: usize) -> bool {
    let (n, cols) = (by.rows(), by.cols());
    let whole = n / TILE * TILE;
    let (mut parts, mut firsts) = (Vec::new(), Vec::new());
    for (w, y) in ws.iter().zip(y.iter_mut()) {
        assert_eq!(y.len(), n * w.rows);
        // eight rows together where it is not of floats, and rows with nothing to fill up
        let takes = (w.eights || w.kind.is_float() || w.kind.is_whole()) && w.kind.row_bytes(cols) == Some(w.data().len() / w.rows);
        let program = if takes { program(w.kind, cols) } else { None };
        let rows = if program.is_some() { quota.min(w.rows) / ROWS * ROWS } else { 0 };
        firsts.push((rows, y.as_mut_ptr() as usize));
        if let Some(program) = program.filter(|_| rows > 0) {
            parts.push(Part { program, w: w.pages(), y: y.pages(), of: w.rows, rows });
        }
        quota -= rows;
    }
    let Some(work) = Work::start(&parts, by) else { return false };
    // the outputs of a weight for the activation rows `s`, only those of the weight rows `r`: the GPU
    // is writing the others
    let outputs = |w: &Weight, y: usize, s: std::ops::Range<usize>, r: std::ops::Range<usize>| -> Vec<&mut [f32]> {
        // SAFETY: they are within y, whose length was seen above, and each is given once: to the CPU
        // while the GPU makes the others, and those to the CPU if the GPU could not, once it has ended.
        s.map(|s| unsafe { std::slice::from_raw_parts_mut((y as *mut f32).add(s * w.rows + r.start), r.len()) }).collect()
    };
    let since = Instant::now();
    ws.par_iter().zip(&firsts).for_each(|(w, &(first, y))| {
        by.part(w, outputs(w, y, 0..n, first..w.rows), 0, first);
        by.part(w, outputs(w, y, whole..n, 0..first), whole, 0);
    });
    let took = since.elapsed().as_secs_f32();
    let made: usize = firsts.iter().map(|f| f.0 * whole * cols).sum();
    let all: usize = ws.iter().map(|w| w.rows * n * cols).sum();
    let learn = |speed: &AtomicU32, macs: usize, seconds: f32| {
        // slowly, as other programs come and go
        let (old, new) = (f32::from_bits(speed.load(Relaxed)), macs as f32 * 1e-9 / seconds);
        speed.store((old + (new - old) / 4.0).to_bits(), Relaxed);
    };
    let [gpu, cpu] = by.speeds();
    if all > made {
        learn(cpu, all - made, took);
    }
    match work.wait() {
        Some(seconds) => learn(gpu, made, seconds),
        None => {
            gpu.store(0f32.to_bits(), Relaxed);
            for (w, &(first, y)) in ws.iter().zip(&firsts) {
                by.part(w, outputs(w, y, 0..whole, 0..first), 0, 0);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the GPU is there for these weights. It has to be on a Mac of one's own; GitHub's never
    /// ends what it is asked.
    fn ready(kind: Kind, cols: usize) -> bool {
        for _ in 0..1000 {
            if program(kind, cols).is_some() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(std::env::var_os("CI").is_some(), "the GPU does not give the CPU's bits for {kind:?}");
        false
    }

    /// Several weights at once, with activation rows and weight rows left over, whatever part of them
    /// the GPU makes.
    #[test]
    fn the_gpu_and_the_cpu_share_products_to_the_bit() {
        for cols in [256, 2560] {
            if ![Kind::Q4K, Kind::Q6K, Kind::Bf16, Kind::W4a8].iter().all(|&kind| ready(kind, cols)) {
                return;
            }
            for n in [48, 49, 130] {
                let (x, a, w) = sample(Kind::Q4K, 200, cols, n);
                // the largest sums there are: every code and scale at an end
                let (_, _, mut v) = sample(Kind::Q6K, 64, cols, 1);
                v[..Kind::Q6K.row_bytes(cols).unwrap()].chunks_exact_mut(210).for_each(|b| {
                    b[..192].fill(0);
                    b[192..208].fill(0x80);
                });
                let ints = [Weight::of(Kind::Q4K, 200, &w), Weight::of(Kind::Q6K, 64, &v)];
                let floats = [Weight::of(Kind::Bf16, 131, &sample(Kind::Bf16, 131, cols, 1).2)];
                // and here too: rows of the least code there is, some against activations all at an end
                let (mut far, _, mut v) = sample(Kind::W4a8, 200, cols, n);
                far[..cols].fill(-9.0);
                v[8 * Kind::W4a8.row_bytes(cols).unwrap() + 64..][..4 * cols].fill(0x88);
                let mut fixed = Activations::default();
                fixed.set_fixed(&far, cols, 0.07);
                let whole = [Weight::of(Kind::W4a8, 200, &v), Weight::of(Kind::W8a8, 64, &sample(Kind::W8a8, 64, cols, 1).2)];
                for (ws, by) in [(&ints[..], By::Codes(&a)), (&floats, By::Floats(&x, cols)), (&whole, By::Codes(&fixed))] {
                    let ws: Vec<&Weight> = ws.iter().collect();
                    let empty = || ws.iter().map(|w| Room::new(n * w.rows)).collect::<Vec<_>>();
                    let mut want = empty();
                    ws.iter().zip(&mut want).for_each(|(w, y)| by.part(w, y.chunks_exact_mut(w.rows).collect(), 0, 0));
                    for quota in [24, 119, 199, 230, 264] {
                        let mut got = empty();
                        assert!(shared(&ws, by, &mut got, quota));
                        let bits = |y: &[Room]| y.iter().flat_map(|y| y.iter()).map(|v| v.to_bits()).collect::<Vec<_>>();
                        assert!(bits(&got) == bits(&want), "{:?}, {cols} values, {n} rows, {quota} weight rows for the GPU", ws[0].kind);
                    }
                }
            }
        }
    }
}
