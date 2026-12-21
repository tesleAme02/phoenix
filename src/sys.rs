//! What needs the operating system: buffers given back for real, reads that skip the file
//! cache, and the process's memory.
#![allow(unsafe_code)]

use half::f16;
use std::fs::File;
use std::io;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// Zeroed pages straight from the system. Untouched pages cost nothing and dropping it returns
/// them at once, which an allocator does not promise.
pub struct AlignedBuf {
    ptr: std::ptr::NonNull<u8>,
    len: usize,
}

// SAFETY: it owns its pages, as a Box<[u8]> does.
unsafe impl Send for AlignedBuf {}
// SAFETY: shared access only reads.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize) -> io::Result<AlignedBuf> {
        assert!(len > 0);
        // SAFETY: a new anonymous mapping touches no existing memory.
        let p =
            unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(AlignedBuf { ptr: std::ptr::NonNull::new(p.cast()).expect("mmap gave null"), len })
    }

    pub fn halves(&self) -> &[f16] {
        // SAFETY: pages are aligned for any number, and every two bytes are some f16.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast(), self.len / 2) }
    }

    pub fn halves_mut(&mut self) -> &mut [f16] {
        // SAFETY: as above, and &mut self makes it the only access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast(), self.len / 2) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: the mapping `new` made, unmapped once.
        unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.len) };
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: `len` initialised bytes, alive as long as self.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and &mut self makes it the only access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

/// Opens a file to be read past the system's cache. Where the file system cannot, it warns and
/// reads through the cache.
#[cfg(target_os = "linux")]
pub fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    match File::options().read(true).custom_flags(libc::O_DIRECT).open(path) {
        Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {
            eprintln!("phoenix: {} cannot be read directly: the system's file cache will use memory too", path.display());
            File::open(path)
        }
        r => r,
    }
}

#[cfg(target_os = "macos")]
pub fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::fd::AsRawFd;
    let f = File::open(path)?;
    // SAFETY: plain fcntl on an open descriptor.
    if unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
        eprintln!("phoenix: {} cannot be read directly: the system's file cache will use memory too", path.display());
    }
    Ok(f)
}

/// The memory this process uses now, and the most it has used so far, in bytes.
#[cfg(target_os = "macos")]
fn footprint() -> (u64, u64) {
    // SAFETY: the struct is plain integers and the call fills it.
    unsafe {
        let mut r: libc::rusage_info_v4 = std::mem::zeroed();
        libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, (&raw mut r).cast());
        (r.ri_phys_footprint, r.ri_lifetime_max_phys_footprint)
    }
}

#[cfg(target_os = "linux")]
fn footprint() -> (u64, u64) {
    (proc_kb("/proc/self/status", "VmRSS:").unwrap_or(0), proc_kb("/proc/self/status", "VmHWM:").unwrap_or(0))
}

/// A line of kilobytes in one of /proc's files, in bytes.
#[cfg(target_os = "linux")]
fn proc_kb(file: &str, name: &str) -> Option<u64> {
    let all = std::fs::read_to_string(file).ok()?;
    let kb: u64 = all.lines().find_map(|l| l.strip_prefix(name))?.split_whitespace().next()?.parse().ok()?;
    Some(kb * 1024)
}

pub fn memory() -> u64 {
    footprint().0
}

pub fn peak_memory() -> u64 {
    footprint().1
}

/// What the system can give without swapping, in bytes: free pages and those of the file cache.
/// All of it when it cannot be told.
#[cfg(target_os = "macos")]
#[allow(deprecated)] // libc points to another crate for mach_host_self
pub fn available_memory() -> u64 {
    // SAFETY: the struct is plain integers, and `count` tells the call its size.
    unsafe {
        let mut v: libc::vm_statistics64 = std::mem::zeroed();
        let mut count = (size_of::<libc::vm_statistics64>() / size_of::<libc::integer_t>()) as libc::mach_msg_type_number_t;
        if libc::host_statistics64(libc::mach_host_self(), libc::HOST_VM_INFO64, (&raw mut v).cast(), &mut count) != 0 {
            return u64::MAX;
        }
        let free = v.free_count.saturating_sub(v.speculative_count);
        (free as u64 + v.external_page_count as u64 + v.purgeable_count as u64) * libc::sysconf(libc::_SC_PAGESIZE).max(0) as u64
    }
}

#[cfg(target_os = "linux")]
pub fn available_memory() -> u64 {
    proc_kb("/proc/meminfo", "MemAvailable:").unwrap_or(u64::MAX)
}

/// The free bytes of the disk that holds `path`, or None when it cannot be told.
pub fn free_space(path: &Path) -> Option<u64> {
    let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: the path is a C string, and the struct is plain integers that the call fills.
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(path.as_ptr(), &mut s) == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
    }
}

/// The machine's memory, in bytes.
pub fn physical_memory() -> u64 {
    // SAFETY: sysconf only reads settings.
    let (pages, size) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
    pages.max(0) as u64 * size.max(0) as u64
}

/// The fast cores: a slow one makes the others wait for its share.
pub fn fast_cores() -> usize {
    let all = std::thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(target_os = "macos")]
    {
        let (mut n, mut size) = (0i32, size_of::<i32>());
        // SAFETY: the name is a C string and the result fits in `n`, whose size is given.
        let r =
            unsafe { libc::sysctlbyname(c"hw.perflevel0.physicalcpu".as_ptr(), (&raw mut n).cast(), &mut size, std::ptr::null_mut(), 0) };
        if r == 0 && n > 0 {
            return all.min(n as usize);
        }
    }
    all
}

/// What Ctrl-C does.
#[derive(Clone, Copy)]
pub enum OnInterrupt {
    Leave = 0,
    /// `interrupted` tells of it.
    Remember = 1,
}

static ON_INTERRUPT: AtomicU8 = AtomicU8::new(OnInterrupt::Leave as u8);
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

pub fn on_interrupt(what: OnInterrupt) {
    extern "C" fn handle(_: libc::c_int) {
        if ON_INTERRUPT.load(Ordering::Relaxed) == OnInterrupt::Leave as u8 {
            // SAFETY: a signal handler may call _exit.
            unsafe { libc::_exit(130) }
        }
        INTERRUPTED.store(true, Ordering::Relaxed);
    }
    INTERRUPTED.store(false, Ordering::Relaxed);
    ON_INTERRUPT.store(what as u8, Ordering::Relaxed);
    // SAFETY: the handler only touches atomics and calls _exit, which signal handlers may do.
    unsafe { libc::signal(libc::SIGINT, handle as extern "C" fn(libc::c_int) as libc::sighandler_t) };
}

/// Whether there was a Ctrl-C since `on_interrupt`.
pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}
