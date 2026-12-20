//! What needs the operating system: buffers given back for real, reads that skip the file
//! cache, and the process's memory.
#![allow(unsafe_code)]

use std::fs::File;
use std::io;
use std::ops::{Deref, DerefMut};
use std::path::Path;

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
            eprintln!("colibri-rs: {} cannot be read directly: the system's file cache will use memory too", path.display());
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
        eprintln!("colibri-rs: {} cannot be read directly: the system's file cache will use memory too", path.display());
    }
    Ok(f)
}

/// The most memory this process has used so far, in bytes.
#[cfg(target_os = "macos")]
pub fn peak_memory() -> u64 {
    // SAFETY: the struct is plain integers and the call fills it.
    unsafe {
        let mut r: libc::rusage_info_v4 = std::mem::zeroed();
        libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V4, (&raw mut r).cast());
        r.ri_lifetime_max_phys_footprint
    }
}

#[cfg(target_os = "linux")]
pub fn peak_memory() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = status.lines().find_map(|l| l.strip_prefix("VmHWM:")).and_then(|l| l.split_whitespace().next()?.parse::<u64>().ok());
    kb.unwrap_or(0) * 1024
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
