//! What needs the operating system: buffers given back for real, reads that skip the file
//! cache, and the process's memory.
#![allow(unsafe_code)]

use half::f16;
use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::File;
use std::io;
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
#[cfg(windows)]
use windows_sys::Win32::{
    Foundation::ERROR_HANDLE_EOF,
    Storage::FileSystem::{FILE_FLAG_DELETE_ON_CLOSE, FILE_FLAG_NO_BUFFERING, GetDiskFreeSpaceExW},
    System::Console::{CTRL_C_EVENT, SetConsoleCtrlHandler},
    System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree},
    System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS},
    System::SystemInformation::{
        GetLogicalProcessorInformationEx, GlobalMemoryStatusEx, MEMORYSTATUSEX, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    },
    System::Threading::GetCurrentProcess,
};

/// Zeroed pages straight from the system. Untouched pages cost nothing and dropping it returns
/// them at once, which an allocator does not promise.
pub struct AlignedBuf {
    ptr: std::ptr::NonNull<u8>,
    len: usize,
    /// What the GPU knows the pages by, from the first time that it takes them: showing them to it
    /// takes longer than many a product.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) shown: std::sync::OnceLock<crate::metal::Held>,
}

// SAFETY: it owns its pages, as a Box<[u8]> does.
unsafe impl Send for AlignedBuf {}
// SAFETY: shared access only reads.
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn new(len: usize) -> io::Result<AlignedBuf> {
        assert!(len > 0);
        let ptr = std::ptr::NonNull::new(pages(len)).ok_or_else(io::Error::last_os_error)?;
        Ok(AlignedBuf {
            ptr,
            len,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            shown: Default::default(),
        })
    }

    pub fn numbers<T: Number>(&self) -> &[T] {
        // SAFETY: pages are aligned for any number, and any bytes make some.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast(), self.len / size_of::<T>()) }
    }

    pub fn numbers_mut<T: Number>(&mut self) -> &mut [T] {
        // SAFETY: as above, and &mut self makes it the only access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast(), self.len / size_of::<T>()) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // the GPU lets go of the pages before they leave
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        drop(self.shown.take());
        // SAFETY: the pages that `new` took, given back once.
        unsafe { give_back(self.ptr.as_ptr(), self.len) };
    }
}

/// Floats for a moment, as the outputs of a product. Small pages, and all of them where the GPU helps, go
/// from one `Room` to the next until `clear_rooms`, as the system takes a while to make new ones ready.
pub struct Room {
    /// There until it is dropped.
    pages: Option<AlignedBuf>,
    len: usize,
}

/// The pages that no `Room` has now.
static ROOMS: Mutex<Vec<AlignedBuf>> = Mutex::new(Vec::new());

/// Of the pages that are free, the least that `bytes` fit in. If there are none, the largest go, so
/// that no more are kept than were in use at once.
fn fitting(free: &mut Vec<AlignedBuf>, bytes: usize) -> Option<AlignedBuf> {
    let by_len = |&i: &usize| free[i].len;
    if let Some(i) = (0..free.len()).filter(|&i| free[i].len >= bytes).min_by_key(by_len) {
        return Some(free.swap_remove(i));
    }
    if let Some(i) = (0..free.len()).max_by_key(by_len) {
        free.swap_remove(i);
    }
    None
}

impl Room {
    /// For `len` floats, whose values are any until they are written.
    pub fn new(len: usize) -> Room {
        let bytes = (len * 4).max(1);
        let pages = fitting(&mut ROOMS.lock().unwrap(), bytes);
        let pages = pages.unwrap_or_else(|| AlignedBuf::new(bytes).expect("memory for a product"));
        Room { pages: Some(pages), len }
    }

    pub(crate) fn pages(&self) -> &AlignedBuf {
        self.pages.as_ref().expect("there until it is dropped")
    }
}

impl Deref for Room {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: pages are aligned for any number, every four bytes are some f32, and `new` took
        // pages for `len` of them.
        unsafe { std::slice::from_raw_parts(self.pages().ptr.as_ptr().cast(), self.len) }
    }
}

impl DerefMut for Room {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as above, and &mut self makes it the only access.
        unsafe { std::slice::from_raw_parts_mut(self.pages().ptr.as_ptr().cast(), self.len) }
    }
}

/// Whether pages wait for the next `Room`. Without the GPU large ones would save little time, and they
/// would take the memory of some experts.
fn kept(pages: &AlignedBuf) -> bool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if crate::metal::HELPS.load(Ordering::Relaxed) {
        return true;
    }
    pages.len < 1 << 20
}

impl Drop for Room {
    fn drop(&mut self) {
        if let Some(pages) = self.pages.take().filter(kept) {
            ROOMS.lock().unwrap().push(pages);
        }
    }
}

/// Gives the system the pages that no `Room` has.
pub fn clear_rooms() {
    let free = std::mem::take(&mut *ROOMS.lock().unwrap());
    drop(free);
}

/// Zeroed pages for `len` bytes, or null if there is no room.
fn pages(len: usize) -> *mut u8 {
    #[cfg(windows)]
    // SAFETY: new pages touch no existing memory.
    return unsafe { VirtualAlloc(std::ptr::null(), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) }.cast();
    #[cfg(unix)]
    {
        let (null, access) = (std::ptr::null_mut(), libc::PROT_READ | libc::PROT_WRITE);
        // SAFETY: a new anonymous mapping touches no existing memory.
        let p = unsafe { libc::mmap(null, len, access, libc::MAP_PRIVATE | libc::MAP_ANON, -1, 0) };
        if p == libc::MAP_FAILED { null.cast() } else { p.cast() }
    }
}

/// # Safety
/// `ptr` came from `pages(len)`, and nobody uses it any more.
unsafe fn give_back(ptr: *mut u8, len: usize) {
    // SAFETY: the caller's word.
    unsafe {
        #[cfg(unix)]
        libc::munmap(ptr.cast(), len);
        #[cfg(windows)]
        {
            let _ = len;
            VirtualFree(ptr.cast(), 0, MEM_RELEASE);
        }
    }
}

/// The program's allocator: the system's, but large buffers go back as soon as they are freed.
/// macOS keeps hundreds of MB of them for later, which count as used, and the experts want them.
pub struct Allocator;

/// The largest that the system's allocator is asked for. macOS's keeps all that is freed of 16 KB or more, but
/// a limit of 32 KB saved no more than this one. The other systems were not measured.
const SMALL: usize = if cfg!(target_os = "macos") { 1 << 17 } else { 1 << 20 };

fn small(l: &Layout) -> bool {
    l.size() <= SMALL || l.align() > 4096
}

// SAFETY: each layout always goes to the same of two allocators, and pages are of those who asked
// for them until they are given back.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: the caller's word, passed on.
        if small(&l) { unsafe { System.alloc(l) } } else { pages(l.size()) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        // SAFETY: as above.
        if small(&l) { unsafe { System.alloc_zeroed(l) } } else { pages(l.size()) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, l: Layout) {
        // SAFETY: as above.
        unsafe { if small(&l) { System.dealloc(ptr, l) } else { give_back(ptr, l.size()) } }
    }
    unsafe fn realloc(&self, ptr: *mut u8, l: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller gives a size that is good for the alignment.
        let new = unsafe { Layout::from_size_align_unchecked(size, l.align()) };
        // SAFETY: the caller's word, and the two buffers are different ones.
        unsafe {
            if small(&l) && small(&new) {
                return System.realloc(ptr, l, size);
            }
            let to = self.alloc(new);
            if !to.is_null() {
                std::ptr::copy_nonoverlapping(ptr, to, l.size().min(size));
                self.dealloc(ptr, l);
            }
            to
        }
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
    let f = File::open(path)?;
    if !uncached(&f) {
        eprintln!("phoenix: {} cannot be read directly: the system's file cache will use memory too", path.display());
    }
    Ok(f)
}

#[cfg(target_os = "macos")]
fn uncached(f: &File) -> bool {
    use std::os::fd::AsRawFd;
    // SAFETY: plain fcntl on an open descriptor.
    unsafe { libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1) != -1 }
}

#[cfg(windows)]
pub fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    File::options().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(path)
}

/// Reads at a place of the file. Direct reads want whole blocks.
pub fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_at(file, buf, offset);
    #[cfg(windows)]
    match std::os::windows::fs::FileExt::seek_read(file, buf, offset) {
        // the end of the file, which is no error elsewhere
        Err(e) if e.raw_os_error() == Some(ERROR_HANDLE_EOF as i32) => Ok(0),
        r => r,
    }
}

/// Writes all of `buf` at a place of the file.
pub fn write_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::write_all_at(file, buf, offset);
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < buf.len() {
            done += std::os::windows::fs::FileExt::seek_write(file, &buf[done..], offset + done as u64)?;
        }
        Ok(())
    }
}

/// Where phoenix keeps what is this user's.
pub fn own_dir() -> Option<PathBuf> {
    std::env::home_dir().filter(|h| h.is_absolute()).map(|h| h.join(".phoenix"))
}

/// A directory that only this user can look into.
pub fn private_dir(path: &Path) -> io::Result<()> {
    let mut dir = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut dir, 0o700);
    dir.recursive(true).create(path)
}

/// A new file in `dir` that nobody else can open. The system takes it away when it is closed,
/// however the program ends.
pub fn nameless(dir: &Path, number: u64) -> io::Result<File> {
    private_dir(dir)?;
    let path = dir.join(format!("conversation-{}-{number}", std::process::id()));
    let mut open = File::options();
    open.read(true).write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        open.share_mode(0).custom_flags(FILE_FLAG_DELETE_ON_CLOSE).open(path)
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let file = open.mode(0o600).open(&path)?;
        std::fs::remove_file(path)?;
        // the system's cache is memory that the experts could use
        #[cfg(target_os = "macos")]
        uncached(&file);
        Ok(file)
    }
}

/// Numbers whose bytes can be any.
pub trait Number: Copy {}
impl Number for f32 {}
impl Number for f16 {}
impl Number for i8 {}
impl Number for u8 {}

pub fn bytes_mut<T: Number>(x: &mut [T]) -> &mut [u8] {
    // SAFETY: the same memory, alive as long; bytes need no alignment, and any of them make a number.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), size_of_val(x)) }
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

#[cfg(windows)]
fn footprint() -> (u64, u64) {
    // SAFETY: the struct is plain integers and the call fills it, given its size.
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) == 0 {
            return (0, 0);
        }
        // what it holds for itself; the working set leaves out what was swapped
        (c.PagefileUsage as u64, c.PeakPagefileUsage as u64)
    }
}

/// The memory of the container this runs in: its limit, and what is left of it. None without one.
#[cfg(target_os = "linux")]
fn container() -> Option<(u64, u64)> {
    let group = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let own = group.lines().find_map(|l| l.strip_prefix("0::/"))?;
    let read = |p: &Path, name: &str| std::fs::read_to_string(p.join(name)).ok()?.trim().parse::<u64>().ok();
    // the limits of the groups around it count too
    let root = Path::new("/sys/fs/cgroup");
    let own = root.join(own);
    let all = own.ancestors().take_while(|p| p.starts_with(root)).filter_map(|p| {
        let max = read(p, "memory.max")?;
        // files in the cache are given back when others need the room
        let files = std::fs::read_to_string(p.join("memory.stat")).ok();
        let files = files.as_ref().and_then(|s| s.lines().find_map(|l| l.strip_prefix("inactive_file "))).and_then(|v| v.parse().ok());
        Some((max, max.saturating_sub(read(p, "memory.current")?.saturating_sub(files.unwrap_or(0)))))
    });
    all.reduce(|a, b| (a.0.min(b.0), a.1.min(b.1)))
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
    let all = proc_kb("/proc/meminfo", "MemAvailable:").unwrap_or(u64::MAX);
    container().map_or(all, |c| all.min(c.1))
}

#[cfg(windows)]
pub fn available_memory() -> u64 {
    memory_status().map_or(u64::MAX, |m| m.ullAvailPhys)
}

#[cfg(windows)]
fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the struct is plain integers and the call fills it, given its size.
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        (GlobalMemoryStatusEx(&mut m) != 0).then_some(m)
    }
}

/// The free bytes of the disk that holds `path`, or None when it cannot be told.
#[cfg(windows)]
pub fn free_space(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    let path: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0;
    // SAFETY: the path ends in a zero, and the call may leave out the other two results.
    let r = unsafe { GetDiskFreeSpaceExW(path.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut()) };
    (r != 0).then_some(free)
}

/// The free bytes of the disk that holds `path`, or None when it cannot be told.
#[cfg(unix)]
pub fn free_space(path: &Path) -> Option<u64> {
    let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: the path is a C string, and the struct is plain integers that the call fills.
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(path.as_ptr(), &mut s) == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
    }
}

/// The machine's memory, or the container's, in bytes.
pub fn physical_memory() -> u64 {
    #[cfg(windows)]
    return memory_status().map_or(0, |m| m.ullTotalPhys);
    #[cfg(unix)]
    {
        // SAFETY: sysconf only reads settings.
        let (pages, size) = unsafe { (libc::sysconf(libc::_SC_PHYS_PAGES), libc::sysconf(libc::_SC_PAGESIZE)) };
        let all = pages.max(0) as u64 * size.max(0) as u64;
        #[cfg(target_os = "linux")]
        let all = container().map_or(all, |c| all.min(c.0));
        all
    }
}

/// The fast cores, each once: a slow one makes the others wait for its share, and two threads on
/// one have only its arithmetic to share.
pub fn fast_cores() -> usize {
    let all = std::thread::available_parallelism().map_or(1, |n| n.get());
    cores().map_or(all, |n| n.clamp(1, all))
}

/// The cores that read a prompt: the slow ones too, as its products are cut in parts for whoever is
/// free. An M1's four slow cores take a sixth off the time.
// shortcut: only on a Mac, where it was measured; elsewhere, once measured on a processor with slow cores
pub fn reading_cores() -> usize {
    let fast = fast_cores();
    #[cfg(target_os = "macos")]
    return cores_named(c"hw.physicalcpu").map_or(fast, |n| n.max(fast));
    #[cfg(not(target_os = "macos"))]
    fast
}

#[cfg(target_os = "macos")]
fn cores() -> Option<usize> {
    cores_named(c"hw.perflevel0.physicalcpu")
}

#[cfg(target_os = "macos")]
fn cores_named(name: &std::ffi::CStr) -> Option<usize> {
    let (mut n, mut size) = (0i32, size_of::<i32>());
    // SAFETY: the name is a C string and the result fits in `n`, whose size is given.
    let r = unsafe { libc::sysctlbyname(name.as_ptr(), (&raw mut n).cast(), &mut size, std::ptr::null_mut(), 0) };
    (r == 0 && n > 0).then_some(n as usize)
}

#[cfg(target_os = "linux")]
fn cores() -> Option<usize> {
    let mut found = std::collections::BTreeMap::new();
    for dir in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let read = |name: &str| std::fs::read_to_string(dir.path().join(name)).ok();
        // threads of the same core name the same list
        if let Some(core) = read("topology/thread_siblings_list") {
            found.insert(core, read("cpufreq/cpuinfo_max_freq").and_then(|f| f.trim().parse::<u64>().ok()).unwrap_or(0));
        }
    }
    let most = *found.values().max()?;
    // the small cores of a mixed processor run at two thirds of the big ones, or less
    Some(found.values().filter(|f| **f * 4 >= most * 3).count())
}

#[cfg(windows)]
fn cores() -> Option<usize> {
    let mut bytes = 0;
    // SAFETY: the first call only says how much room the second needs, and the second gets it.
    unsafe {
        GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut bytes);
        // of u64, as the entries are aligned to 8
        let mut buf = vec![0u64; (bytes as usize).div_ceil(8)];
        if GetLogicalProcessorInformationEx(RelationProcessorCore, buf.as_mut_ptr().cast(), &mut bytes) == 0 {
            return None;
        }
        let (mut at, mut classes) = (0, Vec::new());
        while at < bytes as usize {
            // SAFETY: entries follow each other, each as long as it says, within `bytes`.
            let entry = &*buf.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
            classes.push(entry.Anonymous.Processor.EfficiencyClass);
            at += (entry.Size as usize).max(8);
        }
        let fast = *classes.iter().max()?;
        Some(classes.iter().filter(|c| **c == fast).count())
    }
}

/// Why this build cannot run on this processor, if so.
pub fn unfit() -> Option<&'static str> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // not `is_x86_feature_detected`, which believes what the build was told
        let (one, seven) = (std::arch::x86_64::__cpuid(1), std::arch::x86_64::__cpuid_count(7, 0));
        let (fma, avx2) = (one.ecx >> 12 & 1 == 1, seven.ebx >> 5 & 1 == 1);
        if !(fma && avx2) {
            return Some("this processor has no AVX2: build phoenix with RUSTFLAGS=\"-Ctarget-cpu=x86-64-v2\", which is much slower");
        }
    }
    None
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
    INTERRUPTED.store(false, Ordering::Relaxed);
    ON_INTERRUPT.store(what as u8, Ordering::Relaxed);
    #[cfg(unix)]
    {
        extern "C" fn handle(_: libc::c_int) {
            if ON_INTERRUPT.load(Ordering::Relaxed) == OnInterrupt::Leave as u8 {
                // SAFETY: a signal handler may call _exit.
                unsafe { libc::_exit(130) }
            }
            INTERRUPTED.store(true, Ordering::Relaxed);
        }
        // SAFETY: the handler only touches atomics and calls _exit, which signal handlers may do.
        unsafe { libc::signal(libc::SIGINT, handle as extern "C" fn(libc::c_int) as libc::sighandler_t) };
    }
    #[cfg(windows)]
    {
        unsafe extern "system" fn handle(event: u32) -> i32 {
            let keep = event == CTRL_C_EVENT && ON_INTERRUPT.load(Ordering::Relaxed) == OnInterrupt::Remember as u8;
            if keep {
                INTERRUPTED.store(true, Ordering::Relaxed);
            }
            // 0: the next handler, which ends the program
            keep as i32
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        // SAFETY: the handler only touches atomics, and lives as long as the program.
        ONCE.call_once(|| unsafe {
            SetConsoleCtrlHandler(Some(handle), 1);
        });
    }
}

/// Whether there was a Ctrl-C since `on_interrupt`.
pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_room_takes_the_least_pages_that_fit() {
        let mut free: Vec<_> = [40_000, 100_000, 60_000].iter().map(|&len| AlignedBuf::new(len).unwrap()).collect();
        assert_eq!(fitting(&mut free, 50_000).unwrap().len(), 60_000);
        // none are enough: the largest make way for the new ones
        assert!(fitting(&mut free, 100_001).is_none());
        assert_eq!(free.iter().map(|b| b.len()).collect::<Vec<_>>(), [40_000]);
    }
}
