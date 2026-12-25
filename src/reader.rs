//! Threads that read pieces of one file into buffers handed to them.

use crate::sys::{AlignedBuf, open_direct, read_at};
use crate::{Error, Result};
use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

const BLOCK: usize = 4096;

/// A read that ended. The buffer comes back whatever happened.
pub struct Done {
    pub tag: u64,
    pub buf: AlignedBuf,
    pub result: Result<()>,
}

struct Job {
    tag: u64,
    offset: u64,
    buf: AlignedBuf,
    len: usize,
    done: Sender<Done>,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    closed: bool,
}

pub struct Reader {
    queue: Arc<(Mutex<Queue>, Condvar)>,
    threads: Vec<JoinHandle<()>>,
}

impl Reader {
    pub fn new(path: &Path, threads: usize) -> Result<Reader> {
        let queue = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let mut r = Reader { queue: queue.clone(), threads: Vec::new() };
        for _ in 0..threads {
            // one each: some systems read a file open once in one place at a time
            let (file, queue) = (open_direct(path)?, queue.clone());
            r.threads.push(std::thread::Builder::new().name("read".into()).spawn(move || work(&file, &queue))?);
        }
        Ok(r)
    }

    /// Reads `len` bytes at `offset`, a multiple of 4096, into `buf`. `done` gets the result.
    pub fn submit(&self, tag: u64, offset: u64, buf: AlignedBuf, len: usize, done: &Sender<Done>) {
        assert!(offset % BLOCK as u64 == 0 && len.next_multiple_of(BLOCK) <= buf.len());
        self.queue.0.lock().unwrap_or_else(PoisonError::into_inner).jobs.push_back(Job { tag, offset, buf, len, done: done.clone() });
        self.queue.1.notify_one();
    }

    /// Takes back the reads that have not started, but those `keep` says: their tags and buffers.
    pub fn cancel(&self, keep: impl Fn(u64) -> bool) -> Vec<(u64, AlignedBuf)> {
        let mut q = self.queue.0.lock().unwrap_or_else(PoisonError::into_inner);
        let (kept, gone): (VecDeque<Job>, VecDeque<Job>) = q.jobs.drain(..).partition(|j| keep(j.tag));
        q.jobs = kept;
        gone.into_iter().map(|j| (j.tag, j.buf)).collect()
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        let mut q = self.queue.0.lock().unwrap_or_else(PoisonError::into_inner);
        q.closed = true;
        q.jobs.clear();
        drop(q);
        self.queue.1.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn work(file: &File, (queue, more): &(Mutex<Queue>, Condvar)) {
    loop {
        let mut q = queue.lock().unwrap_or_else(PoisonError::into_inner);
        let mut job = loop {
            if let Some(j) = q.jobs.pop_front() {
                break j;
            }
            if q.closed {
                return;
            }
            q = more.wait(q).unwrap_or_else(PoisonError::into_inner);
        };
        drop(q);
        let result = read(file, job.offset, &mut job.buf, job.len);
        // nobody waits for it any more: nothing to do
        let _ = job.done.send(Done { tag: job.tag, buf: job.buf, result });
    }
}

/// `len` bytes, read in whole blocks as direct reads require.
pub fn read(file: &File, offset: u64, buf: &mut [u8], len: usize) -> Result<()> {
    let end = len.next_multiple_of(BLOCK).min(buf.len());
    let mut at = 0;
    while at < len {
        match read_at(file, &mut buf[at..end], offset + at as u64) {
            Ok(n) if at + n >= len => break,
            Ok(n) if n < BLOCK => return Err(Error::Format("the file is cut short".into())),
            // a direct read goes on from a block boundary
            Ok(n) => at = (at + n) / BLOCK * BLOCK,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}
