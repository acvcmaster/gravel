//! The ring of [`crate::direct_io::PageReader`] on macOS: a pool of reader threads that `pread` pages from files opened
//! with `F_NOCACHE`, and a queue of finished reads.
//!
//! macOS has no `io_uring` and no completion port, and its POSIX AIO runs on threads of its own, so threads that each
//! hold one read in flight are what keeps an `NVMe` queue busy. A buffer stays at its address and untouched by the
//! reader from its submission until its completion is delivered, which [`crate::direct_io::PageReader`] guarantees;
//! the threads write into it only in between. Both modes of [`crate::direct_io::UringMode`] run alike.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "a result is at most a page, and an errno is small"
)]

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::os::fd::{AsRawFd, RawFd};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use crate::direct_io::{
    DirectFile, DirectIoError, PAGE_BYTES, PAGE_SIZE, PageBuffers, PageRead, Sink, UringMode,
    io_error,
};

/// Reader threads, at most one per buffer. Not measured on a Mac yet.
const READERS: usize = 8;

/// Opens a file for the ring: read-only, with `F_NOCACHE` and without read-ahead.
pub(crate) fn open(path: &Path) -> Result<File, DirectIoError> {
    let file = OpenOptions::new()
        .read(true)
        .open(path)
        .map_err(|error| io_error(("open", path), error))?;
    for (flag, value) in [(libc::F_NOCACHE, 1), (libc::F_RDAHEAD, 0)] {
        // SAFETY: the descriptor is open while `file` lives, and these commands take an integer.
        if unsafe { libc::fcntl(file.as_raw_fd(), flag, value) } == -1 {
            return Err(io_error(
                ("setting F_NOCACHE on", path),
                std::io::Error::last_os_error(),
            ));
        }
    }

    Ok(file)
}

/// One page to read.
struct Job {
    /// The descriptor, open while the reader lives.
    fd: RawFd,
    /// Where in the file.
    offset: u64,
    /// The address of the page buffer.
    buffer: usize,
    /// The buffer's index, returned with the result.
    slot: u32,
}

/// What the threads and the ring share, under one lock.
#[derive(Default)]
struct State {
    /// Reads not taken by a thread yet.
    jobs: VecDeque<Job>,
    /// Finished reads not yet delivered: buffer index and bytes read, or a negative errno.
    finished: Vec<(u32, i32)>,
    /// Reads submitted and not finished.
    outstanding: usize,
    /// Set when the ring is dropped.
    stop: bool,
}

/// The lock and its two conditions.
#[derive(Default)]
struct Shared {
    /// The state.
    state: Mutex<State>,
    /// Signalled when there is a job or the ring stops.
    work: Condvar,
    /// Signalled when a read finishes.
    done: Condvar,
}

impl Shared {
    /// The state, also after a thread panicked while holding it, which no code here can do.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Reads one page into the buffer of a job. Returns the bytes read, fewer only at the end of the file, or `-errno`.
fn read_page(job: &Job) -> i32 {
    let mut done = 0usize;
    while done < PAGE_SIZE {
        let Ok(offset) = libc::off_t::try_from(job.offset + done as u64) else {
            return -libc::EOVERFLOW;
        };
        // SAFETY: the buffer is a page that the reader keeps allocated and does not touch until this read's completion
        // is delivered; `done` stays below its length.
        let count = unsafe {
            libc::pread(
                job.fd,
                (job.buffer + done) as *mut libc::c_void,
                PAGE_SIZE - done,
                offset,
            )
        };
        match count {
            0 => break,
            count if count > 0 => done += count.cast_unsigned(),
            _ => {
                let error = std::io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or(libc::EIO);
                if error != libc::EINTR {
                    return -error;
                }
            }
        }
    }

    done as i32
}

/// The loop of one reader thread.
fn serve(shared: &Shared) {
    let mut state = shared.lock();
    loop {
        let Some(job) = state.jobs.pop_front() else {
            if state.stop {
                return;
            }

            state = shared
                .work
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            continue;
        };
        drop(state);
        let result = read_page(&job);
        state = shared.lock();
        state.finished.push((job.slot, result));
        state.outstanding -= 1;
        shared.done.notify_all();
    }
}

/// The reader threads and their queues.
pub(crate) struct Ring {
    /// What the threads share.
    shared: Arc<Shared>,
    /// The threads.
    threads: Vec<JoinHandle<()>>,
    /// The files' descriptors, which the reader keeps open for longer than this ring.
    fds: Vec<RawFd>,
}

impl Ring {
    /// Starts the threads.
    pub(crate) fn new(
        (files, buffers): (&[DirectFile], &PageBuffers),
        _mode: UringMode,
    ) -> Result<Self, DirectIoError> {
        let mut ring = Self {
            shared: Arc::new(Shared::default()),
            threads: Vec::new(),
            fds: files.iter().map(|file| file.file().as_raw_fd()).collect(),
        };
        // On failure, the threads that started are stopped by the ring's drop.
        for index in 0..READERS.min(buffers.pages()) {
            let shared = Arc::clone(&ring.shared);
            let thread = std::thread::Builder::new()
                .name(format!("gravel-read-{index}"))
                .spawn(move || serve(&shared))
                .map_err(|source| DirectIoError::Io {
                    what: "starting a reader thread".to_owned(),
                    source,
                })?;
            ring.threads.push(thread);
        }

        Ok(ring)
    }

    /// Queues the reads.
    #[allow(
        clippy::unnecessary_wraps,
        reason = "the same signature as the `io_uring` ring, whose submission can fail"
    )]
    pub(crate) fn submit(
        &mut self,
        (reads, slots, buffers): (&[PageRead], &[u32], &PageBuffers),
    ) -> Result<(), DirectIoError> {
        if reads.is_empty() {
            return Ok(());
        }

        let mut state = self.shared.lock();
        for (read, slot) in reads.iter().zip(slots) {
            state.jobs.push_back(Job {
                fd: self.fds[read.file as usize],
                offset: read.page * PAGE_BYTES,
                buffer: buffers.page(*slot) as usize,
                slot: *slot,
            });
        }

        state.outstanding += reads.len();
        drop(state);
        self.shared.work.notify_all();
        Ok(())
    }

    /// Delivers finished reads without waiting.
    #[allow(
        clippy::unnecessary_wraps,
        reason = "the same signature as the `io_uring` ring, whose collection can fail"
    )]
    pub(crate) fn collect(&mut self, sink: &mut Sink<'_>) -> Result<(), DirectIoError> {
        let finished = std::mem::take(&mut self.shared.lock().finished);
        for read in finished {
            sink.deliver(read);
        }

        Ok(())
    }

    /// Blocks until enough reads have finished, given the caller's remaining count and what is in flight.
    #[allow(
        clippy::unnecessary_wraps,
        reason = "the same signature as the `io_uring` ring, whose wait can fail"
    )]
    pub(crate) fn block_for(
        &mut self,
        (remaining, in_flight): (usize, usize),
    ) -> Result<(), DirectIoError> {
        let wanted = remaining.min(in_flight);
        let mut state = self.shared.lock();
        while state.finished.len() < wanted && state.outstanding > 0 {
            state = self
                .shared
                .done
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }

        Ok(())
    }

    /// Waits until every read that was submitted has finished. Always true: a thread never gives up a read.
    pub(crate) fn quiesce(&mut self, _in_flight: usize) -> bool {
        let mut state = self.shared.lock();
        while state.outstanding > 0 {
            state = self
                .shared
                .done
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }

        true
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        self.quiesce(0);
        self.shared.lock().stop = true;
        self.shared.work.notify_all();
        for thread in self.threads.drain(..) {
            drop(thread.join());
        }
    }
}
