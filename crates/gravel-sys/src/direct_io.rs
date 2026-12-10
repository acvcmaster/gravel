//! Page-aligned `O_DIRECT` reads of the n-gram table, submitted in batches and collected later.
//!
//! [`PageReader`] owns its page buffers and has two backends behind one API: a pool of threads
//! blocking in `pread`, and `io_uring` with fixed files and registered buffers, through raw system
//! calls. A completion carries the caller's tag and a [`BufferSlot`], which holds the page until
//! it is released. The set-associative row cache of `gravel-core` sits above this.
//!
//! [`DirectFile::open`] refuses a file on a rotational disk, or on a device it cannot identify.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "this target is 64-bit Linux, and the values here are bounded by the queue depth"
)]

use std::fs::{File, OpenOptions};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// The size of one read, and the alignment of offsets and buffers.
pub const PAGE_SIZE: usize = 4096;
/// `PAGE_SIZE` as a file offset.
const PAGE_BYTES: u64 = 4096;
/// Polls between looks at the clock while a collector spins.
const POLLS_PER_CLOCK_CHECK: u32 = 16;

/// A failure of direct file I/O.
#[derive(Debug, thiserror::Error)]
pub enum DirectIoError {
    /// A system call or file operation failed.
    #[error("{what} failed: {source}")]
    Io {
        /// The operation.
        what: String,
        /// The cause.
        source: std::io::Error,
    },
    /// The file lives on a rotational disk, which the n-gram path must refuse.
    #[error("{path} is on the rotational disk {device}; the n-gram table needs an SSD")]
    Rotational {
        /// The file.
        path: PathBuf,
        /// The rotational device.
        device: String,
    },
    /// The device behind the file could not be identified, so it cannot be shown to be an SSD.
    #[error("cannot identify the disk under {path}: {detail}")]
    UnknownDevice {
        /// The file.
        path: PathBuf,
        /// What was missing.
        detail: String,
    },
    /// A read points outside its file, or at a file that the reader does not have.
    #[error("page {page} of file {file} is outside the {pages} complete pages it has")]
    OutOfRange {
        /// The file index.
        file: u32,
        /// The page.
        page: u64,
        /// Complete pages in that file.
        pages: u64,
    },
    /// A reader needs a queue depth and at least one file and thread.
    #[error("invalid reader configuration: {0}")]
    BadConfig(&'static str),
}

/// Builds the error of a failed system call from `errno`.
fn last_error(what: &str) -> DirectIoError {
    DirectIoError::Io {
        what: what.to_owned(),
        source: std::io::Error::last_os_error(),
    }
}

/// Builds the error of a failed file operation.
fn io_error((what, path): (&str, &Path), source: std::io::Error) -> DirectIoError {
    DirectIoError::Io {
        what: format!("{what} {}", path.display()),
        source,
    }
}

/// A `sysfs` tree of block devices. Tests point this at a fake one.
struct SysBlock<'a> {
    /// The directory holding `MAJOR:MINOR` links, normally `/sys/dev/block`.
    root: &'a Path,
}

impl SysBlock<'_> {
    /// Finds a rotational disk under a device, following partitions, stacked devices and loops.
    /// Returns its name, or `None` if all disks under the device are non-rotational.
    fn rotational_disk(&self, (major, minor): (u32, u32)) -> Result<Option<String>, String> {
        let link = self.root.join(format!("{major}:{minor}"));
        let device =
            std::fs::canonicalize(&link).map_err(|error| format!("{}: {error}", link.display()))?;
        check_device_dir(&device)
    }
}

/// [`SysBlock::rotational_disk`] for a resolved device directory.
fn check_device_dir(device: &Path) -> Result<Option<String>, String> {
    let disk = if device.join("partition").exists() {
        device
            .parent()
            .ok_or_else(|| format!("{} has no parent disk", device.display()))?
    } else {
        device
    };
    let name = disk
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    let flag_path = disk.join("queue/rotational");
    let flag = std::fs::read_to_string(&flag_path)
        .map_err(|error| format!("{}: {error}", flag_path.display()))?;
    if flag.trim() != "0" {
        return Ok(Some(name));
    }

    let Ok(lower) = std::fs::read_dir(disk.join("slaves")) else {
        return Ok(None);
    };
    for entry in lower {
        let entry = entry.map_err(|error| format!("{}: {error}", disk.display()))?;
        let resolved = std::fs::canonicalize(entry.path())
            .map_err(|error| format!("{}: {error}", entry.path().display()))?;
        if let Some(found) = check_device_dir(&resolved)? {
            return Ok(Some(found));
        }
    }

    Ok(None)
}

/// The source device of the longest mount point holding `path`, from `/proc/self/mountinfo` text.
/// File systems such as btrfs report an anonymous device for files, so this is the way to the disk.
fn mount_source(mountinfo: &str, path: &Path) -> Option<String> {
    let mut best: Option<(usize, &str)> = None;
    for line in mountinfo.lines() {
        let mut fields = line.split(' ');
        let mount_point = fields.nth(4)?;
        let source = line.split(" - ").nth(1)?.split(' ').nth(1)?;
        let longer = best.is_none_or(|(length, _)| mount_point.len() >= length);
        if path.starts_with(mount_point) && longer {
            best = Some((mount_point.len(), source));
        }
    }

    best.map(|(_, source)| source.to_owned())
}

/// The device numbers behind a path. A block device special file gives its own number.
fn device_numbers(path: &Path) -> Result<(u32, u32), DirectIoError> {
    let metadata = std::fs::metadata(path).map_err(|error| io_error(("stat", path), error))?;
    let number = if metadata.file_type().is_block_device() {
        metadata.rdev()
    } else {
        metadata.dev()
    };
    let numbers = (libc::major(number), libc::minor(number));
    if numbers.0 != 0 {
        return Ok(numbers);
    }

    let unknown = |detail: String| DirectIoError::UnknownDevice {
        path: path.to_owned(),
        detail,
    };
    let resolved =
        std::fs::canonicalize(path).map_err(|error| io_error(("resolve", path), error))?;
    let mountinfo = std::fs::read_to_string("/proc/self/mountinfo")
        .map_err(|error| unknown(format!("mountinfo: {error}")))?;
    let source = mount_source(&mountinfo, &resolved)
        .ok_or_else(|| unknown("no mount point holds it".to_owned()))?;
    if !source.starts_with("/dev/") {
        return Err(unknown(format!("it is on {source}, which is not a disk")));
    }

    let source_metadata =
        std::fs::metadata(&source).map_err(|error| unknown(format!("{source}: {error}")))?;
    let number = source_metadata.rdev();
    Ok((libc::major(number), libc::minor(number)))
}

/// Refuses a path on a rotational disk, or one whose disk cannot be identified.
///
/// # Errors
/// [`DirectIoError::Rotational`] or [`DirectIoError::UnknownDevice`], and a stat failure.
pub fn ensure_not_rotational(path: &Path) -> Result<(), DirectIoError> {
    let numbers = device_numbers(path)?;
    let sys = SysBlock {
        root: Path::new("/sys/dev/block"),
    };
    let found = sys
        .rotational_disk(numbers)
        .map_err(|detail| DirectIoError::UnknownDevice {
            path: path.to_owned(),
            detail,
        })?;
    match found {
        Some(device) => Err(DirectIoError::Rotational {
            path: path.to_owned(),
            device,
        }),
        None => Ok(()),
    }
}

/// A file opened for `O_DIRECT` reads, on a disk known not to be rotational.
#[derive(Debug)]
pub struct DirectFile {
    /// The open file.
    file: File,
    /// Complete pages in the file. A partial last page is not readable through this path.
    pages: u64,
}

impl DirectFile {
    /// Opens a file read-only, after refusing a rotational disk.
    ///
    /// # Errors
    /// See [`ensure_not_rotational`], and a failure to open the file with `O_DIRECT`.
    pub fn open(path: &Path) -> Result<Self, DirectIoError> {
        ensure_not_rotational(path)?;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT | libc::O_CLOEXEC)
            .open(path)
            .map_err(|error| io_error(("open", path), error))?;
        let length = file
            .metadata()
            .map_err(|error| io_error(("stat", path), error))?
            .len();
        Ok(Self {
            file,
            pages: length / PAGE_BYTES,
        })
    }

    /// Complete pages in the file.
    #[must_use]
    pub fn pages(&self) -> u64 {
        self.pages
    }
}

/// One read to submit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRead {
    /// The index of the file in the reader's list.
    pub file: u32,
    /// The page within the file.
    pub page: u64,
    /// A value returned with the completion.
    pub tag: u64,
}

/// A page held by the caller after a completion, until [`PageReader::release`].
#[derive(Debug)]
pub struct BufferSlot {
    /// The reader that owns the buffer.
    owner: u64,
    /// The buffer's position.
    index: u32,
}

/// How a read ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadStatus {
    /// The whole page arrived.
    Complete,
    /// Fewer bytes than a page arrived.
    Short(u32),
    /// The read failed with this `errno`.
    Failed(i32),
}

/// One finished read.
#[derive(Debug)]
pub struct Completion {
    /// The tag of the [`PageRead`].
    pub tag: u64,
    /// How it ended.
    pub status: ReadStatus,
    /// The buffer, which must be given back through [`PageReader::release`] even after a failure.
    pub slot: BufferSlot,
}

/// How a reader runs its `io_uring`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UringMode {
    /// Completions are posted from task work, which interrupts the submitting thread.
    Interrupt,
    /// `SINGLE_ISSUER | DEFER_TASKRUN`: completions are posted only when the collector asks.
    DeferTaskrun,
}

/// The backend of a reader.
#[derive(Clone, Debug)]
pub enum Backend {
    /// A pool of threads blocking in `pread`.
    Pread {
        /// Threads, which set the queue depth actually reachable.
        threads: usize,
        /// Logical CPUs that the threads are confined to; empty leaves them free.
        cpus: Vec<usize>,
        /// How long an idle thread spins before it sleeps.
        spin: Duration,
    },
    /// `io_uring` with fixed files and registered buffers.
    Uring(UringMode),
}

/// How [`PageReader::wait`] waits.
pub struct WaitFor<'a> {
    /// Receives completions.
    pub out: &'a mut Vec<Completion>,
    /// Completions to wait for. It is capped by what is in flight.
    pub min: usize,
    /// How long to spin before blocking.
    pub spin: Duration,
}

/// An `O_DIRECT` reader with a fixed set of page buffers, one per possible read in flight.
pub struct PageReader {
    /// The running backend.
    backend: BackendState,
    /// The files, in the order of [`PageRead::file`].
    files: Vec<DirectFile>,
    /// The page buffers.
    buffers: PageBuffers,
    /// Buffers neither in flight nor held by the caller.
    free: Vec<u32>,
    /// The tag of the read using each buffer.
    tags: Vec<u64>,
    /// Reads submitted and not collected.
    in_flight: usize,
    /// This reader's identity, carried by its slots.
    id: u64,
}

/// The two backends.
enum BackendState {
    /// See [`PreadPool`].
    Pread(PreadPool),
    /// See [`UringRing`].
    Uring(UringRing),
}

impl PageReader {
    /// Starts a reader with room for `queue_depth` pages between submission and release.
    ///
    /// # Errors
    /// [`DirectIoError::BadConfig`] on empty settings, and a failure to set up the backend. A
    /// failing registration of buffers usually means `RLIMIT_MEMLOCK` is below `queue_depth` pages.
    pub fn new(
        (files, queue_depth, backend): (Vec<DirectFile>, usize, Backend),
    ) -> Result<Self, DirectIoError> {
        /// Identities of readers.
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        if files.is_empty() {
            return Err(DirectIoError::BadConfig("no files"));
        }

        if queue_depth == 0 {
            return Err(DirectIoError::BadConfig("a queue depth of zero"));
        }

        let buffers = PageBuffers::new(queue_depth)?;
        let fds: Vec<RawFd> = files.iter().map(|file| file.file.as_raw_fd()).collect();
        let backend = match backend {
            Backend::Pread {
                threads,
                cpus,
                spin,
            } => {
                if threads == 0 {
                    return Err(DirectIoError::BadConfig("a pool of zero threads"));
                }

                BackendState::Pread(PreadPool::new(PreadSetup {
                    fds,
                    buffers: &buffers,
                    threads,
                    cpus,
                    spin,
                })?)
            }
            Backend::Uring(mode) => BackendState::Uring(UringRing::new((&fds, &buffers), mode)?),
        };
        Ok(Self {
            backend,
            files,
            free: (0..queue_depth as u32).rev().collect(),
            tags: vec![0; queue_depth],
            buffers,
            in_flight: 0,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        })
    }

    /// The number of page buffers.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.tags.len()
    }

    /// Reads submitted and not yet collected.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.in_flight
    }

    /// Complete pages of a file, or `None` if the reader has no such file.
    #[must_use]
    pub fn file_pages(&self, file: u32) -> Option<u64> {
        self.files.get(file as usize).map(DirectFile::pages)
    }

    /// Submits as many reads as there are free buffers, in order, and returns how many.
    ///
    /// # Errors
    /// [`DirectIoError::OutOfRange`] before anything is submitted, or a failure of the kernel call.
    pub fn submit(&mut self, reads: &[PageRead]) -> Result<usize, DirectIoError> {
        for read in reads {
            let pages = self.file_pages(read.file).unwrap_or(0);
            if read.page >= pages {
                return Err(DirectIoError::OutOfRange {
                    file: read.file,
                    page: read.page,
                    pages,
                });
            }
        }

        let accepted = reads.len().min(self.free.len());
        let (accepted_reads, _) = reads.split_at(accepted);
        let start = self.free.len() - accepted;
        let slots = &self.free[start..];
        for (read, slot) in accepted_reads.iter().zip(slots) {
            self.tags[*slot as usize] = read.tag;
        }

        match &mut self.backend {
            BackendState::Pread(pool) => pool.submit((accepted_reads, slots)),
            BackendState::Uring(ring) => ring.submit((accepted_reads, slots, &self.buffers))?,
        }

        self.free.truncate(start);
        self.in_flight += accepted;
        Ok(accepted)
    }

    /// Collects finished reads without blocking, and returns how many were appended to `out`.
    ///
    /// # Errors
    /// A failure of the kernel call that flushes deferred completions.
    pub fn poll(&mut self, out: &mut Vec<Completion>) -> Result<usize, DirectIoError> {
        let Self {
            backend,
            tags,
            in_flight,
            id,
            ..
        } = self;
        let mut sink = Sink {
            out,
            tags,
            owner: *id,
            count: 0,
        };
        match backend {
            BackendState::Pread(pool) => pool.collect(&mut sink),
            BackendState::Uring(ring) => ring.collect(&mut sink)?,
        }

        let count = sink.count;
        *in_flight -= count;
        Ok(count)
    }

    /// Collects at least `wait.min` reads, capped by what is in flight: spins, then blocks.
    /// Returns how many were appended.
    ///
    /// # Errors
    /// A failure of a kernel call.
    pub fn wait(&mut self, wait: WaitFor<'_>) -> Result<usize, DirectIoError> {
        let WaitFor { out, min, spin } = wait;
        let target = min.min(self.in_flight);
        let mut total = self.poll(out)?;
        if total >= target {
            return Ok(total);
        }

        let start = Instant::now();
        while !spin.is_zero() && start.elapsed() < spin {
            for _ in 0..POLLS_PER_CLOCK_CHECK {
                total += self.poll(out)?;
                if total >= target {
                    return Ok(total);
                }

                std::hint::spin_loop();
            }
        }

        while total < target {
            let remaining = target - total;
            match &self.backend {
                BackendState::Pread(pool) => pool.block_for_completion(),
                BackendState::Uring(ring) => ring.block_for((remaining, self.in_flight))?,
            }

            total += self.poll(out)?;
        }

        Ok(total)
    }

    /// The page of a finished read.
    ///
    /// # Panics
    /// If the slot belongs to another reader.
    #[must_use]
    pub fn page(&self, slot: &BufferSlot) -> &[u8; PAGE_SIZE] {
        assert_eq!(slot.owner, self.id, "a buffer slot of another reader");
        // SAFETY: a `BufferSlot` exists only between the completion of a read into this buffer and
        // its release, which takes the slot by value, so nothing writes to the page meanwhile. The
        // page is in bounds because this reader, checked above, made the slot.
        unsafe { &*self.buffers.page(slot.index).cast::<[u8; PAGE_SIZE]>() }
    }

    /// Gives a buffer back.
    ///
    /// # Panics
    /// If the slot belongs to another reader.
    #[allow(
        clippy::needless_pass_by_value,
        reason = "taking the slot ends the caller's access to the page"
    )]
    pub fn release(&mut self, slot: BufferSlot) {
        let BufferSlot { owner, index } = slot;
        assert_eq!(owner, self.id, "a buffer slot of another reader");
        self.free.push(index);
    }
}

impl Drop for PageReader {
    fn drop(&mut self) {
        let mut sink_out = Vec::with_capacity(self.in_flight);
        let drained = match &self.backend {
            BackendState::Pread(_) => true,
            BackendState::Uring(ring) => ring.quiesce(self.in_flight),
        };
        if !drained {
            // The kernel may still write to these pages, so they must never return to the allocator.
            self.buffers.leak();
        }

        drop(self.poll(&mut sink_out));
    }
}

/// Where a backend delivers completions.
struct Sink<'a> {
    /// The caller's vector.
    out: &'a mut Vec<Completion>,
    /// The tag of each buffer.
    tags: &'a [u64],
    /// The owner to mark slots with.
    owner: u64,
    /// Completions delivered in this call.
    count: usize,
}

impl Sink<'_> {
    /// Delivers one completion from a buffer index and a `read` result or negative `errno`.
    fn deliver(&mut self, (index, result): (u32, i32)) {
        let status = match result {
            4096 => ReadStatus::Complete,
            0.. => ReadStatus::Short(result.cast_unsigned()),
            _ => ReadStatus::Failed(-result),
        };
        self.out.push(Completion {
            tag: self.tags[index as usize],
            status,
            slot: BufferSlot {
                owner: self.owner,
                index,
            },
        });
        self.count += 1;
    }
}

/// Page-aligned memory for a reader's buffers.
struct PageBuffers {
    /// The first page.
    start: *mut u8,
    /// Pages allocated.
    pages: usize,
    /// True if the memory must not be returned because the kernel may still write to it.
    leaked: bool,
}

// SAFETY: this is plain memory. Each page is accessed by one party at a time, under the protocol of
// `PageReader`: by the backend from submission to completion, by the caller after that.
unsafe impl Send for PageBuffers {}

impl PageBuffers {
    /// The layout of a number of pages.
    fn layout(pages: usize) -> Result<std::alloc::Layout, DirectIoError> {
        std::alloc::Layout::from_size_align(pages * PAGE_SIZE, PAGE_SIZE)
            .map_err(|_| DirectIoError::BadConfig("too many pages"))
    }

    /// Allocates zeroed pages.
    fn new(pages: usize) -> Result<Self, DirectIoError> {
        let layout = Self::layout(pages)?;
        // SAFETY: the layout's size is not zero, because `new` of the reader refuses zero pages.
        let start = unsafe { std::alloc::alloc_zeroed(layout) };
        if start.is_null() {
            std::alloc::handle_alloc_error(layout);
        }

        Ok(Self {
            start,
            pages,
            leaked: false,
        })
    }

    /// The address of one page, inside this allocation for any index below `pages`.
    fn page(&self, index: u32) -> *mut u8 {
        self.start.wrapping_add(index as usize * PAGE_SIZE)
    }

    /// Keeps the memory from being freed.
    fn leak(&mut self) {
        self.leaked = true;
    }
}

impl Drop for PageBuffers {
    fn drop(&mut self) {
        if self.leaked {
            return;
        }

        if let Ok(layout) = Self::layout(self.pages) {
            // SAFETY: `start` came from `alloc_zeroed` with this same layout.
            unsafe { std::alloc::dealloc(self.start, layout) };
        }
    }
}

/// A word futex wait, with `expected` compared by the kernel.
fn futex_wait((word, expected): (&AtomicU32, u32)) {
    // SAFETY: the word outlives the call, and the kernel only reads it. A null timeout waits until a
    // wake, a signal or a value mismatch, all of which the callers' loops handle.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            expected,
            std::ptr::null::<libc::timespec>(),
        )
    };
}

/// Wakes up to `count` waiters of a word.
fn futex_wake((word, count): (&AtomicU32, u32)) {
    // SAFETY: the word outlives the call. A wake uses its address only as a key.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
            count,
        )
    };
}

/// A bounded multi-producer multi-consumer queue of buffer indexes (Vyukov's design).
struct SlotQueue {
    /// For each cell, its sequence number and its value.
    cells: Vec<(AtomicU64, AtomicU32)>,
    /// `cells.len() - 1`.
    mask: u64,
    /// The next position to write.
    head: AtomicU64,
    /// The next position to read.
    tail: AtomicU64,
}

impl SlotQueue {
    /// A queue for at least `capacity` values.
    fn new(capacity: usize) -> Self {
        let size = capacity.next_power_of_two().max(2);
        Self {
            cells: (0..size as u64)
                .map(|sequence| (AtomicU64::new(sequence), AtomicU32::new(0)))
                .collect(),
            mask: size as u64 - 1,
            head: AtomicU64::new(0),
            tail: AtomicU64::new(0),
        }
    }

    /// Adds a value. Buffers limit what is in flight to the capacity, so this always finds room,
    /// waiting at most for a consumer that is between its claim and its release of a cell.
    fn push(&self, value: u32) {
        let position = self.head.fetch_add(1, Ordering::Relaxed);
        let cell = &self.cells[(position & self.mask) as usize];
        while cell.0.load(Ordering::Acquire) != position {
            std::hint::spin_loop();
        }

        cell.1.store(value, Ordering::Relaxed);
        cell.0.store(position + 1, Ordering::Release);
    }

    /// Takes a value, if one is ready.
    fn pop(&self) -> Option<u32> {
        let mut position = self.tail.load(Ordering::Relaxed);
        loop {
            let cell = &self.cells[(position & self.mask) as usize];
            let sequence = cell.0.load(Ordering::Acquire);
            match sequence.cmp(&(position + 1)) {
                std::cmp::Ordering::Equal => {
                    match self.tail.compare_exchange_weak(
                        position,
                        position + 1,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => {
                            let value = cell.1.load(Ordering::Relaxed);
                            cell.0.store(position + self.mask + 1, Ordering::Release);
                            return Some(value);
                        }
                        Err(actual) => position = actual,
                    }
                }
                std::cmp::Ordering::Less => return None,
                std::cmp::Ordering::Greater => position = self.tail.load(Ordering::Relaxed),
            }
        }
    }
}

/// What a `pread` pool needs to start.
struct PreadSetup<'a> {
    /// The open files.
    fds: Vec<RawFd>,
    /// The page buffers.
    buffers: &'a PageBuffers,
    /// Threads to start.
    threads: usize,
    /// CPUs they are confined to.
    cpus: Vec<usize>,
    /// Their idle spin.
    spin: Duration,
}

/// The state shared with `pread` threads.
struct PreadShared {
    /// Buffers with a read to do.
    tasks: SlotQueue,
    /// Buffers with a finished read.
    finished: SlotQueue,
    /// The file and page of each buffer.
    targets: Vec<(AtomicU32, AtomicU64)>,
    /// The result of the read of each buffer.
    results: Vec<AtomicI32>,
    /// The files.
    fds: Vec<RawFd>,
    /// The first page buffer, as an address.
    base: usize,
    /// Futex word bumped when tasks are added.
    task_generation: AtomicU32,
    /// Threads asleep or on their way there.
    sleepers: AtomicU32,
    /// Futex word bumped when a read finishes.
    finish_generation: AtomicU32,
    /// True while the collector is asleep or on its way there.
    collector_asleep: AtomicU32,
    /// Threads should exit.
    shutdown: AtomicBool,
    /// How long a thread spins before it sleeps.
    spin: Duration,
}

/// A pool of threads that block in `pread`.
struct PreadPool {
    /// State shared with the threads.
    shared: Arc<PreadShared>,
    /// The threads.
    handles: Vec<JoinHandle<()>>,
}

impl PreadPool {
    /// Starts the threads.
    fn new(setup: PreadSetup<'_>) -> Result<Self, DirectIoError> {
        let PreadSetup {
            fds,
            buffers,
            threads,
            cpus,
            spin,
        } = setup;
        let slots = buffers.pages;
        let shared = Arc::new(PreadShared {
            tasks: SlotQueue::new(slots),
            finished: SlotQueue::new(slots),
            targets: (0..slots)
                .map(|_| (AtomicU32::new(0), AtomicU64::new(0)))
                .collect(),
            results: (0..slots).map(|_| AtomicI32::new(0)).collect(),
            fds,
            base: buffers.start as usize,
            task_generation: AtomicU32::new(0),
            sleepers: AtomicU32::new(0),
            finish_generation: AtomicU32::new(0),
            collector_asleep: AtomicU32::new(0),
            shutdown: AtomicBool::new(false),
            spin,
        });
        let mut pool = Self {
            shared,
            handles: Vec::with_capacity(threads),
        };
        for thread in 0..threads {
            let shared = Arc::clone(&pool.shared);
            let allowed = cpus.clone();
            let handle = std::thread::Builder::new()
                .name(format!("gravel-pread-{thread}"))
                .spawn(move || {
                    confine_to(&allowed);
                    pread_worker(&shared);
                })
                .map_err(|source| DirectIoError::Io {
                    what: "start a pread thread".to_owned(),
                    source,
                })?;
            pool.handles.push(handle);
        }

        Ok(pool)
    }

    /// Hands reads to the threads.
    fn submit(&self, (reads, slots): (&[PageRead], &[u32])) {
        let shared = &*self.shared;
        for (read, slot) in reads.iter().zip(slots) {
            let target = &shared.targets[*slot as usize];
            target.0.store(read.file, Ordering::Relaxed);
            target.1.store(read.page, Ordering::Relaxed);
            shared.tasks.push(*slot);
        }

        shared.task_generation.fetch_add(1, Ordering::SeqCst);
        let sleeping = shared.sleepers.load(Ordering::SeqCst);
        if sleeping != 0 {
            let wanted = u32::try_from(reads.len()).unwrap_or(u32::MAX).min(sleeping);
            futex_wake((&shared.task_generation, wanted));
        }
    }

    /// Delivers finished reads.
    fn collect(&self, sink: &mut Sink<'_>) {
        while let Some(slot) = self.shared.finished.pop() {
            let result = self.shared.results[slot as usize].load(Ordering::Acquire);
            sink.deliver((slot, result));
        }
    }

    /// Sleeps until a read finishes after this call began, or one already has.
    fn block_for_completion(&self) {
        let shared = &*self.shared;
        let generation = shared.finish_generation.load(Ordering::SeqCst);
        shared.collector_asleep.store(1, Ordering::SeqCst);
        let head = shared.finished.tail.load(Ordering::SeqCst);
        let cell = &shared.finished.cells[(head & shared.finished.mask) as usize];
        if cell.0.load(Ordering::SeqCst) != head + 1 {
            futex_wait((&shared.finish_generation, generation));
        }

        shared.collector_asleep.store(0, Ordering::SeqCst);
    }
}

impl Drop for PreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.task_generation.fetch_add(1, Ordering::SeqCst);
        futex_wake((&self.shared.task_generation, u32::MAX >> 1));
        for handle in self.handles.drain(..) {
            drop(handle.join());
        }
    }
}

/// Confines the calling thread to a set of CPUs. An impossible set leaves it unconfined.
fn confine_to(cpus: &[usize]) {
    if cpus.is_empty() {
        return;
    }

    // SAFETY: an all-zero `cpu_set_t` is a valid empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for cpu in cpus {
        // SAFETY: `CPU_SET` checks the index against the size of the set and writes inside it.
        unsafe { libc::CPU_SET(*cpu, &mut set) };
    }

    // SAFETY: the pointer and size describe the local set, and pid 0 is the calling thread.
    unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &raw const set) };
}

/// The body of a `pread` thread. It drains every task before it exits, so a reader's drop
/// finishes all reads in flight before their buffers go away.
fn pread_worker(shared: &PreadShared) {
    loop {
        if let Some(slot) = shared.tasks.pop() {
            run_read(shared, slot);
            continue;
        }

        if shared.shutdown.load(Ordering::SeqCst) {
            return;
        }

        let begin = Instant::now();
        let mut found = false;
        while !found && begin.elapsed() < shared.spin {
            std::hint::spin_loop();
            found = task_ready(&shared.tasks);
        }

        if found {
            continue;
        }

        let generation = shared.task_generation.load(Ordering::SeqCst);
        shared.sleepers.fetch_add(1, Ordering::SeqCst);
        if !task_ready(&shared.tasks) && !shared.shutdown.load(Ordering::SeqCst) {
            futex_wait((&shared.task_generation, generation));
        }

        shared.sleepers.fetch_sub(1, Ordering::SeqCst);
    }
}

/// True if the next cell of the queue holds a value.
fn task_ready(queue: &SlotQueue) -> bool {
    let position = queue.tail.load(Ordering::SeqCst);
    let cell = &queue.cells[(position & queue.mask) as usize];
    cell.0.load(Ordering::SeqCst) == position + 1
}

/// Performs one read and reports it.
fn run_read(shared: &PreadShared, slot: u32) {
    let target = &shared.targets[slot as usize];
    let fd = shared.fds[target.0.load(Ordering::Relaxed) as usize];
    let offset = target.1.load(Ordering::Relaxed) * PAGE_BYTES;
    let buffer = (shared.base + slot as usize * PAGE_SIZE) as *mut libc::c_void;
    let result = loop {
        // SAFETY: the buffer is one page of memory that the reader keeps alive until this thread
        // has been joined, and this slot's page belongs to this read alone until it is reported.
        let count = unsafe { libc::pread(fd, buffer, PAGE_SIZE, offset.cast_signed()) };
        if count >= 0 {
            break i32::try_from(count).unwrap_or(i32::MAX);
        }

        let error = std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EIO);
        if error != libc::EINTR {
            break -error;
        }
    };
    shared.results[slot as usize].store(result, Ordering::Release);
    shared.finished.push(slot);
    shared.finish_generation.fetch_add(1, Ordering::SeqCst);
    if shared.collector_asleep.load(Ordering::SeqCst) != 0 {
        futex_wake((&shared.finish_generation, 1));
    }
}

/// `io_uring_setup` flag: submit all entries even if one fails.
const SETUP_SUBMIT_ALL: u32 = 1 << 7;
/// `io_uring_setup` flag: start disabled, so that the first submitting thread becomes the issuer.
const SETUP_R_DISABLED: u32 = 1 << 6;
/// `io_uring_setup` flag: only one thread submits.
const SETUP_SINGLE_ISSUER: u32 = 1 << 12;
/// `io_uring_setup` flag: post completions only when the issuer enters the kernel to ask.
const SETUP_DEFER_TASKRUN: u32 = 1 << 13;
/// `io_uring_setup` flag: raise `SQ_FLAG_TASKRUN` when completions wait to be posted.
const SETUP_TASKRUN_FLAG: u32 = 1 << 9;
/// `io_uring_enter` flag: wait for completions.
const ENTER_GETEVENTS: u32 = 1;
/// `io_uring_register` opcode: register buffers.
const REGISTER_BUFFERS: u32 = 0;
/// `io_uring_register` opcode: register files.
const REGISTER_FILES: u32 = 2;
/// `io_uring_register` opcode: enable a disabled ring.
const REGISTER_ENABLE_RINGS: u32 = 12;
/// The `mmap` offset of the submission ring.
const OFF_SQ_RING: libc::off_t = 0;
/// The `mmap` offset of the completion ring.
const OFF_CQ_RING: libc::off_t = 0x800_0000;
/// The `mmap` offset of the submission entries.
const OFF_SQES: libc::off_t = 0x1000_0000;
/// `io_uring_params.features`: both rings share one mapping.
const FEAT_SINGLE_MMAP: u32 = 1;
/// The opcode of a read into a registered buffer.
const OP_READ_FIXED: u8 = 4;
/// The entry's `fd` is an index into the registered files.
const SQE_FIXED_FILE: u8 = 1;
/// A flag in the submission ring: task work waits for the kernel to be entered.
const SQ_FLAG_TASKRUN: u32 = 1 << 2;

/// `struct io_sqring_offsets`.
#[repr(C)]
#[derive(Default)]
struct SqOffsets {
    /// Offset of the head.
    head: u32,
    /// Offset of the tail.
    tail: u32,
    /// Offset of the mask.
    ring_mask: u32,
    /// Offset of the entry count.
    ring_entries: u32,
    /// Offset of the flags.
    flags: u32,
    /// Offset of the dropped count.
    dropped: u32,
    /// Offset of the index array.
    array: u32,
    /// Reserved.
    resv1: u32,
    /// Unused here.
    user_addr: u64,
}

/// `struct io_cqring_offsets`.
#[repr(C)]
#[derive(Default)]
struct CqOffsets {
    /// Offset of the head.
    head: u32,
    /// Offset of the tail.
    tail: u32,
    /// Offset of the mask.
    ring_mask: u32,
    /// Offset of the entry count.
    ring_entries: u32,
    /// Offset of the overflow count.
    overflow: u32,
    /// Offset of the entries.
    cqes: u32,
    /// Offset of the flags.
    flags: u32,
    /// Reserved.
    resv1: u32,
    /// Unused here.
    user_addr: u64,
}

/// `struct io_uring_params`.
#[repr(C)]
#[derive(Default)]
struct Params {
    /// Submission entries, filled in by the kernel.
    sq_entries: u32,
    /// Completion entries, filled in by the kernel.
    cq_entries: u32,
    /// Setup flags.
    flags: u32,
    /// Unused here.
    sq_thread_cpu: u32,
    /// Unused here.
    sq_thread_idle: u32,
    /// Filled in by the kernel.
    features: u32,
    /// Unused here.
    wq_fd: u32,
    /// Reserved.
    resv: [u32; 3],
    /// Filled in by the kernel.
    sq_off: SqOffsets,
    /// Filled in by the kernel.
    cq_off: CqOffsets,
}

/// `struct io_uring_sqe`, for the fields a fixed read uses.
#[repr(C)]
struct Sqe {
    /// The operation.
    opcode: u8,
    /// `SQE_*` flags.
    flags: u8,
    /// I/O priority.
    ioprio: u16,
    /// The index of the registered file.
    fd: i32,
    /// The file offset.
    off: u64,
    /// The target address, inside the registered buffer.
    addr: u64,
    /// The bytes to read.
    len: u32,
    /// Read flags.
    rw_flags: u32,
    /// Returned in the completion.
    user_data: u64,
    /// The index of the registered buffer.
    buf_index: u16,
    /// Unused here.
    personality: u16,
    /// Unused here.
    splice_fd_in: i32,
    /// Unused here.
    pad: [u64; 2],
}

/// `struct io_uring_cqe`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Cqe {
    /// The submission's value.
    user_data: u64,
    /// The result or a negative `errno`.
    res: i32,
    /// Completion flags.
    flags: u32,
}

/// An `mmap` of the ring, unmapped on drop.
struct Mapping {
    /// The start.
    start: *mut u8,
    /// The size.
    size: usize,
}

impl Mapping {
    /// Maps a part of the ring file.
    fn new((fd, size, offset): (RawFd, usize, libc::off_t)) -> Result<Self, DirectIoError> {
        // SAFETY: a new mapping with no fixed address disturbs nothing, and the sizes and offsets
        // are those the kernel gave for this ring.
        let start = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                fd,
                offset,
            )
        };
        if start == libc::MAP_FAILED {
            return Err(last_error("mapping the io_uring"));
        }

        Ok(Self {
            start: start.cast(),
            size,
        })
    }

    /// An atomic word at a kernel-given offset, valid while this mapping lives.
    fn word(&self, offset: u32) -> *const AtomicU32 {
        self.start.wrapping_add(offset as usize).cast_const().cast()
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: this is the mapping made in `new`, and no reference into it outlives the ring.
        unsafe { libc::munmap(self.start.cast(), self.size) };
    }
}

/// Reads a ring word.
fn load_word((word, order): (*const AtomicU32, Ordering)) -> u32 {
    // SAFETY: ring words live in a mapping that the ring keeps while it uses them, are aligned by
    // the kernel, and are only accessed atomically by the user side.
    unsafe { &*word }.load(order)
}

/// Writes a ring word.
fn store_word((word, value): (*const AtomicU32, u32)) {
    // SAFETY: as in `load_word`.
    unsafe { &*word }.store(value, Ordering::Release);
}

/// An `io_uring` with one registered buffer area and the reader's files registered.
struct UringRing {
    /// The ring's file descriptor.
    fd: RawFd,
    /// The submission ring, kept for its mapping.
    _sq: Mapping,
    /// The completion ring when it is mapped separately, kept for its mapping.
    _cq: Option<Mapping>,
    /// The submission entries.
    sqes: Mapping,
    /// Submission tail.
    sq_tail: *const AtomicU32,
    /// Submission flags.
    sq_flags: *const AtomicU32,
    /// Submission mask.
    sq_mask: u32,
    /// Completion head.
    cq_head: *const AtomicU32,
    /// Completion tail.
    cq_tail: *const AtomicU32,
    /// Completion mask.
    cq_mask: u32,
    /// The first completion entry.
    cqes: *const Cqe,
    /// The mode.
    mode: UringMode,
    /// True while the ring waits to be enabled by its first submission.
    disabled: bool,
}

// SAFETY: the raw pointers refer to mappings owned by this value. A ring in `DeferTaskrun` mode
// binds to the thread of its first submission; before that it can move freely, and after that a
// call from another thread fails with `EEXIST` instead of misbehaving.
unsafe impl Send for UringRing {}

impl UringRing {
    /// Creates the ring, registers the files and buffers, and maps the queues.
    fn new(
        (fds, buffers): (&[RawFd], &PageBuffers),
        mode: UringMode,
    ) -> Result<Self, DirectIoError> {
        let entries = buffers.pages.next_power_of_two() as u32;
        let mut params = Params {
            flags: match mode {
                UringMode::Interrupt => SETUP_SUBMIT_ALL,
                UringMode::DeferTaskrun => {
                    SETUP_SUBMIT_ALL
                        | SETUP_SINGLE_ISSUER
                        | SETUP_DEFER_TASKRUN
                        | SETUP_TASKRUN_FLAG
                        | SETUP_R_DISABLED
                }
            },
            ..Params::default()
        };
        // SAFETY: `params` is a valid `struct io_uring_params` that the kernel reads and fills.
        let fd = unsafe { libc::syscall(libc::SYS_io_uring_setup, entries, &raw mut params) };
        if fd < 0 {
            return Err(last_error("io_uring_setup"));
        }

        let fd = fd as RawFd;
        let closer = FdGuard(fd);
        let sq_size = params.sq_off.array as usize + params.sq_entries as usize * size_of::<u32>();
        let cq_size = params.cq_off.cqes as usize + params.cq_entries as usize * size_of::<Cqe>();
        let single = params.features & FEAT_SINGLE_MMAP != 0;
        let sq_map_size = if single {
            sq_size.max(cq_size)
        } else {
            sq_size
        };
        let sq = Mapping::new((fd, sq_map_size, OFF_SQ_RING))?;
        let cq = if single {
            None
        } else {
            Some(Mapping::new((fd, cq_size, OFF_CQ_RING))?)
        };
        let sqes = Mapping::new((fd, params.sq_entries as usize * size_of::<Sqe>(), OFF_SQES))?;
        let cq_map = cq.as_ref().unwrap_or(&sq);
        let sq_mask = load_word((sq.word(params.sq_off.ring_mask), Ordering::Relaxed));
        let cq_mask = load_word((cq_map.word(params.cq_off.ring_mask), Ordering::Relaxed));
        let array = sq.word(params.sq_off.array);
        for index in 0..params.sq_entries {
            store_word((array.wrapping_add(index as usize), index));
        }

        let cqes: *const Cqe = cq_map
            .start
            .wrapping_add(params.cq_off.cqes as usize)
            .cast_const()
            .cast();
        let (cq_head, cq_tail) = (
            cq_map.word(params.cq_off.head),
            cq_map.word(params.cq_off.tail),
        );
        let iovec = libc::iovec {
            iov_base: buffers.start.cast(),
            iov_len: buffers.pages * PAGE_SIZE,
        };
        // SAFETY: the kernel reads one `iovec` and pins the memory; the reader keeps the memory
        // alive for as long as reads can target it, see `quiesce`.
        let registered = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                fd,
                REGISTER_BUFFERS,
                &raw const iovec,
                1,
            )
        };
        if registered < 0 {
            return Err(last_error(&format!(
                "registering {} KiB of buffers (check RLIMIT_MEMLOCK)",
                buffers.pages * PAGE_SIZE / 1024
            )));
        }

        // SAFETY: the kernel reads `fds.len()` descriptors from this slice.
        let registered = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                fd,
                REGISTER_FILES,
                fds.as_ptr(),
                fds.len(),
            )
        };
        if registered < 0 {
            return Err(last_error("registering files with io_uring"));
        }

        std::mem::forget(closer);
        Ok(Self {
            fd,
            sq_tail: sq.word(params.sq_off.tail),
            sq_flags: sq.word(params.sq_off.flags),
            sq_mask,
            cq_head,
            cq_tail,
            cq_mask,
            cqes,
            _sq: sq,
            _cq: cq,
            sqes,
            mode,
            disabled: mode == UringMode::DeferTaskrun,
        })
    }

    /// Calls `io_uring_enter`, retrying when interrupted.
    fn enter(&self, (submit, wait, flags): (u32, u32, u32)) -> Result<u32, DirectIoError> {
        loop {
            // SAFETY: the kernel reads the ring this value owns; there is no signal mask argument.
            let result = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_enter,
                    self.fd,
                    submit,
                    wait,
                    flags,
                    std::ptr::null::<libc::sigset_t>(),
                    0usize,
                )
            };
            if result >= 0 {
                return Ok(result as u32);
            }

            let error = std::io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::EINTR) {
                return Err(DirectIoError::Io {
                    what: "io_uring_enter".to_owned(),
                    source: error,
                });
            }
        }
    }

    /// Queues reads and tells the kernel about them.
    fn submit(
        &mut self,
        (reads, slots, buffers): (&[PageRead], &[u32], &PageBuffers),
    ) -> Result<(), DirectIoError> {
        if self.disabled {
            // SAFETY: this ring was created disabled, and nothing is passed but the opcode.
            let enabled = unsafe {
                libc::syscall(
                    libc::SYS_io_uring_register,
                    self.fd,
                    REGISTER_ENABLE_RINGS,
                    std::ptr::null::<libc::c_void>(),
                    0,
                )
            };
            if enabled < 0 {
                return Err(last_error("enabling the io_uring"));
            }

            self.disabled = false;
        }

        if reads.is_empty() {
            return Ok(());
        }

        let mut tail = load_word((self.sq_tail, Ordering::Relaxed));
        let base: *mut Sqe = self.sqes.start.cast();
        for (read, slot) in reads.iter().zip(slots) {
            let entry = Sqe {
                opcode: OP_READ_FIXED,
                flags: SQE_FIXED_FILE,
                ioprio: 0,
                fd: read.file.cast_signed(),
                off: read.page * PAGE_BYTES,
                addr: buffers.page(*slot) as u64,
                len: PAGE_SIZE as u32,
                rw_flags: 0,
                user_data: u64::from(*slot),
                buf_index: 0,
                personality: 0,
                splice_fd_in: 0,
                pad: [0; 2],
            };
            let target = base.wrapping_add((tail & self.sq_mask) as usize);
            // SAFETY: the mask keeps the index inside the entries, and the reader's buffer count
            // bounds what is in flight to at most the ring's size, so the kernel has consumed this
            // entry. `SUBMIT_ALL` makes `enter` take all of them in one call below.
            unsafe { target.write(entry) };
            tail = tail.wrapping_add(1);
        }

        store_word((self.sq_tail, tail));
        let mut remaining = reads.len() as u32;
        while remaining > 0 {
            let flags = match self.mode {
                UringMode::Interrupt => 0,
                UringMode::DeferTaskrun => ENTER_GETEVENTS,
            };
            remaining -= self.enter((remaining, 0, flags))?;
        }

        Ok(())
    }

    /// Delivers finished reads.
    fn collect(&self, sink: &mut Sink<'_>) -> Result<(), DirectIoError> {
        if self.mode == UringMode::DeferTaskrun
            && !self.disabled
            && load_word((self.sq_flags, Ordering::Acquire)) & SQ_FLAG_TASKRUN != 0
        {
            self.enter((0, 0, ENTER_GETEVENTS))?;
        }

        let mut head = load_word((self.cq_head, Ordering::Relaxed));
        let tail = load_word((self.cq_tail, Ordering::Acquire));
        while head != tail {
            let entry = self.cqes.wrapping_add((head & self.cq_mask) as usize);
            // SAFETY: the mask keeps the index inside the completion entries, and the acquire load
            // of the tail makes this entry visible.
            let cqe = unsafe { entry.read() };
            sink.deliver((cqe.user_data as u32, cqe.res));
            head = head.wrapping_add(1);
        }

        store_word((self.cq_head, head));
        Ok(())
    }

    /// Blocks until enough completions are available, given the caller's remaining count and what
    /// is in flight.
    fn block_for(&self, (remaining, in_flight): (usize, usize)) -> Result<(), DirectIoError> {
        let wanted = remaining.min(in_flight) as u32;
        self.enter((0, wanted, ENTER_GETEVENTS))?;
        Ok(())
    }

    /// Waits until the kernel has finished every read in flight. Returns false if that fails.
    fn quiesce(&self, in_flight: usize) -> bool {
        let wanted = in_flight as u32;
        if wanted == 0 {
            return true;
        }

        self.enter((0, wanted, ENTER_GETEVENTS)).is_ok()
    }
}

impl Drop for UringRing {
    fn drop(&mut self) {
        // SAFETY: this value owns the descriptor, and closes it once.
        unsafe { libc::close(self.fd) };
    }
}

/// Closes a descriptor unless it is forgotten.
struct FdGuard(RawFd);

impl Drop for FdGuard {
    fn drop(&mut self) {
        // SAFETY: the guard owns the descriptor until it is forgotten.
        unsafe { libc::close(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Backend, Completion, DirectFile, DirectIoError, PAGE_SIZE, PageRead, PageReader,
        ReadStatus, SlotQueue, SysBlock, UringMode, WaitFor, ensure_not_rotational, mount_source,
    };
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    /// A directory under the workspace's `target`, which is on a real disk unlike `/tmp` here.
    fn test_dir(name: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/direct-io-test")
            .join(format!("{name}-{}", std::process::id()));
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A file of numbered pages, each filled with its number.
    fn numbered_file(dir: &Path, pages: u32) -> PathBuf {
        let path = dir.join("pages.bin");
        let mut file = std::fs::File::create(&path).unwrap();
        for page in 0..pages {
            let mut bytes = vec![0u8; PAGE_SIZE];
            for word in bytes.as_chunks_mut::<4>().0 {
                *word = page.to_le_bytes();
            }

            file.write_all(&bytes).unwrap();
        }

        file.sync_all().unwrap();
        path
    }

    /// The backends under test.
    fn backends() -> [Backend; 4] {
        [
            Backend::Pread {
                threads: 4,
                cpus: Vec::new(),
                spin: Duration::ZERO,
            },
            Backend::Pread {
                threads: 8,
                cpus: Vec::new(),
                spin: Duration::from_micros(50),
            },
            Backend::Uring(UringMode::Interrupt),
            Backend::Uring(UringMode::DeferTaskrun),
        ]
    }

    /// Checks a completion's page against its tag, then releases it.
    fn check_and_release(reader: &mut PageReader, completion: Completion) {
        assert_eq!(completion.status, ReadStatus::Complete);
        let expected = (completion.tag as u32).to_le_bytes();
        let page = reader.page(&completion.slot);
        assert!(page.as_chunks::<4>().0.iter().all(|word| *word == expected));
        reader.release(completion.slot);
    }

    mod page_reader_traits {
        use super::PageReader;

        /// Compiles only if the type can move between threads.
        fn assert_send<T: Send>() {}

        #[test]
        fn a_reader_can_move_to_its_collecting_thread() {
            assert_send::<PageReader>();
        }
    }

    mod rotational_refusal {
        use super::{DirectFile, DirectIoError, Path, SysBlock, ensure_not_rotational, test_dir};
        use std::os::unix::fs::symlink;

        /// A fake `/sys`: an SSD with a partition, a rotational disk with a partition, and a
        /// device-mapper device on top of each.
        fn fake_sys(root: &Path) {
            let disks = [
                ("nvme0n1", "0", "259:0"),
                ("sda", "1", "8:0"),
                ("dm-0", "0", "253:0"),
                ("dm-1", "0", "253:1"),
            ];
            let links = root.join("dev/block");
            std::fs::create_dir_all(&links).unwrap();
            for (name, flag, numbers) in disks {
                let disk = root.join("devices").join(name);
                std::fs::create_dir_all(disk.join("queue")).unwrap();
                std::fs::write(disk.join("queue/rotational"), format!("{flag}\n")).unwrap();
                symlink(&disk, links.join(numbers)).unwrap();
            }

            for (disk, part, numbers) in [("nvme0n1", "nvme0n1p2", "259:2"), ("sda", "sda1", "8:1")]
            {
                let partition = root.join("devices").join(disk).join(part);
                std::fs::create_dir_all(&partition).unwrap();
                std::fs::write(partition.join("partition"), "1\n").unwrap();
                symlink(&partition, links.join(numbers)).unwrap();
            }

            for (upper, lower) in [("dm-0", "nvme0n1"), ("dm-1", "sda")] {
                let slaves = root.join("devices").join(upper).join("slaves");
                std::fs::create_dir_all(&slaves).unwrap();
                symlink(root.join("devices").join(lower), slaves.join(lower)).unwrap();
            }
        }

        #[test]
        fn resolves_partitions_and_stacked_devices_in_a_fake_sysfs() {
            let dir = test_dir("fake-sys");
            fake_sys(&dir);
            let links = dir.join("dev/block");
            let sys = SysBlock { root: &links };
            assert_eq!(sys.rotational_disk((259, 0)).unwrap(), None);
            assert_eq!(sys.rotational_disk((259, 2)).unwrap(), None);
            assert_eq!(sys.rotational_disk((8, 0)).unwrap().as_deref(), Some("sda"));
            assert_eq!(sys.rotational_disk((8, 1)).unwrap().as_deref(), Some("sda"));
            assert_eq!(sys.rotational_disk((253, 0)).unwrap(), None);
            assert_eq!(
                sys.rotational_disk((253, 1)).unwrap().as_deref(),
                Some("sda")
            );
            assert!(sys.rotational_disk((9, 9)).is_err());
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn accepts_a_file_on_the_workspace_disk() {
            let dir = test_dir("workspace-disk");
            let path = dir.join("file");
            std::fs::write(&path, vec![0; 8192]).unwrap();
            assert_eq!(DirectFile::open(&path).unwrap().pages(), 2);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn refuses_tmpfs_as_an_unknown_device() {
            let result = ensure_not_rotational(Path::new("/dev/shm"));
            assert!(matches!(result, Err(DirectIoError::UnknownDevice { .. })));
        }

        #[test]
        #[ignore = "needs this machine's rotational sda, whose partition is sda1"]
        fn refuses_the_real_rotational_disk_through_its_partition() {
            for path in ["/dev/sda", "/dev/sda1"] {
                let result = DirectFile::open(Path::new(path));
                match result {
                    Err(DirectIoError::Rotational { device, .. }) => assert_eq!(device, "sda"),
                    other => panic!("{path} was not refused as rotational: {other:?}"),
                }
            }
        }
    }

    mod mount_source_lookup {
        use super::{Path, mount_source};

        /// Lines in the format of `/proc/self/mountinfo`.
        const MOUNTINFO: &str = "\
41 1 259:2 / / rw,noatime shared:1 - ext4 /dev/nvme0n1p2 rw
50 41 0:42 / /data rw - btrfs /dev/sda1 rw
51 41 0:43 / /data/fast rw - btrfs /dev/nvme0n1p3 rw
52 41 0:44 / /tmp rw - tmpfs tmpfs rw";

        #[test]
        fn picks_the_longest_mount_point() {
            let find = |path: &str| mount_source(MOUNTINFO, Path::new(path));
            assert_eq!(find("/home/x").as_deref(), Some("/dev/nvme0n1p2"));
            assert_eq!(find("/data/x").as_deref(), Some("/dev/sda1"));
            assert_eq!(find("/data/fast/x").as_deref(), Some("/dev/nvme0n1p3"));
            assert_eq!(find("/tmp/x").as_deref(), Some("tmpfs"));
        }

        #[test]
        fn does_not_confuse_a_name_prefix_with_a_directory() {
            let found = mount_source(MOUNTINFO, Path::new("/database/x"));
            assert_eq!(found.as_deref(), Some("/dev/nvme0n1p2"));
        }
    }

    mod slot_queue {
        use super::SlotQueue;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        #[test]
        fn hands_each_value_to_one_consumer_under_contention() {
            let queue = Arc::new(SlotQueue::new(64));
            let sum = Arc::new(AtomicU64::new(0));
            let taken = Arc::new(AtomicU64::new(0));
            let total = 400_000u64;
            std::thread::scope(|scope| {
                for _ in 0..3 {
                    let (queue, sum, taken) = (&queue, &sum, &taken);
                    scope.spawn(move || {
                        while taken.load(Ordering::Relaxed) < total {
                            if let Some(value) = queue.pop() {
                                sum.fetch_add(u64::from(value), Ordering::Relaxed);
                                taken.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    });
                }

                for producer in 0..2u32 {
                    let (queue, taken) = (&queue, &taken);
                    scope.spawn(move || {
                        for value in 0..(total / 2) as u32 {
                            while u64::from(value) * 2 > taken.load(Ordering::Relaxed) + 32 {
                                std::hint::spin_loop();
                            }

                            queue.push(value + producer);
                        }
                    });
                }
            });
            let half = total / 2;
            let expected = half * (half - 1) + half;
            assert_eq!(sum.load(Ordering::Relaxed), expected);
        }
    }

    mod page_reader {
        use super::{
            Backend, DirectFile, DirectIoError, PAGE_SIZE, PageRead, PageReader, Path, ReadStatus,
            UringMode, WaitFor, backends, check_and_release, numbered_file, test_dir,
        };
        use std::time::Duration;

        /// A seeded generator.
        fn next(state: &mut u64) -> u64 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        }

        /// A reader over one numbered file.
        fn reader(path: &Path, (depth, backend): (usize, Backend)) -> PageReader {
            let file = DirectFile::open(path).unwrap();
            PageReader::new((vec![file], depth, backend)).unwrap()
        }

        #[test]
        fn every_backend_returns_the_right_pages_under_random_batches() {
            let dir = test_dir("random-batches");
            let pages = 512u32;
            let path = numbered_file(&dir, pages);
            for backend in backends() {
                let mut reader = reader(&path, (64, backend.clone()));
                let mut state = 0x1234_5678_9abc_def1u64;
                let mut out = Vec::with_capacity(64);
                for round in 0..200 {
                    let batch: Vec<PageRead> = (0..(next(&mut state) % 40 + 1) as usize)
                        .map(|_| {
                            let page = next(&mut state) % u64::from(pages);
                            PageRead {
                                file: 0,
                                page,
                                tag: page,
                            }
                        })
                        .collect();
                    let accepted = reader.submit(&batch).unwrap();
                    assert_eq!(accepted, batch.len());
                    let min = if round % 3 == 0 {
                        accepted
                    } else {
                        accepted / 2
                    };
                    let spin = Duration::from_micros(next(&mut state) % 200);
                    reader
                        .wait(WaitFor {
                            out: &mut out,
                            min,
                            spin,
                        })
                        .unwrap();
                    while reader.in_flight() > 0 && round % 2 == 0 {
                        reader
                            .wait(WaitFor {
                                out: &mut out,
                                min: 1,
                                spin: Duration::ZERO,
                            })
                            .unwrap();
                    }

                    for completion in out.drain(..) {
                        check_and_release(&mut reader, completion);
                    }

                    while reader.in_flight() > 24 {
                        reader
                            .wait(WaitFor {
                                out: &mut out,
                                min: reader.in_flight() - 24,
                                spin: Duration::from_micros(5),
                            })
                            .unwrap();
                        for completion in out.drain(..) {
                            check_and_release(&mut reader, completion);
                        }
                    }
                }
            }

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn submit_accepts_only_what_fits_and_makes_room_after_release() {
            let dir = test_dir("queue-full");
            let path = numbered_file(&dir, 32);
            for backend in backends() {
                let mut reader = reader(&path, (4, backend));
                let batch: Vec<PageRead> = (0..6)
                    .map(|page| PageRead {
                        file: 0,
                        page,
                        tag: page,
                    })
                    .collect();
                assert_eq!(reader.submit(&batch).unwrap(), 4);
                assert_eq!(reader.submit(&batch[4..]).unwrap(), 0);
                let mut out = Vec::new();
                reader
                    .wait(WaitFor {
                        out: &mut out,
                        min: 4,
                        spin: Duration::ZERO,
                    })
                    .unwrap();
                assert_eq!(out.len(), 4);
                for completion in out.drain(..) {
                    check_and_release(&mut reader, completion);
                }

                assert_eq!(reader.submit(&batch[4..]).unwrap(), 2);
                reader
                    .wait(WaitFor {
                        out: &mut out,
                        min: 2,
                        spin: Duration::from_micros(100),
                    })
                    .unwrap();
                for completion in out.drain(..) {
                    check_and_release(&mut reader, completion);
                }
            }

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn refuses_a_page_outside_the_file_and_a_partial_last_page() {
            let dir = test_dir("range");
            let path = dir.join("partial.bin");
            std::fs::write(&path, vec![0u8; PAGE_SIZE + 100]).unwrap();
            for backend in backends() {
                let mut reader = reader(&path, (2, backend));
                let read = PageRead {
                    file: 0,
                    page: 1,
                    tag: 0,
                };
                let result = reader.submit(&[read]);
                assert!(matches!(result, Err(DirectIoError::OutOfRange { .. })));
                let other_file = PageRead { file: 1, ..read };
                assert!(reader.submit(&[other_file]).is_err());
                assert_eq!(reader.in_flight(), 0);
            }

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn wakes_a_blocking_collector_for_every_batch() {
            let dir = test_dir("blocking");
            let path = numbered_file(&dir, 64);
            for backend in backends() {
                let mut reader = reader(&path, (8, backend));
                let mut out = Vec::new();
                for round in 0..2000u64 {
                    let read = PageRead {
                        file: 0,
                        page: round % 64,
                        tag: round % 64,
                    };
                    reader.submit(&[read]).unwrap();
                    reader
                        .wait(WaitFor {
                            out: &mut out,
                            min: 1,
                            spin: Duration::ZERO,
                        })
                        .unwrap();
                    let completion = out.pop().unwrap();
                    assert!(matches!(completion.status, ReadStatus::Complete));
                    check_and_release(&mut reader, completion);
                }
            }

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn polling_alone_collects_every_read_without_ever_blocking() {
            let dir = test_dir("poll-only");
            let path = numbered_file(&dir, 64);
            for backend in backends() {
                let mut reader = reader(&path, (16, backend));
                let batch: Vec<PageRead> = (0..16)
                    .map(|page| PageRead {
                        file: 0,
                        page,
                        tag: page,
                    })
                    .collect();
                let mut out = Vec::new();
                for _ in 0..50 {
                    assert_eq!(reader.submit(&batch).unwrap(), 16);
                    let deadline = std::time::Instant::now() + Duration::from_secs(10);
                    while out.len() < 16 {
                        reader.poll(&mut out).unwrap();
                        assert!(std::time::Instant::now() < deadline, "reads never surfaced");
                    }

                    for completion in out.drain(..) {
                        check_and_release(&mut reader, completion);
                    }
                }
            }

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn drops_cleanly_with_reads_in_flight() {
            let dir = test_dir("drop");
            let path = numbered_file(&dir, 64);
            for backend in backends() {
                for _ in 0..20 {
                    let mut reader = reader(&path, (16, backend.clone()));
                    let batch: Vec<PageRead> = (0..16)
                        .map(|page| PageRead {
                            file: 0,
                            page,
                            tag: page,
                        })
                        .collect();
                    reader.submit(&batch).unwrap();
                }
            }

            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        #[should_panic(expected = "another reader")]
        fn refuses_a_slot_from_another_reader() {
            let dir = test_dir("foreign-slot");
            let path = numbered_file(&dir, 4);
            let backend = Backend::Uring(UringMode::Interrupt);
            let mut first = reader(&path, (2, backend.clone()));
            let second = reader(&path, (2, backend));
            let read = PageRead {
                file: 0,
                page: 0,
                tag: 0,
            };
            first.submit(&[read]).unwrap();
            let mut out = Vec::new();
            first
                .wait(WaitFor {
                    out: &mut out,
                    min: 1,
                    spin: Duration::ZERO,
                })
                .unwrap();
            std::fs::remove_dir_all(&dir).unwrap();
            let _ = second.page(&out[0].slot);
        }

        #[test]
        #[ignore = "reads a complete checkpoint shard"]
        fn reads_real_shard_pages_identical_to_buffered_reads() {
            use std::os::unix::fs::FileExt;
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/Qwen4-35B-A3B-NVFP4/model-00011-of-00011.safetensors");
            let buffered = std::fs::File::open(&path).unwrap();
            for backend in backends() {
                let mut reader = reader(&path, (16, backend));
                let pages = reader.file_pages(0).unwrap();
                let mut out = Vec::new();
                let mut state = 0x1357_9bdf_0246_8ace_u64;
                for _ in 0..64 {
                    let page = next(&mut state) % pages;
                    reader
                        .submit(&[PageRead {
                            file: 0,
                            page,
                            tag: page,
                        }])
                        .unwrap();
                    reader
                        .wait(WaitFor {
                            out: &mut out,
                            min: 1,
                            spin: Duration::from_micros(100),
                        })
                        .unwrap();
                    let completion = out.pop().unwrap();
                    let mut expected = vec![0; PAGE_SIZE];
                    buffered.read_exact_at(&mut expected, page * 4096).unwrap();
                    assert_eq!(&reader.page(&completion.slot)[..], &expected[..]);
                    reader.release(completion.slot);
                }
            }
        }
    }
}
