//! Page-aligned direct reads of the n-gram table, submitted in batches and collected later.
//!
//! [`PageReader`] owns its page buffers. On Linux it runs on `io_uring` with `O_DIRECT`, fixed files and registered
//! buffers, through raw system calls; on Windows on an I/O completion port with unbuffered, overlapped reads (see
//! `docs/spec/windows.md`). The ring is in `crate::platform`, everything else here is shared.
//! The `io_uring` ring replaced a pool of 16 blocking `pread` threads (still in
//! commit `1d4028f`). On this machine the pool had the same latency under saturating load, but about
//! twice the latency for the first batch after an idle pause, and two to four times the process CPU
//! time per batch at 268 to 1000 batches per second.
//!
//! A completion carries the caller's tag and a [`BufferSlot`], which holds the page until it is
//! released. The set-associative row cache of `gravel-core` sits above this.
//!
//! [`DirectFile::open`] refuses a file on a rotational disk, or on a device it cannot identify.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "the targets are 64-bit, and the values here are bounded by the queue depth"
)]

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::platform;
use crate::platform::ring::Ring;

/// The size of one read, and the alignment of offsets and buffers.
pub const PAGE_SIZE: usize = 4096;
/// `PAGE_SIZE` as a file offset.
pub(crate) const PAGE_BYTES: u64 = 4096;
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
    #[error("{path} is on the rotational disk {device}; reads straight from it need an SSD")]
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
    /// An earlier submission failed partway, so the kernel may still own some buffers.
    #[error("the reader stopped after a failed submission")]
    Stopped,
    /// A reader needs a queue depth and at least one file and thread.
    #[error("invalid reader configuration: {0}")]
    BadConfig(&'static str),
    /// The disk's sectors do not divide a page, so unbuffered reads of pages are impossible. Only Windows checks this:
    /// `O_DIRECT` on Linux refuses such reads with `EINVAL` instead.
    #[error(
        "{path} is on a disk with sectors of {bytes} bytes, which do not divide the reads of {PAGE_SIZE} bytes"
    )]
    SectorSize {
        /// The file.
        path: PathBuf,
        /// The sector size.
        bytes: u64,
    },
}

/// Builds the error of a failed file operation.
pub(crate) fn io_error((what, path): (&str, &Path), source: std::io::Error) -> DirectIoError {
    DirectIoError::Io {
        what: format!("{what} {}", path.display()),
        source,
    }
}

/// Refuses a path on a rotational disk, or one whose disk cannot be identified.
///
/// # Errors
/// [`DirectIoError::Rotational`] or [`DirectIoError::UnknownDevice`], and a stat failure.
pub fn ensure_not_rotational(path: &Path) -> Result<(), DirectIoError> {
    match platform::disk::rotational_disk(path)? {
        Some(device) => Err(DirectIoError::Rotational {
            path: path.to_owned(),
            device,
        }),
        None => Ok(()),
    }
}

/// A file opened for direct reads (`O_DIRECT` on Linux, `FILE_FLAG_NO_BUFFERING` on Windows), on a disk known not to
/// be rotational.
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
    /// See [`ensure_not_rotational`], and a failure to open the file for direct reads. On Windows also
    /// [`DirectIoError::SectorSize`].
    pub fn open(path: &Path) -> Result<Self, DirectIoError> {
        ensure_not_rotational(path)?;
        Self::open_on_any_disk(path)
    }

    /// Opens a file read-only without looking at its disk, for the tests of the reader, which must also run where the
    /// disk cannot be identified, as under Wine.
    fn open_on_any_disk(path: &Path) -> Result<Self, DirectIoError> {
        let file = platform::ring::open(path)?;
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

    /// The open file.
    pub(crate) fn file(&self) -> &File {
        &self.file
    }
}

impl DirectFile {
    /// Reads `buffer.len()` bytes at `offset` into `buffer`, blocking, straight from the disk. For reads of many pages at
    /// once, such as a routed expert; [`PageReader`] is for many single pages.
    ///
    /// # Errors
    ///
    /// [`DirectIoError::OutOfRange`] if the range is not inside the complete pages of the file or the offset is not
    /// page-aligned, and the failure of the read, also a short one.
    pub fn read_exact_at(
        &self,
        (offset, buffer): (u64, &mut AlignedBuffer),
    ) -> Result<(), DirectIoError> {
        let pages = buffer.len() as u64 / PAGE_BYTES;
        let page = offset / PAGE_BYTES;
        if offset % PAGE_BYTES != 0 || page.saturating_add(pages) > self.pages {
            return Err(DirectIoError::OutOfRange {
                file: 0,
                page: page.saturating_add(pages),
                pages: self.pages,
            });
        }

        platform::file::read_unbuffered_at(&self.file, (buffer.as_mut_slice(), offset)).map_err(
            |source| DirectIoError::Io {
                what: format!("reading {} bytes at {offset}", buffer.len()),
                source,
            },
        )
    }
}

/// An owned buffer whose start and length are multiples of [`PAGE_SIZE`], as `O_DIRECT` needs.
#[derive(Debug)]
pub struct AlignedBuffer {
    /// The allocation, one page longer than needed.
    storage: Vec<u8>,
    /// Where the aligned part starts in it.
    start: usize,
    /// Bytes of the aligned part.
    len: usize,
}

impl AlignedBuffer {
    /// A zeroed buffer of at least `bytes`, rounded up to whole pages.
    #[must_use]
    pub fn new(bytes: usize) -> Self {
        let len = bytes.next_multiple_of(PAGE_SIZE);
        let storage = vec![0u8; len + PAGE_SIZE];
        let start = storage.as_ptr().align_offset(PAGE_SIZE);
        Self {
            storage,
            start,
            len,
        }
    }

    /// Bytes in the buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it has no bytes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.storage[self.start..self.start + self.len]
    }

    /// The bytes, to fill.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.storage[self.start..self.start + self.len]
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
    /// The read failed with this `errno` on Linux, or this Win32 error code on Windows.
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

/// How a reader runs its `io_uring`. Windows has one way only, and runs both alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UringMode {
    /// Completions are posted from task work, which interrupts the submitting thread.
    Interrupt,
    /// `SINGLE_ISSUER | DEFER_TASKRUN`: completions are posted only when the collector asks.
    DeferTaskrun,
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
    /// The ring.
    ring: Ring,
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
    /// True after a failed submission, when it is unknown which buffers the kernel owns.
    stopped: bool,
}

impl PageReader {
    /// Starts a reader with room for `queue_depth` pages between submission and release.
    ///
    /// # Errors
    /// [`DirectIoError::BadConfig`] on empty settings, and a failure to set up the ring. A failing
    /// registration of buffers usually means `RLIMIT_MEMLOCK` is below `queue_depth` pages.
    pub fn new(
        (files, queue_depth, mode): (Vec<DirectFile>, usize, UringMode),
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
        let ring = Ring::new((&files, &buffers), mode)?;
        Ok(Self {
            ring,
            files,
            free: (0..queue_depth as u32).rev().collect(),
            tags: vec![0; queue_depth],
            buffers,
            in_flight: 0,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            stopped: false,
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
    /// [`DirectIoError::OutOfRange`] before anything is submitted, or a failure of the kernel call,
    /// after which every call returns [`DirectIoError::Stopped`] and the reader must be replaced.
    pub fn submit(&mut self, reads: &[PageRead]) -> Result<usize, DirectIoError> {
        if self.stopped {
            return Err(DirectIoError::Stopped);
        }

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

        let submitted = self.ring.submit((accepted_reads, slots, &self.buffers));
        if submitted.is_err() {
            self.stopped = true;
        }

        submitted?;
        self.free.truncate(start);
        self.in_flight += accepted;
        Ok(accepted)
    }

    /// Collects finished reads without blocking, and returns how many were appended to `out`.
    ///
    /// # Errors
    /// A failure of the kernel call that flushes deferred completions.
    pub fn poll(&mut self, out: &mut Vec<Completion>) -> Result<usize, DirectIoError> {
        if self.stopped {
            return Err(DirectIoError::Stopped);
        }

        let Self {
            ring,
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
        ring.collect(&mut sink)?;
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
            self.ring.block_for((remaining, self.in_flight))?;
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
        if self.stopped || !self.ring.quiesce(self.in_flight) {
            // The kernel may still write to these pages, so they must never return to the allocator.
            self.buffers.leak();
        }

        drop(self.poll(&mut sink_out));
    }
}

/// Where the ring delivers completions.
pub(crate) struct Sink<'a> {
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
    pub(crate) fn deliver(&mut self, (index, result): (u32, i32)) {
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
pub(crate) struct PageBuffers {
    /// The first page.
    start: *mut u8,
    /// Pages allocated.
    pages: usize,
    /// True if the memory must not be returned because the kernel may still write to it.
    leaked: bool,
}

// SAFETY: this is plain memory. Each page is accessed by one party at a time, under the protocol of
// `PageReader`: by the kernel from submission to completion, by the caller after that.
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

    /// The first page.
    #[cfg_attr(
        any(windows, target_os = "macos"),
        allow(dead_code, reason = "only `io_uring` registers the whole area")
    )]
    pub(crate) fn start(&self) -> *mut u8 {
        self.start
    }

    /// Pages allocated.
    pub(crate) fn pages(&self) -> usize {
        self.pages
    }

    /// The address of one page, inside this allocation for any index below `pages`.
    pub(crate) fn page(&self, index: u32) -> *mut u8 {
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

#[cfg(test)]
mod tests {
    use super::{
        Completion, DirectFile, DirectIoError, PAGE_SIZE, PageRead, PageReader, ReadStatus,
        UringMode, WaitFor,
    };
    use std::io::Write;
    use std::path::{Path, PathBuf};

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

    /// The ring modes under test.
    const MODES: [UringMode; 2] = [UringMode::Interrupt, UringMode::DeferTaskrun];

    /// Checks a completion's page against its tag, then releases it.
    fn check_and_release(reader: &mut PageReader, completion: Completion) {
        assert_eq!(completion.status, ReadStatus::Complete);
        let expected = (completion.tag as u32).to_le_bytes();
        let page = reader.page(&completion.slot);
        assert!(page.as_chunks::<4>().0.iter().all(|word| *word == expected));
        reader.release(completion.slot);
    }

    mod read_exact_at {
        use super::super::AlignedBuffer;
        use super::{DirectFile, DirectIoError, PAGE_SIZE, numbered_file, test_dir};

        #[test]
        fn reads_many_pages_at_once_and_refuses_what_is_outside_or_unaligned() {
            let dir = test_dir("read-exact");
            let path = numbered_file(&dir, 16);
            // Any disk: the disk check has tests of its own, and Wine's drives cannot pass it.
            let file = DirectFile::open_on_any_disk(&path).unwrap();
            let mut buffer = AlignedBuffer::new(5 * PAGE_SIZE - 7);
            assert_eq!(buffer.len(), 5 * PAGE_SIZE);
            assert_eq!(buffer.as_slice().as_ptr().align_offset(PAGE_SIZE), 0);
            file.read_exact_at((3 * PAGE_SIZE as u64, &mut buffer))
                .unwrap();
            for (index, page) in buffer.as_slice().chunks(PAGE_SIZE).enumerate() {
                let expected = (index as u32 + 3).to_le_bytes();
                assert!(page.as_chunks::<4>().0.iter().all(|word| *word == expected));
            }

            let outside = file.read_exact_at((12 * PAGE_SIZE as u64, &mut buffer));
            assert!(matches!(outside, Err(DirectIoError::OutOfRange { .. })));
            let unaligned = file.read_exact_at((1, &mut buffer));
            assert!(matches!(unaligned, Err(DirectIoError::OutOfRange { .. })));
        }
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
        #[cfg(target_os = "linux")]
        use super::super::ensure_not_rotational;
        use super::{DirectFile, test_dir};
        #[cfg(target_os = "linux")]
        use super::{DirectIoError, Path};

        #[test]
        fn accepts_a_file_on_the_workspace_disk() {
            let dir = test_dir("workspace-disk");
            let path = dir.join("file");
            std::fs::write(&path, vec![0; 8192]).unwrap();
            assert_eq!(DirectFile::open(&path).unwrap().pages(), 2);
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn refuses_tmpfs_as_an_unknown_device() {
            let result = ensure_not_rotational(Path::new("/dev/shm"));
            assert!(matches!(result, Err(DirectIoError::UnknownDevice { .. })));
        }

        #[test]
        #[cfg(target_os = "linux")]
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

    mod page_reader {
        use super::{
            DirectFile, DirectIoError, MODES, PAGE_SIZE, PageRead, PageReader, Path, ReadStatus,
            UringMode, WaitFor, check_and_release, numbered_file, test_dir,
        };
        use std::time::Duration;

        /// A seeded generator.
        fn next(state: &mut u64) -> u64 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        }

        /// A reader over one numbered file, which may be on any disk: [`DirectFile::open`] has tests of its own.
        fn reader(path: &Path, (depth, mode): (usize, UringMode)) -> PageReader {
            let file = DirectFile::open_on_any_disk(path).unwrap();
            PageReader::new((vec![file], depth, mode)).unwrap()
        }

        #[test]
        fn every_mode_returns_the_right_pages_under_random_batches() {
            let dir = test_dir("random-batches");
            let pages = 512u32;
            let path = numbered_file(&dir, pages);
            for mode in MODES {
                let mut reader = reader(&path, (64, mode));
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
            for mode in MODES {
                let mut reader = reader(&path, (4, mode));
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
            for mode in MODES {
                let mut reader = reader(&path, (2, mode));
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
            for mode in MODES {
                let mut reader = reader(&path, (8, mode));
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
            for mode in MODES {
                let mut reader = reader(&path, (16, mode));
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
        #[cfg(target_os = "linux")]
        fn a_failed_submission_stops_the_reader() {
            let dir = test_dir("stopped");
            let path = numbered_file(&dir, 4);
            let mut reader = reader(&path, (2, UringMode::DeferTaskrun));
            let read = PageRead {
                file: 0,
                page: 0,
                tag: 0,
            };
            reader.submit(&[read]).unwrap();
            // The ring belongs to this thread now, so the kernel refuses a submission from another.
            let mut reader = std::thread::spawn(move || {
                assert!(matches!(
                    reader.submit(&[read]),
                    Err(DirectIoError::Io { .. })
                ));
                reader
            })
            .join()
            .unwrap();
            assert!(matches!(
                reader.submit(&[read]),
                Err(DirectIoError::Stopped)
            ));
            assert!(matches!(
                reader.poll(&mut Vec::new()),
                Err(DirectIoError::Stopped)
            ));
            std::fs::remove_dir_all(&dir).unwrap();
        }

        #[test]
        fn drops_cleanly_with_reads_in_flight() {
            let dir = test_dir("drop");
            let path = numbered_file(&dir, 64);
            for mode in MODES {
                for _ in 0..20 {
                    let mut reader = reader(&path, (16, mode));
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
            let mode = UringMode::Interrupt;
            let mut first = reader(&path, (2, mode));
            let second = reader(&path, (2, mode));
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
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/Qwen4-35B-A3B-NVFP4/model-00011-of-00011.safetensors");
            let buffered = std::fs::File::open(&path).unwrap();
            for mode in MODES {
                let mut reader = reader(&path, (16, mode));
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
                    crate::file::read_exact_at(&buffered, (&mut expected, page * 4096)).unwrap();
                    assert_eq!(&reader.page(&completion.slot)[..], &expected[..]);
                    reader.release(completion.slot);
                }
            }
        }
    }
}
