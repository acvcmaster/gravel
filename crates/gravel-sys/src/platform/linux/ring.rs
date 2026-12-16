//! The ring of [`crate::direct_io::PageReader`] on Linux: `io_uring` with fixed files and registered buffers, through raw
//! system calls.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "this target is 64-bit Linux, and the values here are bounded by the queue depth"
)]

use std::os::fd::{AsRawFd, RawFd};
use std::sync::atomic::{AtomicU32, Ordering};

use crate::direct_io::{
    DirectFile, DirectIoError, PAGE_BYTES, PAGE_SIZE, PageBuffers, PageRead, Sink, UringMode,
};

/// Builds the error of a failed system call from `errno`.
fn last_error(what: &str) -> DirectIoError {
    DirectIoError::Io {
        what: what.to_owned(),
        source: std::io::Error::last_os_error(),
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
pub(crate) struct Ring {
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
unsafe impl Send for Ring {}

impl Ring {
    /// Creates the ring, registers the files and buffers, and maps the queues.
    pub(crate) fn new(
        (files, buffers): (&[DirectFile], &PageBuffers),
        mode: UringMode,
    ) -> Result<Self, DirectIoError> {
        let fds: Vec<RawFd> = files.iter().map(|file| file.file().as_raw_fd()).collect();
        let entries = buffers.pages().next_power_of_two() as u32;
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
            iov_base: buffers.start().cast(),
            iov_len: buffers.pages() * PAGE_SIZE,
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
                buffers.pages() * PAGE_SIZE / 1024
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
    pub(crate) fn submit(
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
    pub(crate) fn collect(&self, sink: &mut Sink<'_>) -> Result<(), DirectIoError> {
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
    pub(crate) fn block_for(
        &self,
        (remaining, in_flight): (usize, usize),
    ) -> Result<(), DirectIoError> {
        let wanted = remaining.min(in_flight) as u32;
        self.enter((0, wanted, ENTER_GETEVENTS))?;
        Ok(())
    }

    /// Waits until the kernel has finished every read in flight. Returns false if that fails.
    pub(crate) fn quiesce(&self, in_flight: usize) -> bool {
        let wanted = in_flight as u32;
        if wanted == 0 {
            return true;
        }

        self.enter((0, wanted, ENTER_GETEVENTS)).is_ok()
    }
}

impl Drop for Ring {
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

/// Opens a file for the ring: read-only, with `O_DIRECT`.
pub(crate) fn open(path: &std::path::Path) -> Result<std::fs::File, DirectIoError> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT | libc::O_CLOEXEC)
        .open(path)
        .map_err(|error| crate::direct_io::io_error(("open", path), error))
}
