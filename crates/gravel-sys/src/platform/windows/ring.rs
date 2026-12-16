//! The ring of [`crate::direct_io::PageReader`] on Windows: unbuffered, overlapped `ReadFile`s whose completions arrive
//! on one I/O completion port.
//!
//! Each page buffer has its own `OVERLAPPED`, at a fixed address for the life of the ring, so a completion names its
//! buffer by its address. Every read that starts posts one packet to the port, also one that finished at once; a read
//! that fails at once posts none and is delivered from [`Ring::ready`] instead. Both modes of
//! [`crate::direct_io::UringMode`] run alike: a port has no submitting thread.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "the values here are bounded by the queue depth and a page"
)]

use std::fs::{File, OpenOptions};
use std::mem::ManuallyDrop;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::ptr;

use windows_sys::Win32::Foundation::{
    ERROR_HANDLE_EOF, ERROR_IO_PENDING, GetLastError, HANDLE, INVALID_HANDLE_VALUE, WAIT_TIMEOUT,
};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED, FILE_STORAGE_INFO, FileStorageInfo,
    GetDiskFreeSpaceW, GetFileInformationByHandleEx, GetVolumePathNameW, ReadFile,
    SetFileCompletionNotificationModes,
};
use windows_sys::Win32::System::IO::{
    CreateIoCompletionPort, GetOverlappedResult, GetQueuedCompletionStatusEx, OVERLAPPED,
    OVERLAPPED_ENTRY,
};
use windows_sys::Win32::System::Threading::INFINITE;

use super::{OwnedHandle, wide};
use crate::direct_io::{
    DirectFile, DirectIoError, PAGE_BYTES, PAGE_SIZE, PageBuffers, PageRead, Sink, UringMode,
    io_error,
};

/// `FILE_SKIP_SET_EVENT_ON_HANDLE` of `SetFileCompletionNotificationModes`, which `windows-sys` keeps in a module of
/// its own.
const FILE_SKIP_SET_EVENT_ON_HANDLE: u8 = 2;

/// Completions taken from the port in one call.
const BATCH: usize = 64;

/// Opens a file for the ring: read-only, unbuffered and overlapped, on a disk whose sectors divide a page.
pub(crate) fn open(path: &Path) -> Result<File, DirectIoError> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
        .open(path)
        .map_err(|error| io_error(("open", path), error))?;
    let sector = sector_size((&file, path))
        .map_err(|error| io_error(("reading the sector size of", path), error))?;
    if sector == 0 || !PAGE_BYTES.is_multiple_of(sector) {
        return Err(DirectIoError::SectorSize {
            path: path.to_owned(),
            bytes: sector,
        });
    }

    Ok(file)
}

/// The logical sector size of a file's volume, which unbuffered reads must be aligned to: from `FileStorageInfo`, or
/// from `GetDiskFreeSpaceW` where that is not implemented (Wine).
fn sector_size((file, path): (&File, &Path)) -> std::io::Result<u64> {
    // SAFETY: an all-zero structure is valid, and filled by the call.
    let mut info: FILE_STORAGE_INFO = unsafe { std::mem::zeroed() };
    // SAFETY: the handle is open and `info` is valid for its size.
    let status = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle().cast(),
            FileStorageInfo,
            (&raw mut info).cast(),
            size_of::<FILE_STORAGE_INFO>() as u32,
        )
    };
    if status != 0 {
        return Ok(u64::from(info.LogicalBytesPerSector));
    }

    let resolved = std::fs::canonicalize(path)?;
    let name = wide(resolved.as_os_str());
    let mut root = vec![0u16; 1024];
    // SAFETY: the name is NUL-terminated, and the output buffer is valid for its length.
    if unsafe { GetVolumePathNameW(name.as_ptr(), root.as_mut_ptr(), 1024) } == 0 {
        return Err(std::io::Error::last_os_error());
    }

    let (mut per_cluster, mut bytes, mut free, mut total) = (0u32, 0u32, 0u32, 0u32);
    // SAFETY: the root is NUL-terminated, and the four outputs are valid for the call.
    let status = unsafe {
        GetDiskFreeSpaceW(
            root.as_ptr(),
            &raw mut per_cluster,
            &raw mut bytes,
            &raw mut free,
            &raw mut total,
        )
    };
    match status {
        0 => Err(std::io::Error::last_os_error()),
        _ => Ok(u64::from(bytes)),
    }
}

/// The `OVERLAPPED` of one buffer, and the file of its read.
#[repr(C)]
struct Request {
    /// Must come first: the port returns its address.
    overlapped: OVERLAPPED,
    /// The index of the file in the reader's list.
    file: u32,
}

/// A completion port with the reader's files on it.
pub(crate) struct Ring {
    /// The port.
    port: OwnedHandle,
    /// The files' handles, which the reader keeps open for longer than this ring.
    handles: Vec<HANDLE>,
    /// One request per buffer. Never freed while the kernel may still write to it.
    requests: ManuallyDrop<Box<[Request]>>,
    /// Reads that started and whose packet has not been taken from the port.
    pending: usize,
    /// Finished reads not yet delivered: buffer index and result, as `io_uring` gives it.
    ready: Vec<(u32, i32)>,
}

// SAFETY: the handles may be used from any thread, and the requests are only written by the kernel between a read's
// start and its packet, under the protocol of `PageReader`.
unsafe impl Send for Ring {}

impl Ring {
    /// Creates the port, puts the files on it, and allocates one request per buffer.
    pub(crate) fn new(
        (files, buffers): (&[DirectFile], &PageBuffers),
        _mode: UringMode,
    ) -> Result<Self, DirectIoError> {
        let failed = |what: &str| DirectIoError::Io {
            what: what.to_owned(),
            source: std::io::Error::last_os_error(),
        };
        // SAFETY: a new port, not tied to a file yet; one thread at a time collects.
        let port = unsafe { CreateIoCompletionPort(INVALID_HANDLE_VALUE, ptr::null_mut(), 0, 1) };
        let port = OwnedHandle::new(port).map_err(|_| failed("creating an I/O completion port"))?;
        let mut handles = Vec::with_capacity(files.len());
        for (index, file) in files.iter().enumerate() {
            let handle: HANDLE = file.file().as_raw_handle().cast();
            // SAFETY: the file is open for overlapped reads, and the port lives as long as this ring.
            let joined = unsafe { CreateIoCompletionPort(handle, port.raw(), index, 0) };
            if joined.is_null() {
                return Err(failed("putting a file on the completion port"));
            }

            // SAFETY: the handle is open; this only spares the kernel the signalling of the file's own event.
            unsafe { SetFileCompletionNotificationModes(handle, FILE_SKIP_SET_EVENT_ON_HANDLE) };
            handles.push(handle);
        }

        let requests = (0..buffers.pages())
            .map(|_| Request {
                overlapped: OVERLAPPED::default(),
                file: 0,
            })
            .collect();
        Ok(Self {
            port,
            handles,
            requests: ManuallyDrop::new(requests),
            pending: 0,
            ready: Vec::new(),
        })
    }

    /// Starts the reads. A read that fails at once is delivered as a failed completion.
    #[allow(
        clippy::unnecessary_wraps,
        reason = "the same signature as the `io_uring` ring, whose submission can fail"
    )]
    pub(crate) fn submit(
        &mut self,
        (reads, slots, buffers): (&[PageRead], &[u32], &PageBuffers),
    ) -> Result<(), DirectIoError> {
        for (read, slot) in reads.iter().zip(slots) {
            let offset = read.page * PAGE_BYTES;
            let request = &mut self.requests[*slot as usize];
            request.overlapped = OVERLAPPED::default();
            request.overlapped.Anonymous.Anonymous.Offset = offset as u32;
            request.overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
            request.file = read.file;
            // SAFETY: the reader checked the file index; the buffer is a page of `buffers`, aligned to a page, which
            // nothing touches until its completion; the request stays at its address until the packet is taken.
            let started = unsafe {
                ReadFile(
                    self.handles[read.file as usize],
                    buffers.page(*slot),
                    PAGE_SIZE as u32,
                    ptr::null_mut(),
                    &raw mut request.overlapped,
                )
            };
            if started != 0 {
                self.pending += 1;
                continue;
            }

            // SAFETY: no other call intervenes since `ReadFile`.
            match unsafe { GetLastError() } {
                ERROR_IO_PENDING => self.pending += 1,
                ERROR_HANDLE_EOF => self.ready.push((*slot, 0)),
                code => self.ready.push((*slot, -(code as i32))),
            }
        }

        Ok(())
    }

    /// The buffer index and result of a packet from the port.
    fn finished(&self, entry: &OVERLAPPED_ENTRY) -> (u32, i32) {
        let base = self.requests.as_ptr() as usize;
        let index = (entry.lpOverlapped as usize - base) / size_of::<Request>();
        if entry.Internal == 0 {
            return (index as u32, entry.dwNumberOfBytesTransferred as i32);
        }

        let request = &self.requests[index];
        let mut bytes = 0u32;
        // SAFETY: the read has finished, its packet was just taken, so this does not wait and only turns the status
        // into a Win32 error code.
        let status = unsafe {
            GetOverlappedResult(
                self.handles[request.file as usize],
                &raw const request.overlapped,
                &raw mut bytes,
                0,
            )
        };
        if status != 0 {
            return (index as u32, bytes as i32);
        }

        // SAFETY: no other call intervenes since `GetOverlappedResult`.
        match unsafe { GetLastError() } {
            ERROR_HANDLE_EOF => (index as u32, 0),
            code => (index as u32, -(code as i32)),
        }
    }

    /// Takes packets from the port into `ready`, waiting up to `timeout` milliseconds for the first. Returns how many.
    fn dequeue(&mut self, timeout: u32) -> Result<usize, DirectIoError> {
        let mut entries = [OVERLAPPED_ENTRY {
            lpCompletionKey: 0,
            lpOverlapped: ptr::null_mut(),
            Internal: 0,
            dwNumberOfBytesTransferred: 0,
        }; BATCH];
        let mut taken = 0u32;
        // SAFETY: the entries are valid for `BATCH` items through the call.
        let status = unsafe {
            GetQueuedCompletionStatusEx(
                self.port.raw(),
                entries.as_mut_ptr(),
                BATCH as u32,
                &raw mut taken,
                timeout,
                0,
            )
        };
        if status == 0 {
            // SAFETY: no other call intervenes.
            if unsafe { GetLastError() } == WAIT_TIMEOUT {
                return Ok(0);
            }

            return Err(DirectIoError::Io {
                what: "GetQueuedCompletionStatusEx".to_owned(),
                source: std::io::Error::last_os_error(),
            });
        }

        let taken = taken as usize;
        for entry in &entries[..taken] {
            let finished = self.finished(entry);
            self.ready.push(finished);
        }

        self.pending -= taken;
        Ok(taken)
    }

    /// Delivers finished reads without waiting.
    pub(crate) fn collect(&mut self, sink: &mut Sink<'_>) -> Result<(), DirectIoError> {
        while self.pending > 0 && self.dequeue(0)? == BATCH {}
        for finished in self.ready.drain(..) {
            sink.deliver(finished);
        }

        Ok(())
    }

    /// Blocks until enough completions are available, given the caller's remaining count and what is in flight.
    pub(crate) fn block_for(
        &mut self,
        (remaining, in_flight): (usize, usize),
    ) -> Result<(), DirectIoError> {
        let wanted = remaining.min(in_flight);
        while self.ready.len() < wanted && self.pending > 0 {
            self.dequeue(INFINITE)?;
        }

        Ok(())
    }

    /// Waits until every read that started has finished. Returns false if that fails, and then never frees the
    /// requests, which the kernel may still write.
    pub(crate) fn quiesce(&mut self, _in_flight: usize) -> bool {
        while self.pending > 0 {
            if self.dequeue(INFINITE).is_err() {
                return false;
            }
        }

        true
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        if self.quiesce(0) {
            // SAFETY: no read is pending, so nothing refers to the requests any more, and they are dropped once.
            unsafe { ManuallyDrop::drop(&mut self.requests) };
        }
    }
}
