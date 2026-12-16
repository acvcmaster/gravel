//! Positional and unbuffered reads, file identities and renames, through the `std` Windows extensions and Win32.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::ptr;

use windows_sys::Win32::Foundation::{
    ERROR_ALREADY_EXISTS, ERROR_FILE_EXISTS, ERROR_HANDLE_EOF, ERROR_IO_PENDING,
    ERROR_NOT_SUPPORTED, HANDLE,
};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_NO_BUFFERING,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_FLAG_OVERLAPPED, FILE_NAME_NORMALIZED, FILE_SHARE_DELETE,
    FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_STANDARD_INFO, FileStandardInfo, GetDiskFreeSpaceExW,
    GetFileInformationByHandle, GetFileInformationByHandleEx, GetFinalPathNameByHandleW,
    MOVEFILE_WRITE_THROUGH, MoveFileExW, OPEN_EXISTING, ReadFile,
};
use windows_sys::Win32::System::IO::{DeviceIoControl, GetOverlappedResult, OVERLAPPED};
use windows_sys::Win32::System::Ioctl::FSCTL_SET_SPARSE;
use windows_sys::Win32::System::Threading::CreateEventW;

use super::{OwnedHandle, wide};
use crate::file::{FileIdentity, RenameError};

/// The longest single read, a multiple of every sector size, below what a `u32` length holds.
const MAX_READ: usize = 1 << 30;

/// The raw handle of a file.
fn handle(file: &File) -> HANDLE {
    file.as_raw_handle().cast()
}

/// Reads exactly `buffer.len()` bytes at `offset`, in as many reads as it takes.
pub(crate) fn read_exact_at(file: &File, (buffer, offset): (&mut [u8], u64)) -> io::Result<()> {
    let mut done = 0;
    while done < buffer.len() {
        match file.seek_read(&mut buffer[done..], offset + done as u64) {
            Ok(0) => return Err(eof()),
            Ok(read) => done += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }

    Ok(())
}

/// Writes all of `buffer` at `offset`, in as many writes as it takes.
pub(crate) fn write_all_at(file: &File, (buffer, offset): (&[u8], u64)) -> io::Result<()> {
    let mut done = 0;
    while done < buffer.len() {
        match file.seek_write(&buffer[done..], offset + done as u64) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(written) => done += written,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }

    Ok(())
}

/// The error of a file that ends before a read does, as `std` words it on Linux.
fn eof() -> io::Error {
    io::Error::new(io::ErrorKind::UnexpectedEof, "failed to fill whole buffer")
}

/// Opens a file read-only with `FILE_FLAG_NO_BUFFERING`, which bypasses the cache, and `FILE_FLAG_OVERLAPPED`, so that
/// threads that share it read at the same time: on a handle without it, Windows does one read of a file object at a
/// time.
pub(crate) fn open_unbuffered(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
        .open(path)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the offset is split into its low and high 32 bits on purpose"
)]
/// One overlapped read of at most [`MAX_READ`] bytes into `buffer` at `offset`, waited for. Returns the bytes read, 0
/// at the end of the file.
fn read_once(file: &File, (buffer, offset): (&mut [u8], u64)) -> io::Result<usize> {
    // SAFETY: no attributes and no name; a manual-reset event that starts unsignalled.
    let event = OwnedHandle::new(unsafe { CreateEventW(ptr::null(), 1, 0, ptr::null()) })?;
    // The low bit of the event keeps the completion off any completion port that the handle is on.
    let mut overlapped = OVERLAPPED {
        hEvent: event.raw().map_addr(|address| address | 1),
        ..OVERLAPPED::default()
    };
    overlapped.Anonymous.Anonymous.Offset = offset as u32;
    overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
    let length = u32::try_from(buffer.len().min(MAX_READ)).unwrap_or(u32::MAX);
    // SAFETY: the buffer is valid for `length` bytes and `overlapped` and its event live until the read is waited for
    // below, before this function returns, also when it fails.
    let started = unsafe {
        ReadFile(
            handle(file),
            buffer.as_mut_ptr(),
            length,
            ptr::null_mut(),
            &raw mut overlapped,
        )
    };
    if started == 0 {
        let error = io::Error::last_os_error();
        match error.raw_os_error().map(i32::cast_unsigned) {
            Some(ERROR_IO_PENDING) => {}
            Some(ERROR_HANDLE_EOF) => return Ok(0),
            _ => return Err(error),
        }
    }

    let mut read = 0u32;
    // SAFETY: the read was started on this handle with this `overlapped`, and the wait ends only when it has finished.
    let finished =
        unsafe { GetOverlappedResult(handle(file), &raw const overlapped, &raw mut read, 1) };
    if finished == 0 {
        let error = io::Error::last_os_error();
        return match error.raw_os_error().map(i32::cast_unsigned) {
            Some(ERROR_HANDLE_EOF) => Ok(0),
            _ => Err(error),
        };
    }

    Ok(read as usize)
}

/// Reads exactly `buffer.len()` bytes at `offset` from a file opened by [`open_unbuffered`].
pub(crate) fn read_unbuffered_at(
    file: &File,
    (buffer, offset): (&mut [u8], u64),
) -> io::Result<()> {
    let mut done = 0;
    while done < buffer.len() {
        match read_once(file, (&mut buffer[done..], offset + done as u64))? {
            0 => return Err(eof()),
            read => done += read,
        }
    }

    Ok(())
}

/// The information of an open handle.
fn information(handle: HANDLE) -> io::Result<BY_HANDLE_FILE_INFORMATION> {
    // SAFETY: an all-zero structure is valid, and filled by the call.
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: the handle is open and `info` is a valid out-structure for the call.
    match unsafe { GetFileInformationByHandle(handle, &raw mut info) } {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(info),
    }
}

/// The identity in a handle's information.
fn identity_of(info: &BY_HANDLE_FILE_INFORMATION) -> FileIdentity {
    let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
    FileIdentity((u64::from(info.dwVolumeSerialNumber), index))
}

/// The identity of the file at a path, without following a last symbolic link or junction.
pub(crate) fn path_identity(path: &Path) -> io::Result<FileIdentity> {
    let name = wide(path.as_os_str());
    // SAFETY: the name is NUL-terminated and lives through the call. No access is asked for, only attributes, and
    // directories open too.
    let opened = unsafe {
        CreateFileW(
            name.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            ptr::null_mut(),
        )
    };
    let opened = OwnedHandle::new(opened)?;
    Ok(identity_of(&information(opened.raw())?))
}

/// The identity of an open file.
pub(crate) fn file_identity(file: &File) -> io::Result<FileIdentity> {
    Ok(identity_of(&information(handle(file))?))
}

/// The number of names of an open file.
pub(crate) fn link_count(file: &File) -> io::Result<u64> {
    Ok(u64::from(information(handle(file))?.nNumberOfLinks))
}

/// The bytes on disk that an open file takes: its allocation size.
pub(crate) fn allocated_bytes(file: &File) -> io::Result<u64> {
    // SAFETY: an all-zero structure is valid, and filled by the call.
    let mut info: FILE_STANDARD_INFO = unsafe { std::mem::zeroed() };
    let size = u32::try_from(size_of::<FILE_STANDARD_INFO>()).unwrap_or(u32::MAX);
    // SAFETY: the handle is open and `info` is valid for `size` bytes.
    let status = unsafe {
        GetFileInformationByHandleEx(handle(file), FileStandardInfo, (&raw mut info).cast(), size)
    };
    match status {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(info.AllocationSize.max(0).cast_unsigned()),
    }
}

/// The path of an open file, as the system resolves it now.
fn final_path(file: &File) -> io::Result<PathBuf> {
    let mut buffer = vec![0u16; 512];
    loop {
        let capacity = u32::try_from(buffer.len()).unwrap_or(u32::MAX);
        // SAFETY: the buffer is valid for `capacity` units.
        let length = unsafe {
            GetFinalPathNameByHandleW(
                handle(file),
                buffer.as_mut_ptr(),
                capacity,
                FILE_NAME_NORMALIZED,
            )
        } as usize;
        match length {
            0 => return Err(io::Error::last_os_error()),
            fits if fits < buffer.len() => {
                return Ok(PathBuf::from(String::from_utf16_lossy(&buffer[..fits])));
            }
            needed => buffer.resize(needed + 1, 0),
        }
    }
}

/// The bytes the calling user can still write to the volume of an open file, after quotas.
pub(crate) fn free_bytes(file: &File) -> io::Result<u64> {
    let path = final_path(file)?;
    let directory = path.parent().unwrap_or(&path);
    let name = wide(directory.as_os_str());
    let mut available = 0u64;
    // SAFETY: the name is NUL-terminated and lives through the call; the other outputs may be null.
    let status = unsafe {
        GetDiskFreeSpaceExW(
            name.as_ptr(),
            &raw mut available,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    match status {
        0 => Err(io::Error::last_os_error()),
        _ => Ok(available),
    }
}

/// Nothing: a directory cannot be flushed without write access to it, and NTFS journals its metadata.
#[allow(
    clippy::unnecessary_wraps,
    reason = "the same signature as on Linux, where it can fail"
)]
pub(crate) fn sync_directory(_path: &Path) -> io::Result<()> {
    Ok(())
}

/// Renames with `MoveFileExW` without `MOVEFILE_REPLACE_EXISTING`, which refuses to replace, atomically, and with
/// `MOVEFILE_WRITE_THROUGH`, which returns once the rename is on disk.
pub(crate) fn rename_no_replace((from, to): (&Path, &Path)) -> Result<(), RenameError> {
    let (from, to) = (wide(from.as_os_str()), wide(to.as_os_str()));
    // SAFETY: both names are NUL-terminated and live through the call.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_WRITE_THROUGH) } != 0 {
        return Ok(());
    }

    let error = io::Error::last_os_error();
    match error.raw_os_error().map(i32::cast_unsigned) {
        Some(ERROR_ALREADY_EXISTS | ERROR_FILE_EXISTS) => Err(RenameError::Exists),
        Some(ERROR_NOT_SUPPORTED) => Err(RenameError::Unsupported),
        _ => Err(RenameError::Io(error)),
    }
}

/// Marks the file sparse with `FSCTL_SET_SPARSE`, so that NTFS does not write zeros below a write past the valid data.
pub(crate) fn make_sparse(file: &File) -> io::Result<()> {
    let mut returned = 0u32;
    // SAFETY: the handle is open; no input buffer means "set sparse", there is no output, and the call is synchronous
    // (the file is not opened for overlapped I/O by `std`).
    let status = unsafe {
        DeviceIoControl(
            handle(file),
            FSCTL_SET_SPARSE,
            ptr::null(),
            0,
            ptr::null_mut(),
            0,
            &raw mut returned,
            ptr::null_mut(),
        )
    };
    if status == 0 {
        return Err(io::Error::last_os_error());
    }

    Ok(())
}
