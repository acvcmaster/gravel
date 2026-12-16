//! Positional reads past the page cache (`F_NOCACHE`), file identities and renames, through the `std` Unix extensions
//! and `libc`.

use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;

use crate::file::{FileIdentity, RenameError};

/// The unit of [`MetadataExt::blocks`], whatever the filesystem's block size.
const STAT_BLOCK_BYTES: u64 = 512;

/// Reads exactly `buffer.len()` bytes at `offset`.
pub(crate) fn read_exact_at(file: &File, (buffer, offset): (&mut [u8], u64)) -> io::Result<()> {
    file.read_exact_at(buffer, offset)
}

/// Writes all of `buffer` at `offset`.
pub(crate) fn write_all_at(file: &File, (buffer, offset): (&[u8], u64)) -> io::Result<()> {
    file.write_all_at(buffer, offset)
}

/// Sets a flag of `fcntl` on an open file.
fn set_flag((file, flag, value): (&File, libc::c_int, libc::c_int)) -> io::Result<()> {
    // SAFETY: the descriptor is open while `file` lives, and these commands take an integer.
    if unsafe { libc::fcntl(file.as_raw_fd(), flag, value) } == -1 {
        return Err(io::Error::last_os_error());
    }

    Ok(())
}

/// Opens a file read-only with `F_NOCACHE`, which keeps its reads out of the page cache as `O_DIRECT` does on Linux,
/// and without read-ahead. Reads need no alignment, but this crate aligns them to a page as on Linux.
pub(crate) fn open_unbuffered(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new().read(true).open(path)?;
    set_flag((&file, libc::F_NOCACHE, 1))?;
    set_flag((&file, libc::F_RDAHEAD, 0))?;
    Ok(file)
}

/// The identity of the file at a path, without following a last symbolic link.
pub(crate) fn path_identity(path: &Path) -> io::Result<FileIdentity> {
    let metadata = path.symlink_metadata()?;
    Ok(FileIdentity((metadata.dev(), metadata.ino())))
}

/// The identity of an open file.
pub(crate) fn file_identity(file: &File) -> io::Result<FileIdentity> {
    let metadata = file.metadata()?;
    Ok(FileIdentity((metadata.dev(), metadata.ino())))
}

/// The number of names of an open file.
pub(crate) fn link_count(file: &File) -> io::Result<u64> {
    Ok(file.metadata()?.nlink())
}

/// The bytes on disk that an open file takes.
pub(crate) fn allocated_bytes(file: &File) -> io::Result<u64> {
    Ok(file.metadata()?.blocks() * STAT_BLOCK_BYTES)
}

/// The bytes an unprivileged user can still write to the filesystem of a file.
pub(crate) fn free_bytes(file: &File) -> io::Result<u64> {
    // SAFETY: an all-zero `statvfs` is valid, and is filled by the call.
    let mut stats: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: the descriptor is open while `file` lives, and `stats` is valid for the call.
    if unsafe { libc::fstatvfs(file.as_raw_fd(), &raw mut stats) } != 0 {
        return Err(io::Error::last_os_error());
    }

    Ok(u64::from(stats.f_bavail).saturating_mul(stats.f_frsize))
}

/// Opens a directory and flushes it.
pub(crate) fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

/// A path as a NUL-terminated string.
fn c_path(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes()).map_err(io::Error::other)
}

/// Renames, refusing to replace a file that has the new name already (`renamex_np` with `RENAME_EXCL`).
pub(crate) fn rename_no_replace((from, to): (&Path, &Path)) -> Result<(), RenameError> {
    let source = c_path(from).map_err(RenameError::Io)?;
    let target = c_path(to).map_err(RenameError::Io)?;
    // SAFETY: both names are NUL-terminated and live through the call.
    if unsafe { libc::renamex_np(source.as_ptr(), target.as_ptr(), libc::RENAME_EXCL) } == 0 {
        return Ok(());
    }

    let error = io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::EEXIST) => Err(RenameError::Exists),
        Some(libc::ENOTSUP | libc::EINVAL) => Err(RenameError::Unsupported),
        _ => Err(RenameError::Io(error)),
    }
}

/// Reads exactly `buffer.len()` bytes at `offset` from a file opened by [`open_unbuffered`].
pub(crate) fn read_unbuffered_at(
    file: &File,
    (buffer, offset): (&mut [u8], u64),
) -> io::Result<()> {
    file.read_exact_at(buffer, offset)
}

/// Nothing to do: APFS leaves the holes of a file unallocated by itself, as Linux file systems do.
#[allow(
    clippy::unnecessary_wraps,
    reason = "the same signature as on Windows, where marking a file sparse can fail"
)]
pub(crate) fn make_sparse(_file: &File) -> io::Result<()> {
    Ok(())
}
