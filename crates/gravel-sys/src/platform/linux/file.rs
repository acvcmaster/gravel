//! Positional and direct reads, file identities and renames, through the `std` Unix extensions and `rustix`.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::Path;

use rustix::fs::{CWD, RenameFlags, fstatvfs, renameat_with};
use rustix::io::Errno;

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

/// Opens a file read-only with `O_DIRECT`, which bypasses the page cache.
pub(crate) fn open_unbuffered(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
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
    let stats = fstatvfs(file)?;
    Ok(stats.f_bavail.saturating_mul(stats.f_frsize))
}

/// Opens a directory and flushes it.
pub(crate) fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

/// Renames, refusing to replace a file that has the new name already.
pub(crate) fn rename_no_replace((from, to): (&Path, &Path)) -> Result<(), RenameError> {
    match renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE) {
        Ok(()) => Ok(()),
        Err(Errno::EXIST) => Err(RenameError::Exists),
        Err(Errno::INVAL | Errno::NOSYS | Errno::OPNOTSUPP) => Err(RenameError::Unsupported),
        Err(error) => Err(RenameError::Io(error.into())),
    }
}

/// Reads exactly `buffer.len()` bytes at `offset` from a file opened by [`open_unbuffered`].
pub(crate) fn read_unbuffered_at(
    file: &File,
    (buffer, offset): (&mut [u8], u64),
) -> io::Result<()> {
    file.read_exact_at(buffer, offset)
}

/// Nothing: a file that `set_len` grows is sparse on Linux filesystems.
#[expect(
    clippy::unnecessary_wraps,
    reason = "the same signature as on Windows, where marking a file sparse can fail"
)]
pub(crate) fn make_sparse(_file: &File) -> io::Result<()> {
    Ok(())
}
