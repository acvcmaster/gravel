//! File operations that differ between Linux and Windows: positional and unbuffered reads, the identity and names of a
//! file, the space on its disk, and renames that never replace.

use std::fs::File;
use std::io;
use std::path::Path;

use crate::platform;

/// The alignment that unbuffered reads need for buffers, offsets and lengths: `O_DIRECT` on Linux and
/// `FILE_FLAG_NO_BUFFERING` on Windows, for disks with sectors of up to 4 KiB.
pub const DIRECT_ALIGN: usize = 4096;

/// What tells one file from another while both exist: the device and inode on Linux, the volume serial number and
/// file index on Windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileIdentity(pub(crate) (u64, u64));

/// Why a rename that must not replace failed.
#[derive(Debug, thiserror::Error)]
pub enum RenameError {
    /// Something has the new name already.
    #[error("the target exists")]
    Exists,
    /// The filesystem cannot refuse to replace when renaming, such as NFS. Making a link refuses instead.
    #[error("the filesystem cannot rename without replacing")]
    Unsupported,
    /// Any other failure.
    #[error(transparent)]
    Io(io::Error),
}

/// Reads exactly `buffer.len()` bytes at `offset`, without moving a cursor that others rely on. On Windows the cursor
/// of the handle moves, which nothing here uses.
///
/// # Errors
///
/// The system's error, and [`io::ErrorKind::UnexpectedEof`] if the file ends first.
pub fn read_exact_at(file: &File, (buffer, offset): (&mut [u8], u64)) -> io::Result<()> {
    platform::file::read_exact_at(file, (buffer, offset))
}

/// Writes all of `buffer` at `offset`.
///
/// # Errors
///
/// The system's error.
pub fn write_all_at(file: &File, (buffer, offset): (&[u8], u64)) -> io::Result<()> {
    platform::file::write_all_at(file, (buffer, offset))
}

/// A file opened read-only for unbuffered reads, which bypass the page cache: `O_DIRECT` on Linux,
/// `FILE_FLAG_NO_BUFFERING` with overlapped reads on Windows. Buffers, offsets and lengths must be multiples of
/// [`DIRECT_ALIGN`]. Several threads may read at once.
#[derive(Debug)]
pub struct UnbufferedFile(File);

impl UnbufferedFile {
    /// Opens a file.
    ///
    /// # Errors
    ///
    /// The system's error.
    pub fn open(path: &Path) -> io::Result<Self> {
        platform::file::open_unbuffered(path).map(Self)
    }

    /// The length of the file in bytes.
    ///
    /// # Errors
    ///
    /// The system's error.
    pub fn length(&self) -> io::Result<u64> {
        Ok(self.0.metadata()?.len())
    }

    /// Reads exactly `buffer.len()` bytes at `offset`.
    ///
    /// # Errors
    ///
    /// The system's error, also for a buffer, offset or length that is not aligned, and
    /// [`io::ErrorKind::UnexpectedEof`] if the file ends first.
    pub fn read_exact_at(&self, (buffer, offset): (&mut [u8], u64)) -> io::Result<()> {
        platform::file::read_unbuffered_at(&self.0, (buffer, offset))
    }
}

/// The identity of the file at a path, without following a last symbolic link.
///
/// # Errors
///
/// The system's error, with [`io::ErrorKind::NotFound`] if nothing is there.
pub fn path_identity(path: &Path) -> io::Result<FileIdentity> {
    platform::file::path_identity(path)
}

/// The identity of an open file.
///
/// # Errors
///
/// The system's error.
pub fn file_identity(file: &File) -> io::Result<FileIdentity> {
    platform::file::file_identity(file)
}

/// The number of names (hard links) of an open file.
///
/// # Errors
///
/// The system's error.
pub fn link_count(file: &File) -> io::Result<u64> {
    platform::file::link_count(file)
}

/// The bytes on disk that an open file takes, which overwriting it frees.
///
/// # Errors
///
/// The system's error.
pub fn allocated_bytes(file: &File) -> io::Result<u64> {
    platform::file::allocated_bytes(file)
}

/// Makes an open file sparse, so that growing it with `set_len` and writing far into it allocates and writes only what is
/// written. Files on Linux filesystems are sparse already, so there this does nothing. On Windows it marks the file
/// sparse (`FSCTL_SET_SPARSE`); without that NTFS fills everything below a write with zeros on disk first.
///
/// # Errors
///
/// The system's error, also from a filesystem without sparse files.
pub fn make_sparse(file: &File) -> io::Result<()> {
    platform::file::make_sparse(file)
}

/// The bytes an unprivileged user can still write to the filesystem of an open file.
///
/// # Errors
///
/// The system's error.
pub fn free_bytes(file: &File) -> io::Result<u64> {
    platform::file::free_bytes(file)
}

/// Flushes a directory's entries to disk, so that a finished rename survives a crash. On Windows this does nothing:
/// NTFS journals its metadata, and [`rename_no_replace`] writes through.
///
/// # Errors
///
/// The system's error.
pub fn sync_directory(path: &Path) -> io::Result<()> {
    platform::file::sync_directory(path)
}

/// Renames `from` to `to`, refusing to replace a file that has the new name already.
///
/// # Errors
///
/// [`RenameError::Exists`] if `to` exists, [`RenameError::Unsupported`] if the filesystem cannot refuse, and the
/// system's error.
pub fn rename_no_replace((from, to): (&Path, &Path)) -> Result<(), RenameError> {
    platform::file::rename_no_replace((from, to))
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    /// A directory under the workspace's `target`, which is on a real disk.
    fn test_dir(name: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/file-test")
            .join(format!("{name}-{}", std::process::id()));
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    mod make_sparse {
        use super::super::{allocated_bytes, make_sparse, read_exact_at, write_all_at};
        use super::test_dir;

        #[test]
        fn grows_a_file_far_without_taking_the_disk_for_it() {
            let dir = test_dir("sparse");
            let file = std::fs::File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(dir.join("file"))
                .unwrap();
            make_sparse(&file).unwrap();
            file.set_len(4 << 30).unwrap();
            write_all_at(&file, (b"end", (4 << 30) - 3)).unwrap();
            file.sync_all().unwrap();
            assert!(allocated_bytes(&file).unwrap() < 16 << 20);
            let mut back = [9u8; 3];
            read_exact_at(&file, (&mut back, 1 << 30)).unwrap();
            assert_eq!(back, [0; 3]);
            read_exact_at(&file, (&mut back, (4 << 30) - 3)).unwrap();
            assert_eq!(&back, b"end");
            drop(file);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    mod read_and_write_at {
        use super::super::{read_exact_at, write_all_at};
        use super::test_dir;

        #[test]
        fn write_and_read_back_at_offsets_and_report_the_end() {
            let dir = test_dir("at");
            let path = dir.join("file");
            let file = std::fs::File::options()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&path)
                .unwrap();
            write_all_at(&file, (b"world", 6)).unwrap();
            write_all_at(&file, (b"hello ", 0)).unwrap();
            let mut back = [0u8; 5];
            read_exact_at(&file, (&mut back, 6)).unwrap();
            assert_eq!(&back, b"world");
            let error = read_exact_at(&file, (&mut back, 8)).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof);
            drop(file);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    mod unbuffered_file {
        use super::super::{DIRECT_ALIGN, UnbufferedFile};
        use super::test_dir;

        #[test]
        fn reads_aligned_pages_from_several_threads_and_reports_the_end() {
            let dir = test_dir("unbuffered");
            let path = dir.join("file");
            let pages = 64usize;
            let bytes: Vec<u8> = (0..pages * DIRECT_ALIGN)
                .map(|at| u8::try_from(at / DIRECT_ALIGN).unwrap())
                .collect();
            std::fs::write(&path, &bytes).unwrap();
            let file = UnbufferedFile::open(&path).unwrap();
            assert_eq!(file.length().unwrap(), bytes.len() as u64);
            std::thread::scope(|scope| {
                for thread in 0..4usize {
                    let file = &file;
                    scope.spawn(move || {
                        let mut buffer = vec![0u8; 3 * DIRECT_ALIGN];
                        let start = buffer.as_ptr().align_offset(DIRECT_ALIGN);
                        let aligned = &mut buffer[start..start + 2 * DIRECT_ALIGN];
                        for page in (thread..pages - 1).step_by(4) {
                            let offset = (page * DIRECT_ALIGN) as u64;
                            file.read_exact_at((aligned, offset)).unwrap();
                            let first = u8::try_from(page).unwrap();
                            assert!(aligned[..DIRECT_ALIGN].iter().all(|byte| *byte == first));
                            assert!(
                                aligned[DIRECT_ALIGN..]
                                    .iter()
                                    .all(|byte| *byte == first + 1)
                            );
                        }
                    });
                }
            });
            let mut buffer = vec![0u8; 3 * DIRECT_ALIGN];
            let start = buffer.as_ptr().align_offset(DIRECT_ALIGN);
            let aligned = &mut buffer[start..start + 2 * DIRECT_ALIGN];
            let last = ((pages - 1) * DIRECT_ALIGN) as u64;
            let error = file.read_exact_at((aligned, last)).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::UnexpectedEof);
            drop(file);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    mod identities_and_names {
        use super::super::{
            RenameError, allocated_bytes, file_identity, free_bytes, link_count, path_identity,
            rename_no_replace,
        };
        use super::test_dir;

        #[test]
        fn tell_files_apart_and_follow_a_rename() {
            let dir = test_dir("identity");
            let (first, second, moved) = (dir.join("a"), dir.join("b"), dir.join("c"));
            std::fs::write(&first, vec![1u8; 100_000]).unwrap();
            std::fs::write(&second, b"b").unwrap();
            let file = std::fs::File::open(&first).unwrap();
            assert_eq!(
                path_identity(&first).unwrap(),
                file_identity(&file).unwrap()
            );
            assert_ne!(
                path_identity(&second).unwrap(),
                file_identity(&file).unwrap()
            );
            let missing = path_identity(&dir.join("missing")).unwrap_err();
            assert_eq!(missing.kind(), std::io::ErrorKind::NotFound);
            assert_eq!(link_count(&file).unwrap(), 1);
            assert!(allocated_bytes(&file).unwrap() >= 100_000);
            assert!(free_bytes(&file).unwrap() > 0);
            assert!(matches!(
                rename_no_replace((&first, &second)),
                Err(RenameError::Exists)
            ));
            assert_eq!(std::fs::read(&second).unwrap(), b"b");
            rename_no_replace((&first, &moved)).unwrap();
            assert_eq!(
                path_identity(&moved).unwrap(),
                file_identity(&file).unwrap()
            );
            std::fs::hard_link(&moved, &first).unwrap();
            assert_eq!(link_count(&file).unwrap(), 2);
            drop(file);
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}
