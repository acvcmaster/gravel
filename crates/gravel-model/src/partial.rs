//! The file a conversion writes before it has its final name.
//!
//! Conversions to the same output share `<output>.partial`, so the one writing it holds an exclusive
//! lock on it. The kernel drops the lock with the process, so a file left by an interrupted conversion
//! is free to be overwritten. The lock belongs to the file and not to its path: a process can open the
//! file just before its owner renames or removes it, and then lock something that is no longer there.
//! So the path is compared with the open file after locking, and again before renaming or removing.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use gravel_sys::file::{
    RenameError, allocated_bytes, file_identity, link_count, path_identity, rename_no_replace,
};

use crate::safetensors::{Error, io_error};

/// How often to open the file again when its path changes meanwhile. Each time means that another
/// conversion just ended, so running out means something is wrong with the filesystem.
const CLAIM_ATTEMPTS: usize = 16;

/// The locked partial file of one conversion. Dropping it removes the file, unless it was published.
#[derive(Debug)]
pub(crate) struct PartialFile {
    /// Its path.
    path: PathBuf,
    /// The open file, which holds the lock.
    file: File,
}

impl PartialFile {
    /// Creates or takes over the partial file of an output, without changing what it holds.
    ///
    /// # Errors
    ///
    /// Fails with [`Error::ConversionRunning`] if another conversion holds it, or if it cannot be
    /// opened or locked.
    pub(crate) fn claim(output: &Path) -> Result<Self, Error> {
        let mut path = output.as_os_str().to_owned();
        path.push(".partial");
        let path = PathBuf::from(path);
        for _ in 0..CLAIM_ATTEMPTS {
            if path
                .symlink_metadata()
                .is_ok_and(|metadata| !metadata.is_file())
            {
                return Err(refusal((&path, "it is not a regular file")));
            }

            let file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)
                .map_err(io_error(&path))?;
            if let Some(partial) = Self::lock((&path, file))? {
                return Ok(partial);
            }
        }

        Err(refusal((&path, "it keeps being replaced")))
    }

    /// Locks an open file. Returns `None` if the path has to be opened again, because it no longer
    /// leads to this file or because the file had another name as well.
    fn lock((path, file): (&Path, File)) -> Result<Option<Self>, Error> {
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                return Err(Error::ConversionRunning(path.to_path_buf()));
            }
            Err(TryLockError::Error(error)) => {
                return Err(refusal((path, &format!("cannot lock it: {error}"))));
            }
        }

        let partial = Self {
            path: path.to_path_buf(),
            file,
        };
        if !partial.is_current()? {
            return Ok(None);
        }

        // A crash between the two steps of `link_into_place` leaves a finished pack with both names.
        // Overwriting it would destroy the pack, so only this name goes, by dropping `partial`.
        let links = link_count(&partial.file).map_err(io_error(path))?;
        Ok((links == 1).then_some(partial))
    }

    /// Its path.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// The open file.
    pub(crate) fn file(&self) -> &File {
        &self.file
    }

    /// The bytes on disk that overwriting the file frees.
    ///
    /// # Errors
    ///
    /// Fails if the file's metadata cannot be read.
    pub(crate) fn reclaimable_bytes(&self) -> Result<u64, Error> {
        allocated_bytes(&self.file).map_err(io_error(&self.path))
    }

    /// Whether the path still leads to the locked file.
    fn is_current(&self) -> Result<bool, Error> {
        let at_path = match path_identity(&self.path) {
            Ok(identity) => identity,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(io_error(&self.path)(error)),
        };
        let held = file_identity(&self.file).map_err(io_error(&self.path))?;
        Ok(at_path == held)
    }

    /// Gives the finished file its final name, without ever replacing a file that has it already.
    ///
    /// # Errors
    ///
    /// Fails with [`Error::OutputExists`] if there is something at `output`, if the partial file was
    /// replaced, or on an I/O error.
    pub(crate) fn publish(&self, output: &Path) -> Result<(), Error> {
        if !self.is_current()? {
            return Err(refusal((
                &self.path,
                "it was moved, removed or replaced during the conversion",
            )));
        }

        match rename_no_replace((&self.path, output)) {
            Ok(()) => Ok(()),
            Err(RenameError::Exists) => Err(Error::OutputExists(output.to_path_buf())),
            Err(RenameError::Unsupported) => self.link_into_place(output),
            Err(RenameError::Io(error)) => Err(io_error(output)(error)),
        }
    }

    /// Does the same on a filesystem that cannot refuse to replace a file when renaming, such as NFS.
    /// Creating a link always refuses.
    fn link_into_place(&self, output: &Path) -> Result<(), Error> {
        match std::fs::hard_link(&self.path, output) {
            Ok(()) => std::fs::remove_file(&self.path).map_err(io_error(&self.path)),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                Err(Error::OutputExists(output.to_path_buf()))
            }
            Err(error) => Err(io_error(output)(error)),
        }
    }
}

impl Drop for PartialFile {
    /// Removes the file if it is still there. The lock is released after this, when `file` is closed.
    fn drop(&mut self) {
        if matches!(self.is_current(), Ok(true)) {
            drop(std::fs::remove_file(&self.path));
        }
    }
}

/// The bytes an unprivileged user can still write to the filesystem of a file.
///
/// # Errors
///
/// Fails if the filesystem cannot be queried.
pub(crate) fn free_bytes(file: &File) -> std::io::Result<u64> {
    gravel_sys::file::free_bytes(file)
}

/// An error about a partial file that cannot be used.
fn refusal((path, reason): (&Path, &str)) -> Error {
    io_error(path)(std::io::Error::other(reason.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::test_support::TestDir;

    /// The output and the partial file of a test directory.
    fn paths(dir: &TestDir) -> (PathBuf, PathBuf) {
        (dir.0.join("out"), dir.0.join("out.partial"))
    }

    mod claim {
        use super::*;

        #[test]
        fn refuses_a_held_file_and_keeps_its_contents() {
            let dir = TestDir::new("partial-held");
            let (output, path) = paths(&dir);
            std::fs::write(&path, b"first").unwrap();
            let first = PartialFile::claim(&output).unwrap();
            let error = PartialFile::claim(&output).unwrap_err();
            assert!(matches!(error, Error::ConversionRunning(held) if held == path));
            assert_eq!(std::fs::metadata(&path).unwrap().len(), 5);
            // Windows locks are mandatory: nobody but the holder may read the held file, so only Linux reads it.
            #[cfg(target_os = "linux")]
            assert_eq!(std::fs::read(&path).unwrap(), b"first");
            drop(first);
            assert!(!path.exists());
            PartialFile::claim(&output).unwrap();
        }

        #[test]
        fn never_hands_out_a_file_with_another_name() {
            let dir = TestDir::new("partial-linked");
            let (output, path) = paths(&dir);
            let pack = dir.0.join("moved");
            std::fs::write(&pack, b"finished pack").unwrap();
            std::fs::hard_link(&pack, &path).unwrap();
            let partial = PartialFile::claim(&output).unwrap();
            partial.file().set_len(0).unwrap();
            assert_eq!(std::fs::read(&pack).unwrap(), b"finished pack");
        }

        #[test]
        #[cfg(target_os = "linux")]
        fn refuses_a_symbolic_link() {
            let dir = TestDir::new("partial-symlink");
            let (output, path) = paths(&dir);
            std::os::unix::fs::symlink(dir.0.join("elsewhere"), &path).unwrap();
            let error = PartialFile::claim(&output).unwrap_err().to_string();
            assert!(error.contains("not a regular file"), "{error}");
            assert!(!dir.0.join("elsewhere").exists());
        }
    }

    mod lock {
        use super::*;

        #[test]
        fn rejects_a_file_renamed_after_it_was_opened() {
            let dir = TestDir::new("partial-renamed");
            let (output, path) = paths(&dir);
            let first = PartialFile::claim(&output).unwrap();
            let late = OpenOptions::new().write(true).open(&path).unwrap();
            first.publish(&output).unwrap();
            drop(first);
            assert!(PartialFile::lock((&path, late)).unwrap().is_none());
            assert!(output.exists());
        }

        #[test]
        #[cfg_attr(
            windows,
            ignore = "under Wine a removed file that is still open keeps its name; unverified on NTFS"
        )]
        fn rejects_a_file_replaced_after_it_was_opened_and_keeps_the_new_one() {
            let dir = TestDir::new("partial-replaced");
            let (output, path) = paths(&dir);
            let first = PartialFile::claim(&output).unwrap();
            let late = OpenOptions::new().write(true).open(&path).unwrap();
            drop(first);
            let second = PartialFile::claim(&output).unwrap();
            assert!(PartialFile::lock((&path, late)).unwrap().is_none());
            assert!(second.is_current().unwrap());
        }
    }

    mod publish {
        use super::*;

        #[test]
        #[cfg_attr(
            windows,
            ignore = "under Wine a removed file that is still open keeps its name; unverified on NTFS"
        )]
        fn refuses_a_replaced_partial_file_and_leaves_it_alone() {
            let dir = TestDir::new("partial-stolen");
            let (output, path) = paths(&dir);
            let first = PartialFile::claim(&output).unwrap();
            std::fs::remove_file(&path).unwrap();
            std::fs::write(&path, b"second").unwrap();
            let error = first.publish(&output).unwrap_err().to_string();
            assert!(error.contains("replaced"), "{error}");
            drop(first);
            assert!(!output.exists());
            assert_eq!(std::fs::read(&path).unwrap(), b"second");
        }
    }

    mod link_into_place {
        use super::*;

        #[test]
        fn moves_the_file() {
            let dir = TestDir::new("partial-link");
            let (output, path) = paths(&dir);
            std::fs::write(&path, b"pack").unwrap();
            let partial = PartialFile::claim(&output).unwrap();
            partial.link_into_place(&output).unwrap();
            drop(partial);
            assert!(!path.exists());
            assert_eq!(std::fs::read(&output).unwrap(), b"pack");
        }

        #[test]
        fn refuses_to_replace_the_output() {
            let dir = TestDir::new("partial-link-exists");
            let (output, _) = paths(&dir);
            let partial = PartialFile::claim(&output).unwrap();
            std::fs::write(&output, b"precious").unwrap();
            let error = partial.link_into_place(&output).unwrap_err();
            assert!(matches!(error, Error::OutputExists(_)));
            assert_eq!(std::fs::read(&output).unwrap(), b"precious");
        }
    }

    mod free_bytes {
        use super::*;

        #[test]
        fn matches_what_the_filesystem_reports() {
            let dir = TestDir::new("partial-free");
            let file = File::create(dir.0.join("file")).unwrap();
            let free = super::super::free_bytes(&file).unwrap();
            // The comparison with the filesystem's own numbers is in `gravel_sys::file`.
            assert!(free > 0);
            assert!(free < 1 << 60);
        }
    }
}
