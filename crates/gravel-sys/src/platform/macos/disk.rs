//! Whether a file lives on a rotational disk: the device of its file system from `statfs`, then `diskutil info -plist`,
//! which says `SolidState` for a disk and for an APFS volume (from its physical store).

use std::ffi::{CStr, CString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::process::Command;

use super::super::apple_records::rotational_of;
use crate::direct_io::{DirectIoError, io_error};

/// The device that a path's file system is mounted from, such as `/dev/disk3s1s1`.
fn mounted_from(path: &Path) -> Result<String, DirectIoError> {
    let name = CString::new(path.as_os_str().as_bytes())
        .map_err(|error| io_error(("statfs", path), std::io::Error::other(error)))?;
    // SAFETY: an all-zero `statfs` is valid, and is filled by the call.
    let mut stats: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: the name is NUL-terminated and `stats` is valid for the call.
    if unsafe { libc::statfs(name.as_ptr(), &raw mut stats) } != 0 {
        return Err(io_error(("statfs", path), std::io::Error::last_os_error()));
    }

    // SAFETY: the system writes a NUL-terminated string into the array.
    let device = unsafe { CStr::from_ptr(stats.f_mntfromname.as_ptr()) };
    Ok(device.to_string_lossy().into_owned())
}

/// Finds out whether the disk under `path` is rotational. Returns its name, or `None` if it is a solid-state disk.
///
/// # Errors
/// [`DirectIoError::UnknownDevice`] if the disk cannot be identified (a network volume, a disk image that `diskutil`
/// does not describe, `diskutil` missing), and a `statfs` failure.
pub(crate) fn rotational_disk(path: &Path) -> Result<Option<String>, DirectIoError> {
    let unknown = |detail: String| DirectIoError::UnknownDevice {
        path: path.to_owned(),
        detail,
    };
    let device = mounted_from(path)?;
    if !device.starts_with("/dev/") {
        return Err(unknown(format!(
            "its file system is mounted from {device}, not from a disk"
        )));
    }

    let output = Command::new("/usr/sbin/diskutil")
        .args(["info", "-plist", &device])
        .output()
        .map_err(|error| unknown(format!("diskutil info {device}: {error}")))?;
    if !output.status.success() {
        return Err(unknown(format!(
            "diskutil info {device} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }

    rotational_of(&String::from_utf8_lossy(&output.stdout)).map_err(unknown)
}
