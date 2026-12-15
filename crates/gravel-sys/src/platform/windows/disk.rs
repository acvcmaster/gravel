//! Whether a file lives on a rotational disk, from the seek penalty that each disk of its volume reports
//! (`IOCTL_STORAGE_QUERY_PROPERTY` with `StorageDeviceSeekPenaltyProperty`).

#![allow(
    clippy::cast_possible_truncation,
    reason = "the sizes here are of small structures and buffers"
)]

use std::ffi::OsStr;
use std::path::Path;
use std::ptr;

use windows_sys::Win32::Foundation::{ERROR_INSUFFICIENT_BUFFER, ERROR_MORE_DATA, HANDLE};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, GetDriveTypeW,
    GetVolumeNameForVolumeMountPointW, GetVolumePathNameW, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,
    OPEN_EXISTING,
};
use windows_sys::Win32::System::IO::DeviceIoControl;
use windows_sys::Win32::System::Ioctl::{
    DEVICE_SEEK_PENALTY_DESCRIPTOR, IOCTL_STORAGE_QUERY_PROPERTY, PropertyStandardQuery,
    STORAGE_PROPERTY_QUERY, StorageDeviceSeekPenaltyProperty,
};

use super::{OwnedHandle, from_wide, wide};
use crate::direct_io::{DirectIoError, io_error};
use crate::platform::records::{
    EXTENT_BYTES, EXTENTS_HEADER, disk_numbers, drive_device, drive_refusal, first_rotational,
    volume_device,
};

/// Room for a path that Windows returns, in UTF-16 units.
const PATH_UNITS: usize = 1024;

/// Finds a rotational disk under the volume of `path`. Returns its name (`PhysicalDriveN`), or `None` if every disk
/// of the volume is solid-state.
///
/// # Errors
/// [`DirectIoError::UnknownDevice`] if the volume or one of its disks does not say, and a failure to resolve the path.
pub(crate) fn rotational_disk(path: &Path) -> Result<Option<String>, DirectIoError> {
    let unknown = |detail: String| DirectIoError::UnknownDevice {
        path: path.to_owned(),
        detail,
    };
    let resolved =
        std::fs::canonicalize(path).map_err(|error| io_error(("resolve", path), error))?;
    let name = wide(resolved.as_os_str());
    let mut mount_point = vec![0u16; PATH_UNITS];
    // SAFETY: the name is NUL-terminated, and the output buffer is valid for its length.
    let found =
        unsafe { GetVolumePathNameW(name.as_ptr(), mount_point.as_mut_ptr(), PATH_UNITS as u32) };
    if found == 0 {
        return Err(unknown(format!(
            "no volume holds it: {}",
            std::io::Error::last_os_error()
        )));
    }

    // SAFETY: `mount_point` was NUL-terminated by the call above.
    let kind = unsafe { GetDriveTypeW(mount_point.as_ptr()) };
    if let Some(reason) = drive_refusal(kind) {
        return Err(unknown(reason.to_owned()));
    }

    let mut volume = vec![0u16; PATH_UNITS];
    // SAFETY: as above, with a NUL-terminated mount point.
    let named = unsafe {
        GetVolumeNameForVolumeMountPointW(
            mount_point.as_ptr(),
            volume.as_mut_ptr(),
            PATH_UNITS as u32,
        )
    };
    let point = from_wide(&mount_point);
    let volume = match (named != 0, drive_device(&point)) {
        (true, _) => volume_device(&from_wide(&volume)).to_owned(),
        // A drive letter without a volume name, such as a substituted drive, still answers as a device.
        (false, Some(device)) => device,
        (false, None) => {
            let error = std::io::Error::last_os_error();
            return Err(unknown(format!("{point} has no volume name: {error}")));
        }
    };
    let device = open_device(&volume).map_err(|error| unknown(format!("{volume}: {error}")))?;
    let answers: Vec<(String, Result<bool, String>)> = match extents(device.raw()) {
        Ok(disks) if !disks.is_empty() => disks
            .into_iter()
            .map(|disk| {
                let name = format!("PhysicalDrive{disk}");
                let answer = open_device(&format!("\\\\.\\{name}"))
                    .map_err(|error| error.to_string())
                    .and_then(|drive| seek_penalty(drive.raw()));
                (name, answer)
            })
            .collect(),
        // A volume that does not list its disks (some virtual ones) may still answer for itself.
        _ => vec![(volume.clone(), seek_penalty(device.raw()))],
    };
    first_rotational(&answers).map_err(unknown)
}

/// Opens a volume or disk without any access to its data, which needs no privilege and is enough for the queries here.
fn open_device(device: &str) -> std::io::Result<OwnedHandle> {
    let name = wide(OsStr::new(device));
    // SAFETY: the name is NUL-terminated and lives through the call.
    OwnedHandle::new(unsafe {
        CreateFileW(
            name.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            ptr::null(),
            OPEN_EXISTING,
            0,
            ptr::null_mut(),
        )
    })
}

/// The disk numbers of a volume.
fn extents(volume: HANDLE) -> Result<Vec<u32>, String> {
    let mut extents = 4usize;
    loop {
        let mut buffer = vec![0u64; (EXTENTS_HEADER + extents * EXTENT_BYTES).div_ceil(8)];
        let bytes = u32::try_from(buffer.len() * 8).map_err(|error| error.to_string())?;
        let mut returned = 0u32;
        // SAFETY: no input; the output buffer is valid and 8-byte aligned for `bytes`, and the call is synchronous.
        let status = unsafe {
            DeviceIoControl(
                volume,
                IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS,
                ptr::null(),
                0,
                buffer.as_mut_ptr().cast(),
                bytes,
                &raw mut returned,
                ptr::null_mut(),
            )
        };
        if status != 0 {
            let raw: Vec<u8> = buffer.iter().flat_map(|word| word.to_le_bytes()).collect();
            return disk_numbers(&raw).ok_or_else(|| "a short list of disk extents".to_owned());
        }

        let error = std::io::Error::last_os_error();
        match error.raw_os_error().map(i32::cast_unsigned) {
            Some(ERROR_MORE_DATA | ERROR_INSUFFICIENT_BUFFER) if extents < 1024 => extents *= 4,
            _ => return Err(error.to_string()),
        }
    }
}

/// Whether a disk or volume says that it has a seek penalty, which is what makes a disk rotational.
fn seek_penalty(device: HANDLE) -> Result<bool, String> {
    let query = STORAGE_PROPERTY_QUERY {
        PropertyId: StorageDeviceSeekPenaltyProperty,
        QueryType: PropertyStandardQuery,
        AdditionalParameters: [0],
    };
    let mut answer = DEVICE_SEEK_PENALTY_DESCRIPTOR {
        Version: 0,
        Size: 0,
        IncursSeekPenalty: 0,
    };
    let mut returned = 0u32;
    // SAFETY: the query and answer are valid for their sizes through this synchronous call.
    let status = unsafe {
        DeviceIoControl(
            device,
            IOCTL_STORAGE_QUERY_PROPERTY,
            (&raw const query).cast(),
            size_of::<STORAGE_PROPERTY_QUERY>() as u32,
            (&raw mut answer).cast(),
            size_of::<DEVICE_SEEK_PENALTY_DESCRIPTOR>() as u32,
            &raw mut returned,
            ptr::null_mut(),
        )
    };
    if status == 0 {
        return Err(format!(
            "it does not report a seek penalty: {}",
            std::io::Error::last_os_error()
        ));
    }

    if (returned as usize)
        <= std::mem::offset_of!(DEVICE_SEEK_PENALTY_DESCRIPTOR, IncursSeekPenalty)
    {
        return Err(format!("its answer about seeks has {returned} bytes"));
    }

    Ok(answer.IncursSeekPenalty != 0)
}
