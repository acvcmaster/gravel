//! Byte layouts of Windows structures and the decisions made from them, in plain Rust without Windows, so that their
//! tests run on Linux too.

#![cfg_attr(
    not(windows),
    allow(dead_code, reason = "used by the Windows side, and tested everywhere")
)]

/// Bytes of `VOLUME_DISK_EXTENTS` before its first `DISK_EXTENT`: the count and padding to 8 bytes.
pub(crate) const EXTENTS_HEADER: usize = 8;
/// Bytes of one `DISK_EXTENT`: the disk number, padding, and two 64-bit numbers.
pub(crate) const EXTENT_BYTES: usize = 24;

/// The disk numbers in a `VOLUME_DISK_EXTENTS` that `IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS` returned, each once and in
/// order. `None` if the buffer is shorter than its count says.
pub(crate) fn disk_numbers(buffer: &[u8]) -> Option<Vec<u32>> {
    let count = u32::from_le_bytes(buffer.get(..4)?.try_into().ok()?) as usize;
    let mut disks = Vec::with_capacity(count);
    for index in 0..count {
        let at = EXTENTS_HEADER + index * EXTENT_BYTES;
        let disk = u32::from_le_bytes(buffer.get(at..at + 4)?.try_into().ok()?);
        disks.push(disk);
    }

    disks.sort_unstable();
    disks.dedup();
    Some(disks)
}

/// The device path of a volume, from the name that `GetVolumeNameForVolumeMountPointW` gives
/// (`\\?\Volume{GUID}\`): the same without the last backslash, which would open the root directory instead of the
/// volume.
pub(crate) fn volume_device(volume_name: &str) -> &str {
    volume_name.strip_suffix('\\').unwrap_or(volume_name)
}

/// The device path of a drive letter's root (`C:\` or `\\?\C:\` gives `\\.\C:`), or `None` for any other mount
/// point.
pub(crate) fn drive_device(mount_point: &str) -> Option<String> {
    let plain = mount_point.strip_prefix("\\\\?\\").unwrap_or(mount_point);
    let mut characters = plain.chars();
    match (characters.next(), characters.next(), characters.as_str()) {
        (Some(letter), Some(':'), "\\" | "") if letter.is_ascii_alphabetic() => {
            Some(format!("\\\\.\\{letter}:"))
        }
        _ => None,
    }
}

/// What the kind of a drive (`GetDriveTypeW`) says about it: `None` for a disk worth asking about seeks, or the reason
/// to refuse it as unknown.
pub(crate) fn drive_refusal(kind: u32) -> Option<&'static str> {
    match kind {
        // DRIVE_REMOVABLE and DRIVE_FIXED: a disk, which may be an SSD on USB.
        2 | 3 => None,
        4 => Some("it is on a network drive"),
        5 => Some("it is on an optical drive"),
        6 => Some("it is on a RAM disk"),
        _ => Some("Windows does not know the kind of its drive"),
    }
}

/// The first rotational disk among the answers for each disk of a volume, or the first error, or `None` if all are
/// solid-state. An unknown disk refuses the volume, as on Linux.
pub(crate) fn first_rotational(
    answers: &[(String, Result<bool, String>)],
) -> Result<Option<String>, String> {
    for (disk, answer) in answers {
        match answer {
            Ok(true) => return Ok(Some(disk.clone())),
            Ok(false) => {}
            Err(reason) => return Err(format!("{disk}: {reason}")),
        }
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    mod disk_numbers {
        use super::super::{EXTENT_BYTES, EXTENTS_HEADER, disk_numbers};

        /// A `VOLUME_DISK_EXTENTS` of these disks.
        fn extents(disks: &[u32]) -> Vec<u8> {
            let mut buffer = vec![0u8; EXTENTS_HEADER + disks.len() * EXTENT_BYTES];
            buffer[..4].copy_from_slice(&u32::try_from(disks.len()).unwrap().to_le_bytes());
            for (index, disk) in disks.iter().enumerate() {
                let at = EXTENTS_HEADER + index * EXTENT_BYTES;
                buffer[at..at + 4].copy_from_slice(&disk.to_le_bytes());
                buffer[at + 8..at + 16].copy_from_slice(&1_048_576i64.to_le_bytes());
            }

            buffer
        }

        #[test]
        fn lists_each_disk_of_a_spanned_volume_once() {
            assert_eq!(disk_numbers(&extents(&[0])), Some(vec![0]));
            assert_eq!(disk_numbers(&extents(&[3, 1, 3])), Some(vec![1, 3]));
            assert_eq!(disk_numbers(&extents(&[])), Some(vec![]));
        }

        #[test]
        fn refuses_a_buffer_shorter_than_its_count() {
            let mut buffer = extents(&[1, 2]);
            buffer.truncate(EXTENTS_HEADER + EXTENT_BYTES + 2);
            assert_eq!(disk_numbers(&buffer), None);
            assert_eq!(disk_numbers(&[1, 0]), None);
        }
    }

    mod volume_device {
        use super::super::volume_device;

        #[test]
        fn drops_the_last_backslash_only() {
            let name = "\\\\?\\Volume{0a1b2c3d-0000-0000-0000-100000000000}\\";
            assert_eq!(
                volume_device(name),
                "\\\\?\\Volume{0a1b2c3d-0000-0000-0000-100000000000}"
            );
            assert_eq!(volume_device("\\\\.\\C:"), "\\\\.\\C:");
        }
    }

    mod drive_device {
        use super::super::drive_device;

        #[test]
        fn names_the_device_of_a_drive_letter_only() {
            assert_eq!(drive_device("C:\\").as_deref(), Some("\\\\.\\C:"));
            assert_eq!(drive_device("d:").as_deref(), Some("\\\\.\\d:"));
            assert_eq!(drive_device("\\\\?\\Z:\\").as_deref(), Some("\\\\.\\Z:"));
            assert_eq!(drive_device("C:\\mnt\\fast\\"), None);
            assert_eq!(drive_device("\\\\server\\share\\"), None);
        }
    }

    mod drive_refusal {
        use super::super::drive_refusal;

        #[test]
        fn accepts_fixed_and_removable_disks_and_refuses_the_rest() {
            assert_eq!(drive_refusal(3), None);
            assert_eq!(drive_refusal(2), None);
            for kind in [0, 1, 4, 5, 6, 7] {
                assert!(drive_refusal(kind).is_some(), "{kind}");
            }
        }
    }

    mod first_rotational {
        use super::super::first_rotational;

        #[test]
        fn names_a_rotational_disk_and_refuses_an_unknown_one() {
            let ssd = ("PhysicalDrive0".to_owned(), Ok(false));
            let hdd = ("PhysicalDrive1".to_owned(), Ok(true));
            let unknown = ("PhysicalDrive2".to_owned(), Err("no answer".to_owned()));
            assert_eq!(first_rotational(std::slice::from_ref(&ssd)), Ok(None));
            assert_eq!(
                first_rotational(&[ssd.clone(), hdd.clone()]),
                Ok(Some("PhysicalDrive1".to_owned()))
            );
            let refused = first_rotational(&[ssd, unknown]).unwrap_err();
            assert!(refused.contains("PhysicalDrive2"), "{refused}");
            assert_eq!(first_rotational(&[]), Ok(None));
        }
    }
}
