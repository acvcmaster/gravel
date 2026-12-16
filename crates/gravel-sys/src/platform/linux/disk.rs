//! Whether a file lives on a rotational disk, from sysfs and `/proc/self/mountinfo`.

use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::Path;

use crate::direct_io::{DirectIoError, io_error};

/// Finds a rotational disk under the file system of `path`. Returns its name, or `None` if every disk under it is
/// non-rotational.
///
/// # Errors
/// [`DirectIoError::UnknownDevice`] if the disk cannot be identified, and a stat failure.
pub(crate) fn rotational_disk(path: &Path) -> Result<Option<String>, DirectIoError> {
    let numbers = device_numbers(path)?;
    let sys = SysBlock {
        root: Path::new("/sys/dev/block"),
    };
    sys.rotational_disk(numbers)
        .map_err(|detail| DirectIoError::UnknownDevice {
            path: path.to_owned(),
            detail,
        })
}

/// A `sysfs` tree of block devices. Tests point this at a fake one.
struct SysBlock<'a> {
    /// The directory holding `MAJOR:MINOR` links, normally `/sys/dev/block`.
    root: &'a Path,
}

impl SysBlock<'_> {
    /// Finds a rotational disk under a device, following partitions, stacked devices and loops.
    /// Returns its name, or `None` if all disks under the device are non-rotational.
    fn rotational_disk(&self, (major, minor): (u32, u32)) -> Result<Option<String>, String> {
        let link = self.root.join(format!("{major}:{minor}"));
        let device =
            std::fs::canonicalize(&link).map_err(|error| format!("{}: {error}", link.display()))?;
        check_device_dir(&device)
    }
}

/// [`SysBlock::rotational_disk`] for a resolved device directory.
fn check_device_dir(device: &Path) -> Result<Option<String>, String> {
    let disk = if device.join("partition").exists() {
        device
            .parent()
            .ok_or_else(|| format!("{} has no parent disk", device.display()))?
    } else {
        device
    };
    let name = disk
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    let flag_path = disk.join("queue/rotational");
    let flag = std::fs::read_to_string(&flag_path)
        .map_err(|error| format!("{}: {error}", flag_path.display()))?;
    if flag.trim() != "0" {
        return Ok(Some(name));
    }

    let Ok(lower) = std::fs::read_dir(disk.join("slaves")) else {
        return Ok(None);
    };
    for entry in lower {
        let entry = entry.map_err(|error| format!("{}: {error}", disk.display()))?;
        let resolved = std::fs::canonicalize(entry.path())
            .map_err(|error| format!("{}: {error}", entry.path().display()))?;
        if let Some(found) = check_device_dir(&resolved)? {
            return Ok(Some(found));
        }
    }

    Ok(None)
}

/// The source device of the longest mount point holding `path`, from `/proc/self/mountinfo` text.
/// File systems such as btrfs report an anonymous device for files, so this is the way to the disk.
fn mount_source(mountinfo: &str, path: &Path) -> Option<String> {
    let mut best: Option<(usize, &str)> = None;
    for line in mountinfo.lines() {
        let mut fields = line.split(' ');
        let mount_point = fields.nth(4)?;
        let source = line.split(" - ").nth(1)?.split(' ').nth(1)?;
        let longer = best.is_none_or(|(length, _)| mount_point.len() >= length);
        if path.starts_with(mount_point) && longer {
            best = Some((mount_point.len(), source));
        }
    }

    best.map(|(_, source)| source.to_owned())
}

/// The device numbers behind a path. A block device special file gives its own number.
fn device_numbers(path: &Path) -> Result<(u32, u32), DirectIoError> {
    let metadata = std::fs::metadata(path).map_err(|error| io_error(("stat", path), error))?;
    let number = if metadata.file_type().is_block_device() {
        metadata.rdev()
    } else {
        metadata.dev()
    };
    let numbers = (libc::major(number), libc::minor(number));
    if numbers.0 != 0 {
        return Ok(numbers);
    }

    let unknown = |detail: String| DirectIoError::UnknownDevice {
        path: path.to_owned(),
        detail,
    };
    let resolved =
        std::fs::canonicalize(path).map_err(|error| io_error(("resolve", path), error))?;
    let mountinfo = std::fs::read_to_string("/proc/self/mountinfo")
        .map_err(|error| unknown(format!("mountinfo: {error}")))?;
    let source = mount_source(&mountinfo, &resolved)
        .ok_or_else(|| unknown("no mount point holds it".to_owned()))?;
    if !source.starts_with("/dev/") {
        return Err(unknown(format!("it is on {source}, which is not a disk")));
    }

    let source_metadata =
        std::fs::metadata(&source).map_err(|error| unknown(format!("{source}: {error}")))?;
    let number = source_metadata.rdev();
    Ok((libc::major(number), libc::minor(number)))
}

#[cfg(test)]
mod tests {
    use super::{SysBlock, mount_source};
    use std::path::{Path, PathBuf};

    /// A directory under the workspace's `target`, which is on a real disk unlike `/tmp` here.
    fn test_dir(name: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/direct-io-test")
            .join(format!("{name}-{}", std::process::id()));
        drop(std::fs::remove_dir_all(&dir));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    mod sys_block {
        use super::{Path, SysBlock, test_dir};
        use std::os::unix::fs::symlink;

        /// A fake `/sys`: an SSD with a partition, a rotational disk with a partition, and a
        /// device-mapper device on top of each.
        fn fake_sys(root: &Path) {
            let disks = [
                ("nvme0n1", "0", "259:0"),
                ("sda", "1", "8:0"),
                ("dm-0", "0", "253:0"),
                ("dm-1", "0", "253:1"),
            ];
            let links = root.join("dev/block");
            std::fs::create_dir_all(&links).unwrap();
            for (name, flag, numbers) in disks {
                let disk = root.join("devices").join(name);
                std::fs::create_dir_all(disk.join("queue")).unwrap();
                std::fs::write(disk.join("queue/rotational"), format!("{flag}\n")).unwrap();
                symlink(&disk, links.join(numbers)).unwrap();
            }

            for (disk, part, numbers) in [("nvme0n1", "nvme0n1p2", "259:2"), ("sda", "sda1", "8:1")]
            {
                let partition = root.join("devices").join(disk).join(part);
                std::fs::create_dir_all(&partition).unwrap();
                std::fs::write(partition.join("partition"), "1\n").unwrap();
                symlink(&partition, links.join(numbers)).unwrap();
            }

            for (upper, lower) in [("dm-0", "nvme0n1"), ("dm-1", "sda")] {
                let slaves = root.join("devices").join(upper).join("slaves");
                std::fs::create_dir_all(&slaves).unwrap();
                symlink(root.join("devices").join(lower), slaves.join(lower)).unwrap();
            }
        }

        #[test]
        fn resolves_partitions_and_stacked_devices_in_a_fake_sysfs() {
            let dir = test_dir("fake-sys");
            fake_sys(&dir);
            let links = dir.join("dev/block");
            let sys = SysBlock { root: &links };
            assert_eq!(sys.rotational_disk((259, 0)).unwrap(), None);
            assert_eq!(sys.rotational_disk((259, 2)).unwrap(), None);
            assert_eq!(sys.rotational_disk((8, 0)).unwrap().as_deref(), Some("sda"));
            assert_eq!(sys.rotational_disk((8, 1)).unwrap().as_deref(), Some("sda"));
            assert_eq!(sys.rotational_disk((253, 0)).unwrap(), None);
            assert_eq!(
                sys.rotational_disk((253, 1)).unwrap().as_deref(),
                Some("sda")
            );
            assert!(sys.rotational_disk((9, 9)).is_err());
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    mod mount_source_lookup {
        use super::{Path, mount_source};

        /// Lines in the format of `/proc/self/mountinfo`.
        const MOUNTINFO: &str = "\
41 1 259:2 / / rw,noatime shared:1 - ext4 /dev/nvme0n1p2 rw
50 41 0:42 / /data rw - btrfs /dev/sda1 rw
51 41 0:43 / /data/fast rw - btrfs /dev/nvme0n1p3 rw
52 41 0:44 / /tmp rw - tmpfs tmpfs rw";

        #[test]
        fn picks_the_longest_mount_point() {
            let find = |path: &str| mount_source(MOUNTINFO, Path::new(path));
            assert_eq!(find("/home/x").as_deref(), Some("/dev/nvme0n1p2"));
            assert_eq!(find("/data/x").as_deref(), Some("/dev/sda1"));
            assert_eq!(find("/data/fast/x").as_deref(), Some("/dev/nvme0n1p3"));
            assert_eq!(find("/tmp/x").as_deref(), Some("tmpfs"));
        }

        #[test]
        fn does_not_confuse_a_name_prefix_with_a_directory() {
            let found = mount_source(MOUNTINFO, Path::new("/database/x"));
            assert_eq!(found.as_deref(), Some("/dev/nvme0n1p2"));
        }
    }
}
