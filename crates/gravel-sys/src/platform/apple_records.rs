//! What `diskutil info -plist` says about a disk, read in plain Rust so that it is tested on every system.

#![cfg_attr(
    not(target_os = "macos"),
    allow(dead_code, reason = "used by the macOS side, tested everywhere")
)]

/// The text after `<key>KEY</key>` and any white space, or `None` if the key is missing.
fn after_key<'a>((plist, key): (&'a str, &str)) -> Option<&'a str> {
    let tag = format!("<key>{key}</key>");
    let at = plist.find(&tag)?;
    Some(plist[at + tag.len()..].trim_start())
}

/// The boolean of a key: `Some(true)` for `<true/>`, `Some(false)` for `<false/>`, `None` if the key is missing or
/// holds something else.
pub(crate) fn plist_bool((plist, key): (&str, &str)) -> Option<bool> {
    let rest = after_key((plist, key))?;
    match () {
        () if rest.starts_with("<true/>") => Some(true),
        () if rest.starts_with("<false/>") => Some(false),
        () => None,
    }
}

/// The string of a key, or `None` if the key is missing or holds something else.
pub(crate) fn plist_string((plist, key): (&str, &str)) -> Option<String> {
    let rest = after_key((plist, key))?.strip_prefix("<string>")?;
    let end = rest.find("</string>")?;
    Some(rest[..end].to_owned())
}

/// Whether the disk of a `diskutil info -plist` answer is rotational, with its name: `Ok(None)` for a solid-state disk,
/// `Ok(Some(name))` for a rotational one, and the reason if the answer does not say.
pub(crate) fn rotational_of(plist: &str) -> Result<Option<String>, String> {
    let name = plist_string((plist, "DeviceIdentifier")).unwrap_or_else(|| "unknown".to_owned());
    match plist_bool((plist, "SolidState")) {
        Some(true) => Ok(None),
        Some(false) => Ok(Some(name)),
        None => Err(format!(
            "diskutil does not say whether {name} is a solid-state disk"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::{plist_bool, plist_string, rotational_of};

    /// The parts of an answer of `diskutil info -plist` for an internal APFS volume.
    const INTERNAL: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<plist version=\"1.0\">\n<dict>\n\
        \t<key>DeviceIdentifier</key>\n\t<string>disk3s1s1</string>\n\t<key>Internal</key>\n\t<true/>\n\
        \t<key>SolidState</key>\n\t<true/>\n</dict>\n</plist>\n";

    mod rotational {
        use super::{INTERNAL, rotational_of};

        #[test]
        fn is_none_for_a_solid_state_disk() {
            assert_eq!(rotational_of(INTERNAL), Ok(None));
        }

        #[test]
        fn names_a_rotational_disk() {
            let spinning = INTERNAL.replace(
                "<key>SolidState</key>\n\t<true/>",
                "<key>SolidState</key>\n\t<false/>",
            );
            assert_eq!(rotational_of(&spinning), Ok(Some("disk3s1s1".to_owned())));
        }

        #[test]
        fn is_an_error_when_the_answer_does_not_say() {
            let silent = INTERNAL.replace("<key>SolidState</key>\n\t<true/>\n", "");
            assert!(rotational_of(&silent).unwrap_err().contains("disk3s1s1"));
        }
    }

    mod values {
        use super::{INTERNAL, plist_bool, plist_string};

        #[test]
        fn are_read_by_key_and_missing_ones_are_none() {
            assert_eq!(plist_bool((INTERNAL, "Internal")), Some(true));
            assert_eq!(plist_bool((INTERNAL, "DeviceIdentifier")), None);
            assert_eq!(plist_bool((INTERNAL, "Ejectable")), None);
            assert_eq!(
                plist_string((INTERNAL, "DeviceIdentifier")).as_deref(),
                Some("disk3s1s1")
            );
            assert_eq!(plist_string((INTERNAL, "Internal")), None);
        }
    }
}
