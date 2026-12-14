//! The name of the model in a pack: the id that the APIs report and who owns the model.
//!
//! A pack of format version 2 holds it as the blob [`MODEL_BLOB`], written by the converter. A pack of version 1 has none and
//! is [`ModelName::default`], the name of `RadixArk/Qwen4-35B-A3B-NVFP4`.

use serde_json::{Value, json};

/// The blob that holds the name, in the `Blobs` section of a version 2 pack.
pub const MODEL_BLOB: &str = "gravel/model.json";

/// The id of packs that name no model.
pub const DEFAULT_ID: &str = "qwen4-35b-a3b";

/// The owner of packs that name no model.
pub const DEFAULT_OWNER: &str = "Qwen";

/// The longest id or owner, in bytes.
pub const MAX_NAME_BYTES: usize = 64;

/// Why a name was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum NameError {
    /// The id is empty.
    #[error("a model id cannot be empty")]
    EmptyId,
    /// The id is too long.
    #[error("a model id has at most {MAX_NAME_BYTES} bytes, and {0:?} has {len}", len = .0.len())]
    LongId(String),
    /// The id has a character that is not allowed.
    #[error(
        "a model id has only lowercase letters, digits, '-', '.' and '_', and {id:?} has {found:?}"
    )]
    BadIdCharacter {
        /// The id.
        id: String,
        /// The first character that is not allowed.
        found: char,
    },
    /// The owner is empty, too long or has a control character.
    #[error(
        "an owner has 1 to {MAX_NAME_BYTES} bytes and no control characters, and {0:?} does not"
    )]
    BadOwner(String),
    /// The stored name is not the JSON it should be.
    #[error("{MODEL_BLOB} is not an object with the strings \"id\" and \"owned_by\": {0}")]
    BadJson(String),
}

/// Checks a model id: 1 to [`MAX_NAME_BYTES`] bytes of lowercase ASCII letters, digits, `-`, `.` and `_`.
///
/// # Errors
///
/// Says what is wrong with it.
pub fn check_id(id: &str) -> Result<(), NameError> {
    if id.is_empty() {
        return Err(NameError::EmptyId);
    }

    if id.len() > MAX_NAME_BYTES {
        return Err(NameError::LongId(id.to_owned()));
    }

    let allowed =
        |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '-' | '.' | '_');
    match id.chars().find(|c| !allowed(*c)) {
        Some(found) => Err(NameError::BadIdCharacter {
            id: id.to_owned(),
            found,
        }),
        None => Ok(()),
    }
}

/// Checks an owner: 1 to [`MAX_NAME_BYTES`] bytes without control characters.
fn check_owner(owner: &str) -> Result<(), NameError> {
    if owner.is_empty() || owner.len() > MAX_NAME_BYTES || owner.chars().any(char::is_control) {
        return Err(NameError::BadOwner(owner.to_owned()));
    }

    Ok(())
}

/// The name of the model in a pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelName {
    /// The id that the APIs report.
    id: String,
    /// Who owns the model.
    owned_by: String,
}

impl Default for ModelName {
    /// The name of `RadixArk/Qwen4-35B-A3B-NVFP4`, which packs of version 1 hold.
    fn default() -> Self {
        Self {
            id: DEFAULT_ID.to_owned(),
            owned_by: DEFAULT_OWNER.to_owned(),
        }
    }
}

impl ModelName {
    /// A checked name.
    ///
    /// # Errors
    ///
    /// Fails on an id that [`check_id`] refuses, or an owner that is empty, longer than [`MAX_NAME_BYTES`] or has a
    /// control character.
    pub fn new((id, owned_by): (&str, &str)) -> Result<Self, NameError> {
        check_id(id)?;
        check_owner(owned_by)?;
        Ok(Self {
            id: id.to_owned(),
            owned_by: owned_by.to_owned(),
        })
    }

    /// The id that the APIs report.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Who owns the model.
    #[must_use]
    pub fn owned_by(&self) -> &str {
        &self.owned_by
    }

    /// The same model under another id, for a server that reports its own.
    ///
    /// # Errors
    ///
    /// Fails on an id that [`check_id`] refuses.
    pub fn with_id(&self, id: &str) -> Result<Self, NameError> {
        Self::new((id, &self.owned_by))
    }

    /// The blob's bytes: `{"id": ..., "owned_by": ...}`.
    #[must_use]
    pub fn to_json(&self) -> Vec<u8> {
        json!({"id": self.id, "owned_by": self.owned_by})
            .to_string()
            .into_bytes()
    }

    /// Reads a blob written by [`Self::to_json`].
    ///
    /// # Errors
    ///
    /// Fails on bytes that are not such an object, or on a name that [`Self::new`] refuses.
    pub fn from_json(bytes: &[u8]) -> Result<Self, NameError> {
        let value: Value =
            serde_json::from_slice(bytes).map_err(|error| NameError::BadJson(error.to_string()))?;
        let field = |key: &str| {
            value
                .get(key)
                .and_then(Value::as_str)
                .ok_or_else(|| NameError::BadJson(format!("no string {key:?}")))
        };
        Self::new((field("id")?, field("owned_by")?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod check_id {
        use super::*;

        #[test]
        fn accepts_the_allowed_characters() {
            for id in [
                "qwen4-35b-a3b",
                "swift-qwen4-35b-a3b",
                "a",
                "v1.2_x",
                &"x".repeat(64),
            ] {
                assert_eq!(check_id(id), Ok(()), "{id}");
            }
        }

        #[test]
        fn refuses_an_empty_id() {
            assert_eq!(check_id(""), Err(NameError::EmptyId));
        }

        #[test]
        fn refuses_more_than_64_bytes() {
            let id = "x".repeat(65);
            assert_eq!(check_id(&id), Err(NameError::LongId(id.clone())));
        }

        #[test]
        fn names_the_first_character_not_allowed() {
            for (id, found) in [("Qwen4", 'Q'), ("a b", ' '), ("a/b", '/'), ("é", 'é')] {
                assert_eq!(
                    check_id(id),
                    Err(NameError::BadIdCharacter {
                        id: id.to_owned(),
                        found
                    }),
                    "{id}"
                );
            }
        }
    }

    mod new {
        use super::*;

        #[test]
        fn keeps_a_good_name() {
            let name = ModelName::new(("swift-qwen4-35b-a3b", "UkisAI")).unwrap();
            assert_eq!(
                (name.id(), name.owned_by()),
                ("swift-qwen4-35b-a3b", "UkisAI")
            );
        }

        #[test]
        fn refuses_a_bad_owner() {
            for owner in ["", "a\nb", &"o".repeat(65)] {
                assert_eq!(
                    ModelName::new(("x", owner)),
                    Err(NameError::BadOwner(owner.to_owned())),
                    "{owner:?}"
                );
            }
        }
    }

    mod default {
        use super::*;

        #[test]
        fn is_the_radixark_checkpoint() {
            let name = ModelName::default();
            assert_eq!((name.id(), name.owned_by()), ("qwen4-35b-a3b", "Qwen"));
        }
    }

    mod with_id {
        use super::*;

        #[test]
        fn keeps_the_owner() {
            let name = ModelName::new(("a", "Owner"))
                .unwrap()
                .with_id("b")
                .unwrap();
            assert_eq!((name.id(), name.owned_by()), ("b", "Owner"));
        }

        #[test]
        fn refuses_a_bad_id() {
            assert!(ModelName::default().with_id("Bad").is_err());
        }
    }

    mod from_json {
        use super::*;

        #[test]
        fn reads_what_to_json_writes() {
            let name = ModelName::new(("swift-qwen4-35b-a3b", "UkisAI")).unwrap();
            assert_eq!(ModelName::from_json(&name.to_json()), Ok(name));
        }

        #[test]
        fn refuses_other_bytes() {
            for bytes in [
                &b"not json"[..],
                br#"{"id": "a"}"#,
                br#"{"id": 1, "owned_by": "o"}"#,
                b"[]",
            ] {
                assert!(
                    matches!(ModelName::from_json(bytes), Err(NameError::BadJson(_))),
                    "{}",
                    String::from_utf8_lossy(bytes)
                );
            }
        }

        #[test]
        fn refuses_a_bad_id_inside() {
            let bytes = br#"{"id": "Bad Id", "owned_by": "o"}"#;
            assert!(matches!(
                ModelName::from_json(bytes),
                Err(NameError::BadIdCharacter { .. })
            ));
        }
    }
}
