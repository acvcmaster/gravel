//! Helpers to read request fields, with errors that name the field.

use serde_json::{Map, Value};

use crate::backend::ImageSource;
use crate::error::ApiError;

/// A JSON object.
pub(crate) type Object = Map<String, Value>;

/// Parses a request body as a JSON object.
pub(crate) fn parse_object(body: &[u8]) -> Result<Object, ApiError> {
    match serde_json::from_slice::<Value>(body) {
        Ok(Value::Object(object)) => Ok(object),
        Ok(_) => Err(ApiError::invalid(
            "body",
            "the request body must be a JSON object",
        )),
        Err(error) => Err(ApiError::invalid(
            "body",
            format!("the request body is not valid JSON: {error}"),
        )),
    }
}

/// A field, with `null` meaning absent as in both APIs.
pub(crate) fn field<'a>(object: &'a Object, key: &str) -> Option<&'a Value> {
    object.get(key).filter(|value| !value.is_null())
}

/// An optional string field.
pub(crate) fn opt_str<'a>(object: &'a Object, key: &str) -> Result<Option<&'a str>, ApiError> {
    field(object, key)
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| ApiError::invalid(key, format!("{key} must be a string")))
        })
        .transpose()
}

/// A required, non-empty string field.
pub(crate) fn req_str<'a>(object: &'a Object, key: &str) -> Result<&'a str, ApiError> {
    match opt_str(object, key)? {
        Some(text) if !text.is_empty() => Ok(text),
        _ => Err(ApiError::invalid(key, format!("{key} is required"))),
    }
}

/// An optional boolean field.
pub(crate) fn opt_bool(object: &Object, key: &str) -> Result<Option<bool>, ApiError> {
    field(object, key)
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| ApiError::invalid(key, format!("{key} must be a boolean")))
        })
        .transpose()
}

/// An optional unsigned integer field.
pub(crate) fn opt_u64(object: &Object, key: &str) -> Result<Option<u64>, ApiError> {
    field(object, key)
        .map(|value| {
            value.as_u64().ok_or_else(|| {
                ApiError::invalid(key, format!("{key} must be a non-negative integer"))
            })
        })
        .transpose()
}

/// An optional `u32` field.
pub(crate) fn opt_u32(object: &Object, key: &str) -> Result<Option<u32>, ApiError> {
    opt_u64(object, key)?
        .map(|value| {
            u32::try_from(value)
                .map_err(|_| ApiError::invalid(key, format!("{key} is out of range")))
        })
        .transpose()
}

/// An optional token limit, which must be at least 1.
pub(crate) fn opt_token_limit(object: &Object, key: &str) -> Result<Option<u32>, ApiError> {
    match opt_u32(object, key)? {
        Some(0) => Err(ApiError::invalid(key, format!("{key} must be at least 1"))),
        other => Ok(other),
    }
}

/// An optional number field inside an inclusive range.
pub(crate) fn opt_range(
    object: &Object,
    (key, low, high): (&str, f64, f64),
) -> Result<Option<f64>, ApiError> {
    let Some(value) = field(object, key) else {
        return Ok(None);
    };
    match value.as_f64() {
        Some(number) if (low..=high).contains(&number) => Ok(Some(number)),
        _ => Err(ApiError::invalid(
            key,
            format!("{key} must be a number from {low} to {high}"),
        )),
    }
}

/// An array field, absent meaning empty.
pub(crate) fn opt_array<'a>(object: &'a Object, key: &str) -> Result<&'a [Value], ApiError> {
    match field(object, key) {
        None => Ok(&[]),
        Some(Value::Array(items)) => Ok(items),
        Some(_) => Err(ApiError::invalid(key, format!("{key} must be an array"))),
    }
}

/// Views a value as an object, or reports the field it came from.
pub(crate) fn as_object<'a>(value: &'a Value, param: &str) -> Result<&'a Object, ApiError> {
    value
        .as_object()
        .ok_or_else(|| ApiError::invalid(param, format!("{param} must be an object")))
}

/// Refuses a field if it is present with a value other than its neutral one.
pub(crate) fn refuse_unless_neutral(
    object: &Object,
    (key, neutral, why): (&str, &[Value], &str),
) -> Result<(), ApiError> {
    match field(object, key) {
        Some(value) if !neutral.contains(value) => Err(ApiError::unsupported(
            key,
            format!("{key} is not supported: {why}"),
        )),
        _ => Ok(()),
    }
}

/// Whether text is plain, non-empty base64 in the standard alphabet.
pub(crate) fn is_base64(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
}

/// Checks that a URL is `http` or `https`, the only ones a backend could fetch.
pub(crate) fn check_http_url(url: &str, param: &str) -> Result<(), ApiError> {
    let lower = url.get(..8).unwrap_or(url).to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return Ok(());
    }

    Err(ApiError::invalid(
        param,
        "an image URL must use data:, http: or https:",
    ))
}

/// Parses `data:image/png;base64,AAAA` or an `http(s)` URL.
pub(crate) fn parse_image_url(url: &str, param: &str) -> Result<ImageSource, ApiError> {
    let Some(rest) = url.strip_prefix("data:") else {
        check_http_url(url, param)?;
        return Ok(ImageSource::Url(url.to_owned()));
    };
    let bad = |message: &str| ApiError::invalid(param, message);
    let (meta, data) = rest
        .split_once(',')
        .ok_or_else(|| bad("a data URL needs a comma before its data"))?;
    let (media_type, encoding) = meta
        .rsplit_once(';')
        .ok_or_else(|| bad("a data URL must be base64 encoded"))?;
    if encoding != "base64" {
        return Err(bad("a data URL must be base64 encoded"));
    }

    check_image_data((media_type, data), param)?;
    Ok(ImageSource::Base64 {
        media_type: media_type.to_owned(),
        data: data.to_owned(),
    })
}

/// Checks an inline image's media type and base64 alphabet.
pub(crate) fn check_image_data(
    (media_type, data): (&str, &str),
    param: &str,
) -> Result<(), ApiError> {
    if !media_type.starts_with("image/") {
        return Err(ApiError::invalid(
            param,
            "the media type of an image must start with image/",
        ));
    }

    if !is_base64(data) {
        return Err(ApiError::invalid(
            param,
            "the image data is not valid base64",
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// Makes an object from a JSON value.
    fn object(value: &Value) -> Object {
        value.as_object().unwrap().clone()
    }

    mod parse_object {
        use super::*;

        #[test]
        fn refuses_invalid_json_and_non_objects() {
            assert!(parse_object(b"{").is_err());
            assert!(parse_object(b"[1]").is_err());
            assert!(parse_object(br#"{"a":1}"#).is_ok());
        }

        #[test]
        fn refuses_deep_nesting_without_overflowing_the_stack() {
            let deep = "[".repeat(100_000);
            assert!(parse_object(deep.as_bytes()).is_err());
        }

        #[test]
        fn keeps_the_key_order() {
            let parsed = parse_object(br#"{"z":1,"a":2,"m":3}"#).unwrap();
            let keys: Vec<_> = parsed.keys().map(String::as_str).collect();
            assert_eq!(keys, ["z", "a", "m"]);
        }
    }

    mod opt_range {
        use super::*;

        #[test]
        fn checks_the_bounds_and_treats_null_as_absent() {
            let value = object(&json!({"t": 3.0, "u": 0.5, "n": null}));
            assert!(super::super::opt_range(&value, ("t", 0.0, 2.0)).is_err());
            assert_eq!(
                super::super::opt_range(&value, ("u", 0.0, 2.0)).unwrap(),
                Some(0.5)
            );
            assert_eq!(
                super::super::opt_range(&value, ("n", 0.0, 2.0)).unwrap(),
                None
            );
        }
    }

    mod opt_token_limit {
        use super::*;

        #[test]
        fn refuses_zero_and_negative() {
            let value = object(&json!({"a": 0, "b": -1, "c": 5}));
            assert!(super::super::opt_token_limit(&value, "a").is_err());
            assert!(super::super::opt_token_limit(&value, "b").is_err());
            assert_eq!(super::super::opt_token_limit(&value, "c").unwrap(), Some(5));
        }
    }

    mod parse_image_url {
        use super::*;

        #[test]
        fn parses_a_data_url() {
            assert_eq!(
                super::super::parse_image_url("data:image/png;base64,QUJD", "p").unwrap(),
                ImageSource::Base64 {
                    media_type: "image/png".into(),
                    data: "QUJD".into()
                }
            );
        }

        #[test]
        fn passes_http_urls_through() {
            let url = "HTTPS://example.invalid/a.png";
            assert_eq!(
                super::super::parse_image_url(url, "p").unwrap(),
                ImageSource::Url(url.into())
            );
        }

        #[test]
        fn refuses_other_schemes_and_bad_data() {
            [
                "file:///etc/passwd",
                "ftp://x/y",
                "data:image/png,QUJD",
                "data:text/plain;base64,QUJD",
            ]
            .iter()
            .chain(&["data:image/png;base64,@@@", "data:image/png;base64"])
            .for_each(|url| {
                assert!(super::super::parse_image_url(url, "p").is_err(), "{url}");
            });
        }
    }

    mod refuse_unless_neutral {
        use super::*;

        #[test]
        fn accepts_absent_null_and_neutral_values() {
            let value = object(&json!({"a": 0, "b": null, "c": 1}));
            let neutral = [json!(0)];
            let check = |key| super::super::refuse_unless_neutral(&value, (key, &neutral, "why"));
            assert!(check("a").is_ok());
            assert!(check("b").is_ok());
            assert!(check("absent").is_ok());
            assert!(check("c").is_err());
        }
    }
}
