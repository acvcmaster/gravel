//! Writes `tiktoken.model`, the tokenizer file that the engine reads, from the vocabulary of a `tokenizer.json`.
//!
//! The MLX checkpoint has no `tiktoken.model`, only Hugging Face's byte-level BPE `tokenizer.json` of the same tokenizer.
//! `tiktoken.model` is that vocabulary written another way: one line per token in id order, the token's bytes in
//! base64, a space, its id, and CRLF. Checked on 2026-12-16: from `mlx-community/Qwen4-35B-A3B-4bit`'s `tokenizer.json`
//! this gives the NVFP4 checkpoint's `tiktoken.model` byte for byte (4,827,458 bytes).

use serde_json::Value;

/// The 64 characters of base64, standard alphabet.
const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes bytes in base64 with padding.
fn base64(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let word = chunk.iter().enumerate().fold(0u32, |word, (index, byte)| {
            word | u32::from(*byte) << (16 - 8 * index)
        });
        for index in 0..4 {
            let character = if index <= chunk.len() {
                char::from(BASE64[(word >> (18 - 6 * index)) as usize & 63])
            } else {
                '='
            };
            out.push(character);
        }
    }

    out
}

/// The byte that each character of GPT-2's byte-level alphabet stands for.
fn byte_of_char() -> std::collections::HashMap<char, u8> {
    let printable = |byte: u8| matches!(byte, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    let mut next = 256u32;
    (0..=255u8)
        .map(|byte| {
            let code = if printable(byte) {
                u32::from(byte)
            } else {
                next += 1;
                next - 1
            };
            (char::from_u32(code).unwrap_or('\0'), byte)
        })
        .collect()
}

/// `tiktoken.model` from the text of a `tokenizer.json` whose model is byte-level BPE, or the reason it cannot be made.
///
/// # Errors
///
/// If the text is not JSON, has no `model.vocab` object, a token holds a character outside the byte-level alphabet, or the
/// ids are not exactly `0..count`.
pub(super) fn from_tokenizer_json(text: &str) -> Result<Vec<u8>, String> {
    let root: Value = serde_json::from_str(text).map_err(|error| format!("not JSON: {error}"))?;
    let vocab = root
        .pointer("/model/vocab")
        .and_then(Value::as_object)
        .ok_or("no model.vocab object")?;
    let bytes_of = byte_of_char();
    let mut tokens: Vec<Option<Vec<u8>>> = vec![None; vocab.len()];
    for (token, id) in vocab {
        let id = id
            .as_u64()
            .and_then(|id| usize::try_from(id).ok())
            .filter(|id| *id < tokens.len())
            .ok_or_else(|| {
                format!(
                    "token {token:?} has the id {id}, outside 0..{}",
                    tokens.len()
                )
            })?;
        let bytes = token
            .chars()
            .map(|character| bytes_of.get(&character).copied())
            .collect::<Option<Vec<u8>>>()
            .ok_or_else(|| format!("token {token:?} is not in the byte-level alphabet"))?;
        if tokens[id].replace(bytes).is_some() {
            return Err(format!("two tokens have the id {id}"));
        }
    }

    let mut out = Vec::with_capacity(vocab.len() * 20);
    for (id, bytes) in tokens.iter().enumerate() {
        let bytes = bytes
            .as_ref()
            .ok_or_else(|| format!("no token has the id {id}"))?;
        out.extend_from_slice(format!("{} {id}\r\n", base64(bytes)).as_bytes());
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{base64, from_tokenizer_json};

    mod encoding {
        use super::base64;

        #[test]
        fn matches_the_published_vectors() {
            for (plain, encoded) in [
                ("", ""),
                ("f", "Zg=="),
                ("fo", "Zm8="),
                ("foo", "Zm9v"),
                ("foob", "Zm9vYg=="),
                ("fooba", "Zm9vYmE="),
                ("foobar", "Zm9vYmFy"),
            ] {
                assert_eq!(base64(plain.as_bytes()), encoded);
            }
        }
    }

    mod tiktoken {
        use super::from_tokenizer_json;

        #[test]
        fn writes_bytes_in_id_order_and_maps_the_byte_level_alphabet() {
            // "Ġ" is the space, "!" itself.
            let json = r#"{"model": {"vocab": {"Ġa": 1, "!": 0}}}"#;
            assert_eq!(
                from_tokenizer_json(json).unwrap(),
                b"IQ== 0\r\nIGE= 1\r\n".to_vec()
            );
        }

        #[test]
        fn refuses_holes_and_foreign_characters() {
            assert!(from_tokenizer_json(r#"{"model": {"vocab": {"a": 1}}}"#).is_err());
            assert!(from_tokenizer_json(r#"{"model": {"vocab": {"€": 0}}}"#).is_err());
        }
    }
}
