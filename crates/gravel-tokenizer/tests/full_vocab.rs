//! The golden checks on the real vocabulary, and a large differential set.
//!
//! Run explicitly, after `tools/tokenizer-golden/gen.py`:
//! `cargo test -p gravel-tokenizer --release --test full_vocab -- --ignored`

#![allow(clippy::unwrap_used, reason = "tests fail by panicking")]

mod common;

use std::io::BufRead as _;
use std::path::PathBuf;

use common::{array, conversation, field, fixture, fixture_path, id_list, text};
use gravel_tokenizer::{JsonValue, Tokenizer, TokenizerAssets};

/// Returns a path from the repository root.
fn repo_path(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(relative)
}

/// Loads the tokenizer from the real `tiktoken.model`, given by `GRAVEL_TIKTOKEN_MODEL`, or from
/// the checkpoint in `models/`.
fn full_tokenizer() -> Tokenizer {
    let path = std::env::var_os("GRAVEL_TIKTOKEN_MODEL").map_or_else(
        || repo_path("models/Qwen4-35B-A3B-NVFP4/tiktoken.model"),
        PathBuf::from,
    );
    let vocab = std::fs::read(path).unwrap();
    let config = std::fs::read(fixture_path("tokenizer_config.json")).unwrap();
    Tokenizer::load(TokenizerAssets {
        tiktoken_model: &vocab,
        tokenizer_config: &config,
    })
    .unwrap()
}

#[test]
#[ignore = "needs the real tiktoken.model from the checkpoint"]
fn fixtures_hold_on_the_full_vocabulary() {
    let tokenizer = full_tokenizer();
    let encode = fixture("encode.json");
    for case in array(field(&encode, "cases")) {
        let input = text(case, "text");
        let got = if field(case, "allow_special") == &JsonValue::Bool(true) {
            tokenizer.encode_control(input)
        } else {
            tokenizer.encode_text(input)
        };
        assert_eq!(got, id_list(field(case, "ids")), "{input:?}");
    }

    let chat = fixture("chat.json");
    for case in array(field(&chat, "cases")) {
        if case.get("error").is_none() {
            let ids = tokenizer.render_prompt(&conversation(case)).unwrap().ids;
            assert_eq!(ids, id_list(field(case, "ids")), "{}", text(case, "name"));
        }
    }
}

#[test]
#[ignore = "needs the real tiktoken.model from the checkpoint"]
fn the_opening_of_a_call_does_not_depend_on_what_follows() {
    let tokenizer = full_tokenizer();
    for name in [
        "bash",
        "get_weather",
        "look",
        "f",
        "a.b-c",
        "mcp__server__tool",
        "ends_",
        "x1",
        "東京",
        "getWeather2",
        "read_file",
        "web-search",
        "A",
    ] {
        let opening = tokenizer.call_opening(name).unwrap();
        let header = tokenizer.encode_control("<tool_call>\n");
        let body = opening.strip_prefix(header.as_slice()).unwrap();
        for rest in [
            "</function>\n",
            "<parameter=city>\nParis\n</parameter>\n</function>\n",
        ] {
            let whole = tokenizer.encode_text(&format!("<function={name}>\n{rest}"));
            assert!(whole.starts_with(body), "{name}");
            assert_eq!(whole[body.len()..], tokenizer.encode_text(rest), "{name}");
        }
    }
}

#[test]
#[ignore = "needs the real tiktoken.model and target/tokenizer-golden/diff.jsonl"]
fn differential_set_equals_official_tiktoken() {
    let tokenizer = full_tokenizer();
    let file = std::fs::File::open(repo_path("target/tokenizer-golden/diff.jsonl")).unwrap();
    let mut compared = 0_u64;
    for line in std::io::BufReader::new(file).lines() {
        let case = JsonValue::parse(&line.unwrap()).unwrap();
        let input = text(&case, "t");
        let got = if field(&case, "s") == &JsonValue::Bool(true) {
            tokenizer.encode_control(input)
        } else {
            tokenizer.encode_text(input)
        };
        assert_eq!(got, id_list(field(&case, "ids")), "{input:?}");
        compared += 1;
    }

    assert!(compared > 80_000, "only {compared} cases");
}
