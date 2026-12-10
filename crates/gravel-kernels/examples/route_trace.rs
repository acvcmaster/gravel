//! Traces the real router: which experts each layer selects for real text, on the real weights.
//!
//! Slow (about 10 s per token and 10 GB of RAM). Run in release mode:
//! `cargo run --release -p gravel-kernels --example route_trace -- OUTPUT_DIR [TOKENS]`.
//! Writes `routing.jsonl`, one line per token, appended as it goes, so a partial run is usable. The
//! tokens are fixed text fed one by one, not generated, so a rerun traces the same sequence; `top1`
//! records what the model would have predicted next, as a check that it is working.

#![allow(clippy::unwrap_used, reason = "a measurement tool fails by panicking")]

use gravel_model::reference::{Nvfp4Weights, ReferenceModel, Shape};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// Ordinary prose.
const PROSE: &str = "The river had been rising for three days before anyone in the village thought to \
move the grain. By the time the old miller walked up from the lower fields, the water was already \
across the road, brown and quick, carrying branches and a broken fence. He stood for a while at the \
edge of it, looking at the bridge, and then went to find his sister, who had always known what to do \
when things went wrong. She was in the kitchen, peeling potatoes as if nothing in the world had \
changed, and she did not look up when he came in.";

/// Ordinary code.
const CODE: &str = "use std::collections::HashMap;\n\n/// Counts how often each word appears in a text.\n\
pub fn word_counts(text: &str) -> HashMap<String, usize> {\n    let mut counts = HashMap::new();\n    \
for word in text.split_whitespace() {\n        let key = word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();\n        \
if key.is_empty() {\n            continue;\n        }\n\n        *counts.entry(key).or_insert(0) += 1;\n    }\n\n    \
counts\n}\n\n#[cfg(test)]\nmod tests {\n    use super::word_counts;\n\n    #[test]\n    fn counts_words_ignoring_case() {\n        \
let counts = word_counts(\"The cat saw the dog.\");\n        assert_eq!(counts[\"the\"], 2);\n    }\n}\n";

/// Traces one text.
fn trace(model: &ReferenceModel, (name, tokens, output): (&str, &[u32], &mut File)) {
    let mut state = model.new_state();
    state.enable_trace();
    for (position, token) in tokens.iter().enumerate() {
        let logits = model.step((&mut state, *token)).unwrap();
        let top1 = logits
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map_or(0, |(index, _)| index);
        let routing = &state.trace().unwrap().routing;
        let line = serde_json::json!({
            "sequence": name,
            "position": position,
            "token": token,
            "top1": top1,
            "routing": routing,
        });
        writeln!(output, "{line}").unwrap();
        output.flush().unwrap();
    }
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let output_dir = PathBuf::from(arguments.next().unwrap());
    let tokens: usize = arguments.next().map_or(64, |text| text.parse().unwrap());
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-NVFP4");
    let vocabulary = fs::read(root.join("tiktoken.model")).unwrap();
    let config = fs::read(root.join("tokenizer_config.json")).unwrap();
    let tokenizer = Tokenizer::load(TokenizerAssets {
        tiktoken_model: &vocabulary,
        tokenizer_config: &config,
    })
    .unwrap();
    let shape = Shape::from_dir(&root).unwrap();
    let weights = Nvfp4Weights::open((&root, &shape)).unwrap();
    let model = ReferenceModel::load((Box::new(weights), shape)).unwrap();
    fs::create_dir_all(&output_dir).unwrap();
    let mut output = File::create(output_dir.join("routing.jsonl")).unwrap();
    for (name, text) in [("prose", PROSE), ("code", CODE)] {
        let ids = tokenizer.encode_text(text);
        assert!(ids.len() >= tokens, "{name} has only {} tokens", ids.len());
        trace(&model, (name, &ids[..tokens], &mut output));
    }
}
