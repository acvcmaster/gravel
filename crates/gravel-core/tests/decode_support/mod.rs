//! The reference's streams and expert choices for the text that the decode tests run.
//!
//! The streams are the ones the tests of `gravel-kernels` keep in cargo's temporary directory
//! (`dense_support`). Run `parity_hyper` there once to make them.

#![allow(dead_code, reason = "each test binary uses a part of this")]

use gravel_kernels::fixture::bf16_bits_to_f32;
use gravel_model::reference::{
    GatedResidual, Gdn, Moe, Nvfp4Weights, Ple, Precision, Qsa, QsaState, Rope, Shape, Weights,
};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};
use std::path::{Path, PathBuf};

/// Tokens of the text.
pub const TOKENS: usize = 16;
/// Values of a stream vector.
pub const WIDTH: usize = 8192;
/// The text of `dense_support`.
const TEXT: &str = "The river had been rising for three days before anyone in the village thought to \
move the grain. By the time the old miller walked up";
/// The prefix of the text decoder's tensors.
const PREFIX: &str = "model.language_model.";

/// The directory of the pack, the checkpoints and the reference logits.
pub fn models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The checkpoint: `GRAVEL_TEST_CHECKPOINT`, a directory in `models/`, or the `RadixArk` one.
pub fn checkpoint() -> PathBuf {
    models().join(
        std::env::var("GRAVEL_TEST_CHECKPOINT")
            .unwrap_or_else(|_| "Qwen4-35B-A3B-NVFP4".to_owned()),
    )
}

/// The pack: `GRAVEL_TEST_PACK`, a file in `models/`, or the one made from the `RadixArk` checkpoint.
pub fn pack_path() -> PathBuf {
    models().join(
        std::env::var("GRAVEL_TEST_PACK").unwrap_or_else(|_| "qwen4-35b-a3b.gravel".to_owned()),
    )
}

/// The tokenizer.
pub fn tokenizer() -> Tokenizer {
    // The pack carries the same files, for machines without the checkpoint.
    let read = |name: &str| {
        let file = checkpoint().join(name);
        if file.exists() {
            return std::fs::read(file).unwrap();
        }

        let pack = gravel_model::pack::Pack::open(&pack_path()).unwrap();
        let location = pack
            .tensor((gravel_model::pack::SectionKind::Blobs, name))
            .unwrap();
        let mut bytes = vec![0; usize::try_from(location.range.length).unwrap()];
        pack.read((location.range.offset, &mut bytes)).unwrap();
        bytes
    };
    Tokenizer::load(TokenizerAssets {
        tiktoken_model: &read("tiktoken.model"),
        tokenizer_config: &read("tokenizer_config.json"),
    })
    .unwrap()
}

/// The token ids of the text.
pub fn tokens() -> Vec<u32> {
    tokenizer().encode_text(TEXT)[..TOKENS].to_vec()
}

/// Values of one token's choices in the cache: 256 logits, 8 experts and whether there was a tie.
const CHOICE_VALUES: usize = 256 + 8 + 1;

/// What the reference's router saw and chose for one token.
#[derive(Clone, Debug)]
pub struct Choice {
    /// BF16 router logits.
    pub logits: Vec<u16>,
    /// The experts, ascending.
    pub experts: Vec<u16>,
    /// Whether another expert had the same logit as the last one chosen.
    pub tied: bool,
}

/// A BF16 value's place among all of them, so that neighbours differ by 1.
fn ordinal(bits: u16) -> i32 {
    let magnitude = i32::from(bits & 0x7fff);
    if bits & 0x8000 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

impl Choice {
    /// For each expert that only the reference chose, and each that only `chosen` has, the lead of the
    /// first in BF16 steps of the reference's logits, smallest first. Empty if the choices are equal.
    pub fn gaps(&self, chosen: &[u16]) -> Vec<i32> {
        let mut gaps: Vec<i32> = self
            .experts
            .iter()
            .filter(|expert| !chosen.contains(expert))
            .flat_map(|lost| {
                chosen
                    .iter()
                    .filter(|expert| !self.experts.contains(expert))
                    .map(move |won| {
                        let logit = |expert: &u16| ordinal(self.logits[usize::from(*expert)]);
                        logit(lost) - logit(won)
                    })
            })
            .collect();
        gaps.sort_unstable();
        gaps
    }
}

/// The reference's streams.
pub struct Reference {
    /// BF16 bits, `[TOKENS][41][8192]`: the embedding, then every layer's output.
    streams: Vec<u16>,
}

impl Reference {
    /// Reads them.
    pub fn open() -> Self {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("reference_streams.bf16");
        let bytes = std::fs::read(&path).expect("run parity_hyper first, it writes the streams");
        assert_eq!(bytes.len(), TOKENS * 41 * WIDTH * 2);
        let (pairs, _) = bytes.as_chunks::<2>();
        Self {
            streams: pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect(),
        }
    }

    /// The streams of a token entering `layer`, or leaving the last one for 40.
    pub fn at(&self, (token, layer): (usize, usize)) -> &[u16] {
        &self.streams[(token * 41 + layer) * WIDTH..][..WIDTH]
    }

    /// The streams entering a layer for some tokens, one after the other.
    pub fn window(&self, (tokens, layer): (std::ops::Range<usize>, usize)) -> Vec<u16> {
        tokens
            .flat_map(|token| self.at((token, layer)).to_vec())
            .collect()
    }

    /// A token's streams as numbers.
    fn values(&self, at: (usize, usize)) -> Vec<f32> {
        self.at(at)
            .iter()
            .map(|bits| bf16_bits_to_f32(*bits))
            .collect()
    }

    /// The choices of a layer for each token of the text, from the cache if [`Self::replay`] has run
    /// before.
    pub fn choices(&self, (layer, tokens): (usize, &[u32])) -> Vec<Choice> {
        let path =
            Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("reference_choices_{layer}.u16"));
        let bytes = std::fs::read(&path).unwrap_or_else(|_| {
            let bytes: Vec<u8> = self
                .replay((layer, tokens))
                .iter()
                .flat_map(|choice| {
                    let tied = u16::from(choice.tied);
                    [&choice.logits[..], &choice.experts, &[tied]].concat()
                })
                .flat_map(u16::to_le_bytes)
                .collect();
            std::fs::write(&path, &bytes).unwrap();
            bytes
        });
        assert_eq!(
            bytes.len(),
            TOKENS * CHOICE_VALUES * 2,
            "stale {}",
            path.display()
        );
        let (pairs, _) = bytes.as_chunks::<2>();
        let values: Vec<u16> = pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect();
        values
            .chunks(CHOICE_VALUES)
            .map(|values| Choice {
                logits: values[..256].to_vec(),
                experts: values[256..264].to_vec(),
                tied: values[264] != 0,
            })
            .collect()
    }

    /// Replays a layer with the reference's blocks, on the streams that entered it. Checks that the replay
    /// ends in the stored streams, bit for bit, and that the logits computed here lead to the same choice.
    fn replay(&self, (layer, tokens): (usize, &[u32])) -> Vec<Choice> {
        let root = checkpoint();
        let shape = Shape::from_dir(&root).unwrap();
        let weights = Nvfp4Weights::open((&root, &shape)).unwrap();
        let source: &dyn Weights = &weights;
        let name = format!("{PREFIX}layers.{layer}");
        let mix = |suffix: &str| {
            GatedResidual::load((source, &format!("{name}.{suffix}"), &shape, true)).unwrap()
        };
        let (before, around) = (mix("attn_hyper_connection"), mix("mlp_hyper_connection"));
        let moe = Moe::load((source, &format!("{name}.mlp"), layer, &shape)).unwrap();
        let router = source.tensor(&format!("{name}.mlp.gate.weight")).unwrap();
        let rope = Rope::new((shape.rope_theta, shape.rope_dim, shape.precision));
        let ple = (layer == shape.ple_layer)
            .then(|| Ple::load((source, &format!("{name}.ple"), &shape)).unwrap());
        let mut ple_state = ple.as_ref().map(Ple::new_state);
        let gdn = shape.is_gdn[layer]
            .then(|| Gdn::load((source, &format!("{name}.linear_attn"), &shape)).unwrap());
        let mut gdn_state = gdn.as_ref().map(Gdn::new_state);
        let qsa = (!shape.is_gdn[layer])
            .then(|| Qsa::load((source, &format!("{name}.self_attn"), &shape)).unwrap());
        let mut qsa_state = QsaState::default();
        (0..tokens.len())
            .map(|token| {
                let mut streams = self.values((token, layer));
                if let (Some(ple), Some(state)) = (&ple, &mut ple_state) {
                    let addition = ple
                        .forward((source, state, &streams, tokens[token]))
                        .unwrap();
                    streams = ple.sum((&streams, &addition));
                }

                let mixed = before.forward(&streams);
                let output = match (&gdn, &mut gdn_state, &qsa) {
                    (Some(gdn), Some(state), _) => gdn.forward((state, &mixed.mixed)),
                    (_, _, Some(qsa)) => {
                        qsa.forward((&mut qsa_state, &mixed.mixed, &rope.at(token)))
                            .0
                    }
                    _ => unreachable!("a layer is GDN or QSA"),
                };
                let streams = before.inject((&streams, &output, &mixed.injection));
                let mixed = around.forward(&streams);
                let routing = moe.route(&mixed.mixed);
                let output = moe.forward((source, &routing, &mixed.mixed)).unwrap();
                let after = around.inject((&streams, &output, &mixed.injection));
                assert!(
                    after == self.values((token, layer + 1)),
                    "the replay of layer {layer} differs from the stored run at token {token}"
                );
                let logits: Vec<u16> = router
                    .data
                    .chunks(router.shape[1])
                    .map(|row| {
                        let products = row.iter().zip(&mixed.mixed);
                        let sum = products.map(|(w, x)| f64::from(*w) * f64::from(*x)).sum();
                        (Precision::Bf16.round_exact(sum).to_bits() >> 16) as u16
                    })
                    .collect();
                let mut experts: Vec<u16> = routing
                    .selected
                    .iter()
                    .map(|(expert, _)| *expert as u16)
                    .collect();
                experts.sort_unstable();
                let mut ranked: Vec<u16> = (0..256).collect();
                ranked.sort_by_key(|expert| -ordinal(logits[usize::from(*expert)]));
                ranked.truncate(8);
                ranked.sort_unstable();
                assert_eq!(ranked, experts, "layer {layer} token {token}");
                Choice {
                    logits,
                    experts,
                    tied: routing.tied,
                }
            })
            .collect()
    }
}

/// `|a - b| / |b|` over all values, and the share of values that differ.
pub fn distance((left, right): (&[u16], &[u16])) -> (f64, f64) {
    let value = |bits: &u16| f64::from(bf16_bits_to_f32(*bits));
    let (mut error, mut size, mut differing) = (0.0, 0.0, 0);
    for (a, b) in left.iter().zip(right) {
        error += (value(a) - value(b)).powi(2);
        size += value(b).powi(2);
        differing += usize::from(a != b);
    }

    ((error / size).sqrt(), differing as f64 / left.len() as f64)
}
