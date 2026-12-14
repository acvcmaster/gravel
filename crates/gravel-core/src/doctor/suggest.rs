//! Picks a configuration that loads, from what the checks found. Nothing here reads the machine.

use gravel_kernels::dense::WeightFormat;
use gravel_model::geometry::EXPERTS_TOTAL;

use crate::backend::PeerOptions;
use crate::decode::{EngineConfig, plan_card};

/// Contexts that differ from what was asked are multiples of this.
const CONTEXT_STEP: usize = 1024;
/// What the driver takes of the card while the experts are pinned in RAM, which the engine does before it plans. On the
/// 5070 the engine found room for 21 experts less than without it, or 36 MiB.
const PINNING: usize = 64 << 20;
/// Memory that a configuration at the limit leaves free, because other programs may take some until it is used.
const SLACK: usize = 256 << 20;

/// What was read of a card that has the right architecture and loads the kernels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardFacts {
    /// Its number in CUDA.
    pub ordinal: u32,
    /// Its name.
    pub name: String,
    /// The width of its memory bus, in bits.
    pub bus_width: u32,
    /// Its streaming multiprocessors.
    pub sms: u32,
    /// Bytes free with the kernels loaded.
    pub free: usize,
}

/// A value of an option, and whether the user chose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Asked<T> {
    /// The user's value, or the default.
    pub value: T,
    /// Whether it is the user's.
    pub fixed: bool,
}

impl<T> Asked<T> {
    /// Takes the user's value, or the default.
    pub fn or_default((given, default): (Option<T>, T)) -> Self {
        Self {
            fixed: given.is_some(),
            value: given.unwrap_or(default),
        }
    }

    /// Where the value comes from.
    const fn source(&self) -> &'static str {
        if self.fixed {
            "as asked"
        } else {
            "the default"
        }
    }
}

/// What the configuration should be like.
#[derive(Clone, Copy, Debug)]
pub struct Wish<'a> {
    /// The user's card, if there is a choice of it.
    pub card: Option<u32>,
    /// Tokens of context.
    pub context: Asked<usize>,
    /// How dense weights are stored.
    pub format: Asked<WeightFormat>,
    /// Everything else about the engine.
    pub base: &'a EngineConfig,
    /// The second card, if there is one. It stays what it is.
    pub peer: Option<&'a PeerOptions>,
}

/// A configuration that loads. An option that the engine gets later is a new field here, and the command line that
/// is made of it then has to write it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    /// The card.
    pub card: u32,
    /// Tokens of context.
    pub context: usize,
    /// How dense weights are stored.
    pub format: WeightFormat,
    /// How many experts the card then holds.
    pub experts: usize,
}

/// What to run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Suggestion {
    /// What was asked for works.
    AsAsked {
        /// The configuration.
        choice: Choice,
        /// Why each option has its value.
        reasons: Vec<String>,
    },
    /// What was asked for does not fit, and this is the nearest that does.
    Different {
        /// The configuration.
        choice: Choice,
        /// What does not fit and what was changed.
        change: String,
        /// Why each option has its value.
        reasons: Vec<String>,
    },
    /// Nothing can work before these are fixed.
    Nothing {
        /// What to fix.
        fix: Vec<String>,
    },
}

/// The name of a format on the command line.
#[must_use]
pub const fn format_name(format: WeightFormat) -> &'static str {
    match format {
        WeightFormat::Bf16 => "bf16",
        WeightFormat::Int8Rows => "int8",
    }
}

/// How many experts a card holds with a configuration, or why it does not fit. This is the engine's own plan.
///
/// # Errors
///
/// Fails with the numbers if it does not fit.
pub fn experts(
    (free, context, format): (usize, usize, WeightFormat),
    base: &EngineConfig,
) -> Result<usize, crate::decode::PlanError> {
    let config = EngineConfig {
        format,
        context,
        ..base.clone()
    };
    let plan = plan_card((free.saturating_sub(PINNING), &config))?;
    let spares = 2 * config.copies_per_window;
    Ok(plan.slots.saturating_sub(spares).min(EXPERTS_TOTAL))
}

/// Makes a choice, if it fits.
fn choose(
    (card, context, format): (&CardFacts, usize, WeightFormat),
    base: &EngineConfig,
) -> Option<Choice> {
    experts((card.free, context, format), base)
        .ok()
        .map(|experts| Choice {
            card: card.ordinal,
            context,
            format,
            experts,
        })
}

/// The choice with the most context up to a limit that leaves [`SLACK`], if there is one.
fn largest(
    (card, limit, format): (&CardFacts, usize, WeightFormat),
    base: &EngineConfig,
) -> Option<Choice> {
    let free = card.free.saturating_sub(SLACK);
    let fits = |steps: usize| experts((free, steps * CONTEXT_STEP, format), base).is_ok();
    // The memory a context takes only grows with it.
    let (mut low, mut high) = (0, limit / CONTEXT_STEP + 1);
    while high - low > 1 {
        let middle = usize::midpoint(low, high);
        if fits(middle) {
            low = middle;
        } else {
            high = middle;
        }
    }

    (low > 0)
        .then(|| choose((card, low * CONTEXT_STEP, format), base))
        .flatten()
}

/// Sorts cards, the one to prefer first. Decoding mostly waits for memory, so the width of the bus decides, and then the
/// number of SMs. The amount of memory does not: a slow card can have more of it.
fn ranked(cards: &[CardFacts]) -> Vec<&CardFacts> {
    let mut ranked: Vec<_> = cards.iter().collect();
    ranked.sort_by_key(|card| (std::cmp::Reverse((card.bus_width, card.sms)), card.ordinal));
    ranked
}

/// Why this card.
fn card_reason((card, ranked, wish): (u32, &[&CardFacts], &Wish<'_>)) -> String {
    let find = |ordinal| ranked.iter().find(|card| card.ordinal == ordinal);
    let start = find(card).map_or_else(
        || format!("card {card}"),
        |facts| format!("card {card}, {}", facts.name),
    );
    if wish.card.is_some() {
        return format!("{start}: as asked");
    }

    match ranked {
        [_] => format!("{start}: the only one that can run the model"),
        [best, ..] if best.ordinal != card => {
            format!(
                "{start}: card {} would be faster, but the configuration does not fit it",
                best.ordinal
            )
        }
        [best, next, ..] if best.bus_width > next.bus_width => format!(
            "{start}: it has the widest memory bus, {} bits against {}, and decoding mostly waits for memory",
            best.bus_width, next.bus_width
        ),
        [best, next, ..] if best.sms > next.sms => format!(
            "{start}: its memory bus is as wide as the next card's and it has more SMs, {} against {}",
            best.sms, next.sms
        ),
        _ => format!("{start}: the first of equal cards"),
    }
}

/// Why each option of a choice has its value.
fn reasons((choice, ranked, wish): (&Choice, &[&CardFacts], &Wish<'_>)) -> Vec<String> {
    let context = if choice.context == wish.context.value {
        wish.context.source()
    } else {
        "the most that fits with 256 MiB to spare"
    };
    let format = if choice.format == wish.format.value {
        wish.format.source()
    } else {
        "bf16 does not fit"
    };
    let mut reasons = vec![
        card_reason((choice.card, ranked, wish)),
        format!(
            "context {}: {context}. The card then holds {} of {EXPERTS_TOTAL} experts, and RAM the others",
            choice.context, choice.experts
        ),
        format!("weights {}: {format}", format_name(choice.format)),
    ];
    if choice.format == WeightFormat::Bf16 {
        reasons.push(
            "--dense int8 is faster, but its effect on the answers has not been measured yet"
                .to_owned(),
        );
    }

    if choice.format == WeightFormat::Int8Rows {
        reasons.push("the effect of int8 on the answers has not been measured yet".to_owned());
    }

    reasons
}

/// The nearest configuration to one that fits no card: first with less context, then with int8 weights if the user
/// did not choose them.
fn nearest((ranked, wish): (&[&CardFacts], &Wish<'_>)) -> Option<Choice> {
    let most = |format| {
        // The first of those with the same context wins, because it is the faster card.
        ranked
            .iter()
            .filter_map(|card| largest((card, wish.context.value, format), wish.base))
            .reduce(|best, next| {
                if next.context > best.context {
                    next
                } else {
                    best
                }
            })
    };
    most(wish.format.value).or_else(|| {
        (!wish.format.fixed && wish.format.value != WeightFormat::Int8Rows)
            .then(|| most(WeightFormat::Int8Rows))
            .flatten()
    })
}

/// Picks what to run.
///
/// `cards` are those that can run the model at all, only the user's if there is one, and `fix` is everything else that
/// is in the engine's way.
#[must_use]
pub fn suggest((cards, wish, mut fix): (&[CardFacts], &Wish<'_>, Vec<String>)) -> Suggestion {
    let ranked = ranked(cards);
    if ranked.is_empty() {
        fix.push(wish.card.map_or_else(
            || "no card can run the model".to_owned(),
            |card| format!("card {card} cannot run the model"),
        ));
    }

    if !fix.is_empty() {
        return Suggestion::Nothing { fix };
    }

    let asked = (wish.context.value, wish.format.value);
    let found = ranked
        .iter()
        .find_map(|card| choose((card, asked.0, asked.1), wish.base));
    if let Some(choice) = found {
        return Suggestion::AsAsked {
            reasons: reasons((&choice, &ranked, wish)),
            choice,
        };
    }

    let Some(choice) = nearest((&ranked, wish)) else {
        let fix = ranked
            .iter()
            .map(|card| {
                format!(
                    "card {} has too little free memory for any context: stop what else uses it",
                    card.ordinal
                )
            })
            .collect();
        return Suggestion::Nothing { fix };
    };
    let mut reasons = reasons((&choice, &ranked, wish));
    let int8 = WeightFormat::Int8Rows;
    let rounded = !wish.format.fixed
        && choice.format != int8
        && ranked
            .iter()
            .any(|card| choose((card, asked.0, int8), wish.base).is_some());
    if rounded {
        reasons.push(format!("context {} would fit with --dense int8", asked.0));
    }

    let change = format!(
        "context {} ({}) with {} weights ({}) does not fit {}. This has context {} and {} weights instead",
        asked.0,
        wish.context.source(),
        format_name(asked.1),
        wish.format.source(),
        match wish.card {
            Some(card) => format!("card {card}"),
            None => "any card".to_owned(),
        },
        choice.context,
        format_name(choice.format),
    );
    Suggestion::Different {
        choice,
        change,
        reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One GiB.
    const GIB: usize = 1 << 30;

    /// A card with a narrow bus and much memory, and one with a wide bus and little.
    fn cards() -> [CardFacts; 2] {
        let card = |ordinal, (bus_width, sms, free)| CardFacts {
            ordinal,
            name: format!("card of {bus_width} bits"),
            bus_width,
            sms,
            free,
        };
        [card(0, (128, 36, 15 * GIB)), card(1, (192, 50, 11 * GIB))]
    }

    /// An engine with the prompt path.
    fn base() -> &'static EngineConfig {
        static BASE: std::sync::LazyLock<EngineConfig> =
            std::sync::LazyLock::new(|| EngineConfig {
                prompt: Some(crate::decode::PromptSize {
                    chunk: 512,
                    pass: 4096,
                    ring: 288,
                    shortest: 320,
                    fp4: false,
                }),
                ..EngineConfig::new(32_768)
            });
        &BASE
    }

    /// Nothing but defaults.
    fn wish() -> Wish<'static> {
        Wish {
            card: None,
            context: Asked::or_default((None, 32_768)),
            format: Asked::or_default((None, WeightFormat::Bf16)),
            base: base(),
            peer: None,
        }
    }

    /// The choice, which must be what was asked.
    fn as_asked((cards, wish): (&[CardFacts], &Wish<'_>)) -> (Choice, String) {
        match suggest((cards, wish, Vec::new())) {
            Suggestion::AsAsked { choice, reasons } => (choice, reasons.join("\n")),
            other => panic!("{other:?}"),
        }
    }

    /// The choice, which must differ from what was asked.
    fn different((cards, wish): (&[CardFacts], &Wish<'_>)) -> (Choice, String) {
        match suggest((cards, wish, Vec::new())) {
            Suggestion::Different { choice, change, .. } => (choice, change),
            other => panic!("{other:?}"),
        }
    }

    mod suggest {
        use super::*;

        #[test]
        fn prefers_the_wide_bus_over_the_larger_memory() {
            let (choice, reasons) = as_asked((&cards(), &wish()));
            let found = (choice.card, choice.context, choice.format);
            assert_eq!(found, (1, 32_768, WeightFormat::Bf16));
            assert!(reasons.contains("192 bits against 128"), "{reasons}");
            assert!(reasons.contains("context 32768: the default"), "{reasons}");
            assert!(reasons.contains("has not been measured"), "{reasons}");
        }

        #[test]
        fn counts_the_sms_if_the_buses_are_equal() {
            let mut cards = cards();
            cards[0].bus_width = 192;
            assert_eq!(as_asked((&cards, &wish())).0.card, 1);
            cards[0].sms = 50;
            let (choice, reasons) = as_asked((&cards, &wish()));
            assert_eq!(choice.card, 0);
            assert!(reasons.contains("equal cards"), "{reasons}");
        }

        #[test]
        fn plans_with_everything_else_that_was_asked_for() {
            let held = |base: &EngineConfig| {
                let found = experts((11 * GIB, 32_768, WeightFormat::Bf16), base);
                found.unwrap()
            };
            let several = EngineConfig {
                sequences: 4,
                ..base().clone()
            };
            let lost = held(base()) - held(&several);
            assert!((1200..1400).contains(&lost), "{lost}");
        }

        #[test]
        fn takes_the_only_card() {
            let (choice, reasons) = as_asked((&cards()[..1], &wish()));
            assert_eq!(choice.card, 0);
            assert!(reasons.contains("the only one"), "{reasons}");
        }

        #[test]
        fn names_what_to_fix_if_nothing_can_work() {
            let fix = |cards: &[CardFacts], fix: &[&str]| {
                let fix = fix.iter().map(|text| (*text).to_owned()).collect();
                match suggest((cards, &wish(), fix)) {
                    Suggestion::Nothing { fix } => fix.join("\n"),
                    other => panic!("{other:?}"),
                }
            };
            assert_eq!(fix(&[], &[]), "no card can run the model");
            assert_eq!(fix(&cards(), &["ram"]), "ram");
            let mut full = cards();
            for card in &mut full {
                card.free = GIB;
            }
            assert!(fix(&full, &[]).contains("card 0 has too little free memory"));
        }

        #[test]
        fn keeps_everything_the_user_chose() {
            let asked = Wish {
                card: Some(0),
                context: Asked::or_default((Some(5000), 32_768)),
                format: Asked::or_default((Some(WeightFormat::Int8Rows), WeightFormat::Bf16)),
                ..wish()
            };
            let (choice, reasons) = as_asked((&cards()[..1], &asked));
            let found = (choice.card, choice.context, choice.format);
            assert_eq!(found, (0, 5000, WeightFormat::Int8Rows));
            assert_eq!(reasons.matches("as asked").count(), 3, "{reasons}");
        }

        #[test]
        fn takes_the_slower_card_if_only_that_holds_what_was_asked() {
            let large = Wish {
                context: Asked::or_default((Some(262_144), 32_768)),
                ..wish()
            };
            let mut cards = cards();
            cards[1].free = 9 * GIB;
            let (choice, reasons) = as_asked((&cards, &large));
            assert_eq!((choice.card, choice.context), (0, 262_144));
            assert!(reasons.contains("card 1 would be faster"), "{reasons}");
        }

        #[test]
        fn offers_the_largest_context_if_the_asked_one_does_not_fit() {
            let mut cards = cards();
            // Room for 262,144 tokens with int8 and the prompt path's wide expert buffers (about 0.4 GiB).
            cards[1].free = 9 * GIB + GIB / 2;
            let large = Wish {
                card: Some(1),
                context: Asked::or_default((Some(262_144), 32_768)),
                ..wish()
            };
            let found = suggest((&cards[1..], &large, Vec::new()));
            let Suggestion::Different { reasons, .. } = found else {
                panic!("{found:?}");
            };
            assert!(
                reasons
                    .join("\n")
                    .contains("262144 would fit with --dense int8")
            );
            let (choice, change) = different((&cards[1..], &large));
            assert_eq!((choice.card, choice.format), (1, WeightFormat::Bf16));
            assert!(choice.context < 262_144 && choice.context.is_multiple_of(CONTEXT_STEP));
            assert!(change.contains("context 262144 (as asked)"), "{change}");
            // It leaves the slack, and the next step would not.
            let fits = |context| {
                let free = cards[1].free - SLACK;
                experts((free, context, choice.format), base()).is_ok()
            };
            assert!(fits(choice.context) && !fits(choice.context + CONTEXT_STEP));
        }

        #[test]
        fn changes_the_weights_only_if_no_context_fits_and_they_are_free() {
            let small = (4..12)
                .map(|half| half * GIB / 2)
                .find(|free| {
                    let fits =
                        |format| experts((free - SLACK, CONTEXT_STEP, format), base()).is_ok();
                    !fits(WeightFormat::Bf16) && fits(WeightFormat::Int8Rows)
                })
                .unwrap();
            let mut card = cards()[1].clone();
            card.free = small;
            let cards = [card];
            assert_eq!(
                different((&cards, &wish())).0.format,
                WeightFormat::Int8Rows
            );
            let fixed = Wish {
                format: Asked::or_default((Some(WeightFormat::Bf16), WeightFormat::Bf16)),
                ..wish()
            };
            let found = suggest((&cards, &fixed, Vec::new()));
            assert!(matches!(found, Suggestion::Nothing { .. }), "{found:?}");
        }
    }
}
