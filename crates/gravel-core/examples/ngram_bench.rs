//! Measures the n-gram path on real text: what to cache, and how long a window waits for its rows.
//!
//! `cargo run --release -p gravel-core --example ngram_bench -- policy LIST...` compares caching rows,
//! n-grams and pages at equal memory. `... -- latency TOKENS LIST...` times the store on the pack
//! for windows of 1 or 8 tokens, from token ids to rows in mapped memory. A LIST is a file naming one text file per line; each text is a sequence
//! of its own.

#![allow(clippy::unwrap_used, reason = "a benchmark fails by panicking")]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "sizes and ranks in printed statistics"
)]

use gravel_core::ngram::{
    GRAM_BYTES, GRAM_ROWS, NgramConfig, NgramContext, NgramStore, NgramWindow,
};
use gravel_kernels::ple::RowMailbox;
use gravel_model::pack::Pack;
use gravel_sys::cuda::{Context, Device};
use gravel_tokenizer::{Tokenizer, TokenizerAssets};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Tokens used of each corpus.
const MAX_TOKENS: usize = 400_000;
/// Idle time before each window, about what a window takes to decode.
const GAP: Duration = Duration::from_millis(5);
/// Windows timed per row of a latency table.
const SAMPLES: usize = 4_000;
/// The chance that a draft is right if the one before it was: 4.35 tokens accepted per window of 8.
const ACCEPT: f64 = 0.80;

/// Writes one line to stdout.
macro_rules! say {
    ($($argument:tt)*) => {
        writeln!(std::io::stdout().lock(), $($argument)*).unwrap()
    };
}

/// A seeded generator (xorshift64*).
struct Rng(u64);

impl Rng {
    /// The next value below a limit.
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 16) as usize % limit
    }
}

/// Texts as tokens.
struct Corpus {
    /// The list's name.
    name: String,
    /// One token sequence per text.
    texts: Vec<Vec<u32>>,
}

impl Corpus {
    /// Tokenizes the texts of a list, up to [`MAX_TOKENS`].
    fn load((tokenizer, list): (&Tokenizer, &str)) -> Self {
        let mut total = 0;
        let mut texts = Vec::new();
        for path in std::fs::read_to_string(list).unwrap().lines() {
            let Ok(text) = std::fs::read_to_string(path) else {
                continue;
            };

            let mut tokens = tokenizer.encode_text(&text);
            tokens.truncate(MAX_TOKENS - total);
            total += tokens.len();
            texts.push(tokens);
            if total == MAX_TOKENS {
                break;
            }
        }

        Self {
            name: Path::new(list)
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            texts,
        }
    }

    /// The number of tokens.
    fn tokens(&self) -> usize {
        self.texts.iter().map(Vec::len).sum()
    }
}

/// A fully associative LRU set of `capacity` keys, counting hits.
struct Lru {
    /// Each key's last use.
    used: HashMap<u64, u64>,
    /// The keys by last use.
    order: BTreeMap<u64, u64>,
    /// Keys it can hold.
    capacity: usize,
    /// Uses so far.
    clock: u64,
    /// Uses that found their key.
    hits: u64,
}

impl Lru {
    /// An empty set.
    fn new(capacity: usize) -> Self {
        Self {
            used: HashMap::new(),
            order: BTreeMap::new(),
            capacity,
            clock: 0,
            hits: 0,
        }
    }

    /// Uses a key.
    fn touch(&mut self, key: u64) {
        self.clock += 1;
        if let Some(before) = self.used.insert(key, self.clock) {
            self.order.remove(&before);
            self.hits += 1;
        }

        self.order.insert(self.clock, key);
        if self.used.len() > self.capacity {
            let (_, oldest) = self.order.pop_first().unwrap();
            self.used.remove(&oldest);
        }
    }

    /// The hit rate, in percent.
    fn percent(&self) -> f64 {
        100.0 * self.hits as f64 / self.clock as f64
    }
}

/// Compares what to cache.
fn policy(corpora: &[Corpus]) {
    say!("hit rate in percent, fully associative LRU, starting empty");
    say!(
        "{:<12} {:>7} {:>6} {:>8} {:>8} {:>8}",
        "corpus",
        "tokens",
        "MiB",
        "n-grams",
        "rows",
        "pages"
    );
    for corpus in corpora {
        for mebibytes in [1usize, 4, 16, 64, 256, 1024] {
            let bytes = mebibytes << 20;
            let mut grams = Lru::new(bytes / GRAM_BYTES);
            let mut rows = Lru::new(bytes / 128);
            let mut pages = Lru::new(bytes / 4096);
            for text in &corpus.texts {
                let mut context = NgramContext::START;
                for token in text {
                    for gram in context.grams(*token) {
                        grams.touch(gram.key());
                        for row in gram.rows() {
                            rows.touch(row);
                            pages.touch(row / 32);
                        }
                    }

                    context = context.then(*token);
                }
            }

            say!(
                "{:<12} {:>7} {:>6} {:>8.2} {:>8.2} {:>8.2}",
                corpus.name,
                corpus.tokens(),
                mebibytes,
                grams.percent(),
                rows.percent(),
                pages.percent()
            );
        }

        let mut pairs = HashSet::new();
        let mut triples = HashSet::new();
        for text in &corpus.texts {
            let mut context = NgramContext::START;
            for token in text {
                let [pair, triple] = context.grams(*token);
                pairs.insert(pair);
                triples.insert(triple);
                context = context.then(*token);
            }
        }

        say!(
            "{:<12} distinct n-grams: {} of 2 tokens, {} of 3, {} MiB in all",
            corpus.name,
            pairs.len(),
            triples.len(),
            ((pairs.len() + triples.len()) * GRAM_BYTES) >> 20
        );
    }
}

/// One window to time.
struct Window {
    /// The tokens before it.
    context: NgramContext,
    /// Its tokens, the rejected drafts included.
    tokens: Vec<u32>,
}

/// Windows of random tokens, whose n-grams no cache has seen.
fn random_windows((length, count, rng): (usize, usize, &mut Rng)) -> Vec<Window> {
    (0..count)
        .map(|_| {
            let mut tokens = || rng.below(248_000) as u32;
            let before = [tokens(), tokens()];
            Window {
                context: NgramContext::after(&before),
                tokens: (0..length).map(|_| tokens()).collect(),
            }
        })
        .collect()
}

/// The windows of decoding a corpus. With one token each, they are the text. With more, a window holds
/// the next token and drafts that are right with a chance of [`ACCEPT`] each; after the first wrong one
/// the rest are tokens from elsewhere in the corpus, and the next window starts there.
fn text_windows(corpus: &Corpus, (length, rng): (usize, &mut Rng)) -> Vec<Window> {
    let mut windows = Vec::new();
    for text in &corpus.texts {
        let mut position = 0;
        while position + length <= text.len() && windows.len() < SAMPLES {
            let mut accepted = 1;
            while accepted < length && (rng.below(1 << 20) as f64) < ACCEPT * f64::from(1 << 20) {
                accepted += 1;
            }

            let mut tokens = text[position..position + accepted].to_vec();
            while tokens.len() < length {
                tokens.push(text[rng.below(text.len())]);
            }

            windows.push(Window {
                context: NgramContext::after(&text[..position]),
                tokens,
            });
            position += accepted;
        }
    }

    windows
}

/// A percentile of sorted samples.
fn percentile((sorted, fraction): (&[f64], f64)) -> f64 {
    sorted[((sorted.len() - 1) as f64 * fraction) as usize]
}

/// Times windows: requests each, lets `lead` pass since then as the layers before the block do, and
/// collects. Prints the time beyond the lead until the rows are in mapped memory.
fn time_windows(
    store: &mut NgramStore,
    (name, windows, lead, mailbox): (&str, &[Window], Duration, &RowMailbox),
) {
    let before = store.counters().snapshot();
    let mut waits = Vec::with_capacity(windows.len());
    let mut requests = Vec::with_capacity(windows.len());
    for window in windows {
        let idle = Instant::now();
        while idle.elapsed() < GAP {
            std::hint::spin_loop();
        }

        let window = NgramWindow {
            context: window.context,
            tokens: &window.tokens,
        };
        mailbox.begin();
        let start = Instant::now();
        store.request(window).unwrap();
        requests.push(start.elapsed().as_secs_f64() * 1e6);
        while start.elapsed() < lead {
            std::hint::spin_loop();
        }

        store.collect((window, mailbox)).unwrap();
        waits.push((start.elapsed().saturating_sub(lead)).as_secs_f64() * 1e6);
    }

    let after = store.counters().snapshot();
    let hits = after.row_hits - before.row_hits;
    let rows = hits + after.row_misses - before.row_misses;
    waits.sort_by(f64::total_cmp);
    requests.sort_by(f64::total_cmp);
    say!(
        "{:<22} {:>5} {:>6} {:>7.1} {:>7.1} {:>8.1} {:>8.1} {:>7.1} {:>7.1} {:>6.1}",
        name,
        lead.as_micros(),
        windows.len(),
        percentile((&waits, 0.5)),
        percentile((&waits, 0.99)),
        percentile((&waits, 0.999)),
        waits[waits.len() - 1],
        percentile((&requests, 0.5)),
        (after.reads - before.reads) as f64 / windows.len() as f64,
        100.0 * hits as f64 / rows as f64
    );
}

/// The load average.
fn load() -> String {
    std::fs::read_to_string("/proc/loadavg").unwrap_or_default()
}

/// Times the store.
fn latency((pack, corpora, length): (&Pack, &[Corpus], usize)) {
    let context = Context::new(&Device::get(0).unwrap()).unwrap();
    let mailbox = RowMailbox::new((&context, 8)).unwrap();
    let mut rng = Rng(0x1357_9bdf_2468_ace1);
    let open = || NgramStore::open((pack, NgramConfig::default())).unwrap();
    say!(
        "microseconds beyond the lead until the rows are in mapped memory; {} ms idle before each window",
        GAP.as_millis()
    );
    say!("load average {}", load().trim());
    say!(
        "{:<22} {:>5} {:>6} {:>7} {:>7} {:>8} {:>8} {:>7} {:>7} {:>6}",
        "windows",
        "lead",
        "n",
        "p50",
        "p99",
        "p99.9",
        "max",
        "submit",
        "reads",
        "hit%"
    );
    let leads = [0, 100, 200, 300, 500].map(Duration::from_micros);
    for lead in leads {
        let windows = random_windows((length, SAMPLES / 2, &mut rng));
        let name = format!("all miss, T={length}");
        time_windows(&mut open(), (&name, &windows, lead, &mailbox));
    }

    let mut store = open();
    let windows = random_windows((length, SAMPLES, &mut rng));
    for window in &windows {
        let window = NgramWindow {
            context: window.context,
            tokens: &window.tokens,
        };
        store.collect((window, &mailbox)).unwrap();
    }

    let name = format!("all hit, T={length}");
    let warm = &windows[..SAMPLES / 2];
    time_windows(&mut store, (&name, warm, Duration::ZERO, &mailbox));
    for corpus in corpora {
        let windows = text_windows(corpus, (length, &mut rng));
        for lead in [0, 150].map(Duration::from_micros) {
            let name = format!("{}, T={length}", corpus.name);
            time_windows(&mut open(), (&name, &windows, lead, &mailbox));
        }
    }

    say!("load average {}", load().trim());
}

/// Checks that the rows of a few windows are the pack's bytes.
fn check(pack: &Pack) {
    let mut store = NgramStore::open((pack, NgramConfig::default())).unwrap();
    let tokens: Vec<u32> = (0..200).map(|index| index * 1237).collect();
    let mut rows = vec![0u8; tokens.len() * 2048];
    let window = NgramWindow {
        context: NgramContext::START,
        tokens: &tokens,
    };
    store.collect_bytes((window, &mut rows)).unwrap();
    let mut context = NgramContext::START;
    let mut place = 0;
    for token in &tokens {
        for row in context.grams(*token).iter().flat_map(|gram| gram.rows()) {
            let mut expected = [0u8; 128];
            pack.read((pack.ngram().row_offset(row).unwrap(), &mut expected))
                .unwrap();
            assert_eq!(rows[place..place + 128], expected);
            place += 128;
        }

        context = context.then(*token);
    }

    say!(
        "{} rows through the store equal the pack's",
        tokens.len() * 2 * GRAM_ROWS
    );
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [mode, lists @ ..] = arguments.as_slice() else {
        say!("usage: ngram_bench policy LIST... | latency TOKENS LIST...");
        return;
    };
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let checkpoint = models.join("Qwen4-35B-A3B-NVFP4");
    let model = std::fs::read(checkpoint.join("tiktoken.model")).unwrap();
    let config = std::fs::read(checkpoint.join("tokenizer_config.json")).unwrap();
    let tokenizer = Tokenizer::load(TokenizerAssets {
        tiktoken_model: &model,
        tokenizer_config: &config,
    })
    .unwrap();
    let (length, lists) = match (mode.as_str(), lists) {
        ("latency", [length, rest @ ..]) => (length.parse().unwrap(), rest),
        _ => (0, lists),
    };
    let corpora: Vec<Corpus> = lists
        .iter()
        .map(|list| Corpus::load((&tokenizer, list)))
        .collect();
    if mode == "policy" {
        policy(&corpora);
        return;
    }

    let pack = Pack::open(&models.join("qwen4-35b-a3b.gravel")).unwrap();
    check(&pack);
    latency((&pack, &corpora, length));
}
