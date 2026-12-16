//! `gravel serve`: the HTTP server over the engine in this process.

use std::io::Write as _;
use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use gravel_core::backend::GpuProbe;
use gravel_metrics::{Registry, SummaryTracker};
use gravel_server::{ApiKey, DuckDuckGo, Exa, ExaKey, SearchError, Server, ServerParts, WebSearch};
use gravel_settings::Use;
use gravel_settings::value::{Switch, WebSearch as Choice};
use gravel_sys::signals::{INTERRUPT as SIGINT, TERMINATE as SIGTERM};

use crate::cli::ServeArgs;
use crate::failure::Failure;
use crate::interrupt::{self, Reaction};
use crate::source::{api_key, load_engine, resolve, secret};

/// How often to read the cards' sensors, without the `PCIe` traffic, so that the web page's fastest update has a new
/// reading each time. One reading took about 23 µs per card on both of the owner's cards (2026-12-14, through NVML).
const SENSOR_TICK: Duration = Duration::from_millis(250);

/// How often to read the `PCIe` traffic and to close an interval of the rates in the log. The traffic is counted for
/// 20 ms in each direction, so a reading waits about 40 ms per card and takes 1 to 8 ms of CPU time.
const SUMMARY_TICK: Duration = Duration::from_secs(5);

/// The environment variable with the key for Exa.
const EXA_KEY_VARIABLE: &str = "GRAVEL_EXA_API_KEY";

/// Runs the command until a signal ends it.
pub fn run(args: &ServeArgs) -> anyhow::Result<()> {
    writeln!(std::io::stdout().lock(), "{}", crate::cli::banner())?;
    let key = api_key()?.map(ApiKey::new);
    let resolved = resolve((&args.settings, Use::Server))?;
    let settings = &resolved.settings;
    let web_search = web_search(resolved.web_search(), || secret(EXA_KEY_VARIABLE))?;
    let provider = web_search.as_ref().map(|search| search.provider());
    let (ask, asked) = channel();
    let reaction = Reaction {
        ask: move |signal| {
            let _ = ask.send(signal);
        },
        last: || {},
    };
    interrupt::watch(&[SIGINT, SIGTERM], reaction).context("cannot handle signals")?;
    let metrics = Arc::new(Registry::new());
    for line in resolved
        .differences_table()
        .iter()
        .flat_map(gravel_metrics::Table::lines)
    {
        tracing::info!("{line}");
    }

    if !settings.gpu.is_cpu() {
        tracing::info!(
            "swaps: at most {} experts copied to each card for each window",
            settings.copies_per_window()
        );
    }

    let options = settings.card((&args.pack, settings.slots.get()));
    let probes = options
        .card
        .into_iter()
        .chain(options.peer.map(|peer| peer.card))
        .map(GpuProbe::open)
        .collect::<Result<Vec<_>, _>>()
        .context(crate::source::NO_SENSORS)?;
    let backend = load_engine((options, Arc::clone(&metrics)))?;
    let model = backend.model_info();
    tracing::info!("serving the model {} of {}", model.id, model.owned_by);
    let server = Server::bind(ServerParts {
        config: settings.server((key, web_search)),
        backend,
        metrics: Arc::clone(&metrics),
    })?;
    let mut server = server.spawn()?;
    tracing::info!("listening on http://{}", server.addr());
    if settings.web_ui == Switch::On {
        tracing::info!("the web page is at http://{}/", server.addr());
    }

    if let Some(provider) = provider {
        tracing::info!(
            "the web page can search the web through {}, if its reader turns that on",
            provider.name()
        );
    }

    let mut tracker = SummaryTracker::new();
    let mut last = Instant::now();
    let mut schedule = Schedule::new(last);
    let mut tokens = 0;
    loop {
        match asked.recv_timeout(schedule.wait(Instant::now())) {
            Err(RecvTimeoutError::Timeout) => {}
            Ok(signal) => {
                server.shutdown();
                return Err(ended(signal).into());
            }
            Err(RecvTimeoutError::Disconnected) => {
                anyhow::bail!("the signal handler has stopped");
            }
        }

        let summarize = schedule.advance(Instant::now());
        for probe in &probes {
            if let Err(error) = probe.record(&metrics) {
                tracing::debug!("cannot read the card's sensors: {error}");
            }
        }

        if !summarize {
            continue;
        }

        for probe in &probes {
            if let Err(error) = probe.record_traffic(&metrics) {
                tracing::debug!("cannot read the card's PCIe traffic: {error}");
            }
        }

        let summary = tracker.tick((&metrics, last.elapsed()));
        last = Instant::now();
        let pipeline = &metrics.pipeline;
        let now = pipeline.prefill_tokens.get() + pipeline.decode_tokens.get();
        if now != tokens {
            tracing::info!("{summary}");
        }

        tokens = now;
    }
}

/// When the loop of the server reads the sensors and closes a summary. It runs on the main thread, which is none of the
/// engine's threads.
#[derive(Debug)]
struct Schedule {
    /// When the sensors are read next.
    reading: Instant,
    /// When the next summary is closed.
    summary: Instant,
}

impl Schedule {
    /// Starts at `now`, with the first reading one tick later.
    fn new(now: Instant) -> Self {
        Self {
            reading: now + SENSOR_TICK,
            summary: now + SUMMARY_TICK,
        }
    }

    /// How long to wait from `now` for the next reading.
    fn wait(&self, now: Instant) -> Duration {
        self.reading.saturating_duration_since(now)
    }

    /// Moves on after a wait that ended at `now`, and says whether a summary is due. A reading or a summary that is late
    /// is not made up for, so that a stall is followed by no burst of them.
    fn advance(&mut self, now: Instant) -> bool {
        self.reading = next((self.reading, SENSOR_TICK), now);
        if now < self.summary {
            return false;
        }

        self.summary = next((self.summary, SUMMARY_TICK), now);
        true
    }
}

/// The time one `tick` after `due`, or after `now` if that has passed too.
fn next((due, tick): (Instant, Duration), now: Instant) -> Instant {
    let after = due + tick;
    if after > now {
        return after;
    }

    now + tick
}

/// The web search of the page, if one was chosen. `key` gives the key for Exa, and is only asked then.
fn web_search(
    choice: Choice,
    key: impl FnOnce() -> Result<Option<String>, Failure>,
) -> Result<Option<Arc<dyn WebSearch>>, Failure> {
    let unusable = |error: SearchError| Failure::Server(error.to_string());
    Ok(Some(match choice {
        Choice::Off => return Ok(None),
        Choice::Ddg => Arc::new(DuckDuckGo::new().map_err(unusable)?),
        Choice::Exa => {
            let key = key()?.ok_or_else(|| {
                Failure::Usage(format!(
                    "--web-search exa needs an API key of Exa in {EXA_KEY_VARIABLE}"
                ))
            })?;
            let key = ExaKey::new(key).ok_or_else(|| {
                Failure::Usage(format!(
                    "{EXA_KEY_VARIABLE} has characters that an API key cannot have"
                ))
            })?;
            Arc::new(Exa::new(key).map_err(unusable)?)
        }
    }))
}

/// The outcome of a server that a signal ended.
fn ended(signal: u8) -> Failure {
    if i32::from(signal) == SIGINT {
        return Failure::Interrupted;
    }

    Failure::Terminated(signal)
}

#[cfg(test)]
mod tests {
    mod web_search {
        use clap::Parser as _;
        use gravel_server::SearchProvider;

        use super::super::{Failure, Use, resolve, web_search};
        use crate::cli::{Cli, Command};

        /// What `gravel serve` with these options and this key makes of them.
        fn choose(options: &[&str], key: Option<&str>) -> Result<Option<SearchProvider>, Failure> {
            let line = ["gravel", "serve", "--pack", "p"].iter().chain(options);
            let Command::Serve(args) = Cli::try_parse_from(line).unwrap().command else {
                panic!("parsed as another command");
            };
            let key = key.map(str::to_owned);
            let resolved = resolve((&args.settings, Use::Server))?;
            let search = web_search(resolved.web_search(), || Ok(key))?;
            Ok(search.map(|search| search.provider()))
        }

        #[test]
        fn is_off_unless_one_was_chosen() {
            assert_eq!(choose(&[], Some("k")), Ok(None));
            assert_eq!(choose(&["--no-web-ui"], None), Ok(None));
            let ddg = choose(&["--web-search", "ddg"], None);
            assert_eq!(ddg, Ok(Some(SearchProvider::Ddg)));
            let exa = choose(&["--web-search", "exa"], Some("k"));
            assert_eq!(exa, Ok(Some(SearchProvider::Exa)));
        }

        #[test]
        fn is_refused_without_the_page_or_without_a_usable_key() {
            for (options, key, part) in [
                (
                    &["--web-search", "ddg", "--no-web-ui"][..],
                    None,
                    "--no-web-ui",
                ),
                (&["--web-search", "exa"], None, "GRAVEL_EXA_API_KEY"),
                (&["--web-search", "exa"], Some("hunter2 \n"), "characters"),
            ] {
                let Err(Failure::Usage(message)) = choose(options, key) else {
                    panic!("{options:?} was taken");
                };
                assert!(message.contains(part), "{message}");
                assert!(!message.contains("hunter2"));
            }
        }
    }

    mod schedule {
        use std::time::{Duration, Instant};

        use super::super::{SENSOR_TICK, SUMMARY_TICK, Schedule};

        #[test]
        fn reads_every_tick_and_closes_a_summary_every_summary_tick() {
            let start = Instant::now();
            let mut schedule = Schedule::new(start);
            let mut now = start;
            let mut summaries = 0;
            for _ in 0..40 {
                now += schedule.wait(now);
                summaries += u32::from(schedule.advance(now));
            }

            assert_eq!(now - start, SENSOR_TICK * 40);
            assert_eq!(summaries, 2);
            assert_eq!(SUMMARY_TICK, SENSOR_TICK * 20);
        }

        #[test]
        fn keeps_its_beat_when_a_reading_takes_time() {
            let start = Instant::now();
            let mut schedule = Schedule::new(start);
            let now = start + SENSOR_TICK + Duration::from_millis(90);
            schedule.advance(now);
            assert_eq!(schedule.wait(now), Duration::from_millis(160));
        }

        #[test]
        fn makes_up_for_nothing_after_a_stall() {
            let start = Instant::now();
            let mut schedule = Schedule::new(start);
            let now = start + Duration::from_secs(12);
            assert!(schedule.advance(now));
            assert_eq!(schedule.wait(now), SENSOR_TICK);
            assert!(!schedule.advance(now + SENSOR_TICK));
            assert!(schedule.advance(now + SUMMARY_TICK));
        }
    }

    mod ended {
        use super::super::{SIGINT, SIGTERM, ended};

        #[test]
        fn has_the_usual_exit_codes() {
            let code = |signal: i32| ended(u8::try_from(signal).unwrap()).code();
            assert_eq!((code(SIGINT), code(SIGTERM)), (130, 143));
        }
    }
}
