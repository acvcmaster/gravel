//! `gravel serve`: the HTTP server over the engine in this process.

use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use anyhow::Context as _;
use gravel_core::backend::{CardOptions, GpuProbe};
use gravel_metrics::{Registry, SummaryTracker};
use gravel_server::{ApiKey, Server, ServerConfig, ServerParts};
use signal_hook::consts::{SIGINT, SIGTERM};

use crate::cli::ServeArgs;
use crate::failure::Failure;
use crate::interrupt::{self, Reaction};
use crate::source::{api_key, card_options, load_engine};

/// How often to read the card and close an interval of the rates.
const TICK: Duration = Duration::from_secs(5);

/// Runs the command until a signal ends it.
pub fn run(args: &ServeArgs) -> anyhow::Result<()> {
    let key = api_key()?.map(ApiKey::new);
    let (ask, asked) = channel();
    let reaction = Reaction {
        ask: move |signal| {
            let _ = ask.send(signal);
        },
        last: || {},
    };
    interrupt::watch(&[SIGINT, SIGTERM], reaction).context("cannot handle signals")?;
    let metrics = Arc::new(Registry::new());
    let options = CardOptions {
        slots: usize::from(args.slots),
        ..card_options((&args.pack, &args.card))?
    };
    let probes = std::iter::once(options.card)
        .chain(options.peer.map(|peer| peer.card))
        .map(GpuProbe::open)
        .collect::<Result<Vec<_>, _>>()
        .context("cannot read the card's sensors")?;
    let backend = load_engine((options, Arc::clone(&metrics)))?;
    let server = Server::bind(ServerParts {
        config: ServerConfig {
            addr: args.listen,
            api_key: key,
            web_ui: !args.no_web_ui,
            ..ServerConfig::default()
        },
        backend,
        metrics: Arc::clone(&metrics),
    })?;
    let mut server = server.spawn()?;
    tracing::info!("listening on http://{}", server.addr());
    if !args.no_web_ui {
        tracing::info!("the web page is at http://{}/", server.addr());
    }

    let mut tracker = SummaryTracker::new();
    let mut last = Instant::now();
    let mut tokens = 0;
    loop {
        match asked.recv_timeout(TICK) {
            Err(RecvTimeoutError::Timeout) => {}
            Ok(signal) => {
                server.shutdown();
                return Err(ended(signal).into());
            }
            Err(RecvTimeoutError::Disconnected) => {
                anyhow::bail!("the signal handler has stopped");
            }
        }

        for probe in &probes {
            if let Err(error) = probe.record(&metrics) {
                tracing::debug!("cannot read the card's sensors: {error}");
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

/// The outcome of a server that a signal ended.
fn ended(signal: u8) -> Failure {
    if i32::from(signal) == SIGINT {
        return Failure::Interrupted;
    }

    Failure::Terminated(signal)
}

#[cfg(test)]
mod tests {
    mod ended {
        use super::super::{SIGINT, SIGTERM, ended};

        #[test]
        fn has_the_usual_exit_codes() {
            let code = |signal: i32| ended(u8::try_from(signal).unwrap()).code();
            assert_eq!((code(SIGINT), code(SIGTERM)), (130, 143));
        }
    }
}
