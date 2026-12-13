//! The limits on searches: how many run at once, how many in a while, how long one takes, and a pause after a refusal.

use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use super::{SearchError, SearchProvider, SearchQuery, SearchResult, WebSearch};

/// The limits.
#[derive(Clone, Copy, Debug)]
struct Limits {
    /// The most searches at once.
    running: usize,
    /// The most searches right after each other.
    burst: u32,
    /// How long it takes until one more is allowed.
    refill: Duration,
    /// How long the client waits for one. The searching side has a shorter limit of its own for the connection, but
    /// looking up a name has none.
    wait: Duration,
    /// How long nobody is asked after a refusal, and the longest that a search engine can ask for.
    pause: Duration,
}

/// What the server uses: enough for a model that looks something up, and far from what a crawler does.
const LIMITS: Limits = Limits {
    running: 2,
    burst: 6,
    refill: Duration::from_secs(5),
    wait: Duration::from_secs(15),
    pause: Duration::from_mins(5),
};

/// What was used of the limits.
#[derive(Debug)]
struct State {
    /// The searches that run.
    running: usize,
    /// The time by which all searches so far are paid for, if each costs one `refill`.
    paid: Instant,
    /// Until when nobody is asked, and what to say until then.
    paused: Option<(Instant, SearchError)>,
}

/// Lets searches through within the limits.
#[derive(Debug)]
pub(crate) struct Gate {
    /// Who searches.
    provider: Arc<dyn WebSearch>,
    /// The limits.
    limits: Limits,
    /// What was used of them.
    state: Mutex<State>,
}

/// A running search. Dropping it makes room for the next.
struct Permit(Arc<Gate>);

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.state().running -= 1;
    }
}

/// The error for a search over a limit.
fn limited(message: &str) -> SearchError {
    SearchError::RateLimited {
        message: message.to_owned(),
        wait: Duration::ZERO,
    }
}

impl Gate {
    /// Puts the limits in front of a search.
    pub fn new(provider: Arc<dyn WebSearch>) -> Arc<Self> {
        Self::with(provider, LIMITS)
    }

    /// Puts these limits in front of a search.
    fn with(provider: Arc<dyn WebSearch>, limits: Limits) -> Arc<Self> {
        Arc::new(Self {
            provider,
            limits,
            state: Mutex::new(State {
                running: 0,
                paid: Instant::now(),
                paused: None,
            }),
        })
    }

    /// Who answers.
    pub fn provider(&self) -> SearchProvider {
        self.provider.provider()
    }

    /// The state.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes a place for a search at this time, or says which limit is reached.
    fn enter(self: &Arc<Self>, now: Instant) -> Result<Permit, SearchError> {
        let Limits {
            running,
            burst,
            refill,
            ..
        } = self.limits;
        let mut state = self.state();
        if let Some((until, error)) = &state.paused
            && now < *until
        {
            return Err(error.clone());
        }

        if state.running >= running {
            return Err(limited("too many searches are running, try again soon"));
        }

        let paid = state.paid.max(now) + refill;
        if paid.saturating_duration_since(now) > refill * burst {
            return Err(limited("too many searches in a short time, try again soon"));
        }

        state.paid = paid;
        state.running += 1;
        drop(state);
        Ok(Permit(Arc::clone(self)))
    }

    /// Leaves the search engine alone for a while, if an error asks for it.
    fn heed(&self, error: &SearchError) {
        let name = self.provider().name();
        tracing::warn!("a web search failed: {error}");
        let (wait, error) = match error {
            SearchError::Failed(_) => return,
            SearchError::Blocked(_) => {
                let pause = self.limits.pause;
                let message = format!(
                    "{name} refused this server less than {} s ago, so it is not asked again yet",
                    pause.as_secs()
                );
                (pause, SearchError::Blocked(message))
            }
            SearchError::RateLimited { wait, .. } => {
                let message = format!("{name} wants to be left alone for a while, try again soon");
                ((*wait).min(self.limits.pause), limited(&message))
            }
        };
        self.state().paused = Some((Instant::now() + wait, error));
    }

    /// Searches on a thread of its own, so that the client gets an answer in time whatever the search does.
    pub fn search(self: &Arc<Self>, query: &SearchQuery) -> Result<Vec<SearchResult>, SearchError> {
        let permit = self.enter(Instant::now())?;
        let (done, outcome) = sync_channel(1);
        let query = query.clone();
        let spawned = std::thread::Builder::new()
            .name("gravel-search".to_owned())
            .spawn(move || {
                let gate = &permit.0;
                let found = gate.provider.search(&query);
                if let Err(error) = &found {
                    gate.heed(error);
                }

                drop(permit);
                // The client may have stopped waiting.
                let _ = done.send(found);
            });
        if let Err(error) = spawned {
            tracing::warn!(%error, "cannot start a search thread");
            return Err(SearchError::Failed("the search cannot start".to_owned()));
        }

        outcome
            .recv_timeout(self.limits.wait)
            .unwrap_or_else(|error| {
                let message = match error {
                    RecvTimeoutError::Timeout => "the search engine took too long",
                    RecvTimeoutError::Disconnected => "the search failed",
                };
                Err(SearchError::Failed(message.to_owned()))
            })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// Takes some time, then is refused or finds nothing.
    #[derive(Debug, Default)]
    struct Fake {
        /// How long a search takes.
        time: Duration,
        /// The error, if it fails.
        error: Option<SearchError>,
        /// The searches so far.
        asked: AtomicUsize,
    }

    impl WebSearch for Fake {
        fn provider(&self) -> SearchProvider {
            SearchProvider::Ddg
        }

        fn search(&self, _query: &SearchQuery) -> Result<Vec<SearchResult>, SearchError> {
            self.asked.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(self.time);
            self.error.clone().map_or_else(|| Ok(Vec::new()), Err)
        }
    }

    /// Whether the error is about a limit.
    fn is_limited<T>(outcome: &Result<T, SearchError>) -> bool {
        matches!(outcome, Err(SearchError::RateLimited { .. }))
    }

    /// Some query.
    fn query() -> SearchQuery {
        SearchQuery {
            text: "a".to_owned(),
            max_results: 1,
        }
    }

    mod enter {
        use super::*;

        #[test]
        fn allows_a_burst_and_then_one_per_interval() {
            let gate = Gate::new(Arc::new(Fake::default()));
            let start = Instant::now() + Duration::from_secs(1);
            for _ in 0..LIMITS.burst {
                gate.enter(start).map(drop).unwrap();
            }

            assert!(is_limited(&gate.enter(start)));
            let next = start + LIMITS.refill;
            gate.enter(next).map(drop).unwrap();
            assert!(is_limited(&gate.enter(next)));
            // A long silence gives no more than a burst.
            let later = start + Duration::from_hours(1);
            for _ in 0..LIMITS.burst {
                gate.enter(later).map(drop).unwrap();
            }

            assert!(is_limited(&gate.enter(later)));
        }

        #[test]
        fn allows_only_a_few_at_once() {
            let gate = Gate::new(Arc::new(Fake::default()));
            let now = Instant::now();
            let first = gate.enter(now).unwrap_or_else(|_| panic!("the first"));
            let _second = gate.enter(now).unwrap_or_else(|_| panic!("the second"));
            assert!(is_limited(&gate.enter(now)));
            drop(first);
            assert!(gate.enter(now).is_ok());
        }
    }

    mod search {
        use super::*;

        #[test]
        fn pauses_after_a_refusal() {
            let fake = Arc::new(Fake {
                error: Some(SearchError::Blocked("no".to_owned())),
                ..Fake::default()
            });
            let gate = Gate::new(Arc::<Fake>::clone(&fake));
            for _ in 0..3 {
                let outcome = gate.search(&query());
                assert!(matches!(outcome, Err(SearchError::Blocked(_))));
            }

            assert_eq!(fake.asked.load(Ordering::Relaxed), 1);
            let later = Instant::now() + LIMITS.pause;
            assert!(gate.enter(later).is_ok());
        }

        #[test]
        fn waits_as_long_as_the_search_engine_asks_but_not_longer_than_a_refusal() {
            for (asked, waited) in [(60, 60), (1_000_000, LIMITS.pause.as_secs())] {
                let gate = Gate::new(Arc::new(Fake {
                    error: Some(SearchError::RateLimited {
                        message: "no".to_owned(),
                        wait: Duration::from_secs(asked),
                    }),
                    ..Fake::default()
                }));
                assert!(is_limited(&gate.search(&query())));
                let end = Instant::now() + Duration::from_secs(waited);
                assert!(is_limited(
                    &gate.enter(end.checked_sub(Duration::from_secs(5)).unwrap())
                ));
                assert!(gate.enter(end).is_ok());
            }
        }

        #[test]
        fn gives_up_in_time_and_keeps_the_place_until_the_search_ends() {
            let fake = Fake {
                time: Duration::from_millis(300),
                ..Fake::default()
            };
            let limits = Limits {
                running: 1,
                wait: Duration::from_millis(20),
                ..LIMITS
            };
            let gate = Gate::with(Arc::new(fake), limits);
            let start = Instant::now();
            assert!(matches!(gate.search(&query()), Err(SearchError::Failed(_))));
            assert!(start.elapsed() < Duration::from_millis(250));
            assert!(is_limited(&gate.search(&query())));
            while gate.state().running > 0 {
                std::thread::sleep(Duration::from_millis(5));
            }

            assert!(gate.enter(Instant::now()).is_ok());
        }
    }
}
