//! Resumable streams: the events of a generation, kept for a client that lost its connection.
//!
//! The thread of the original request goes on generating after its client left, into a [`Replay`]. Later
//! connections read from there, each from the event after the last one it has.

use std::collections::HashMap;
use std::io::Read as _;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crate::backend::CancelToken;

/// Takes a lock, surviving a panic on another thread.
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How a stream ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum End {
    /// With its last event.
    Complete,
    /// Cut off, so that its readers must not take it for complete.
    Cut,
}

/// What a stream holds.
#[derive(Debug)]
struct State {
    /// The numbered events, one after another.
    bytes: Vec<u8>,
    /// Where each event ends.
    ends: Vec<usize>,
    /// The frame to send while the stream is silent.
    keepalive: Option<&'static [u8]>,
    /// How it ended, once nothing will follow.
    end: Option<End>,
    /// Connections reading.
    readers: usize,
    /// Whether the original connection is still one of them.
    original: bool,
    /// When the last reader left.
    idle_since: Instant,
}

impl State {
    /// Counts a reader out.
    fn leave(&mut self) {
        self.readers = self.readers.saturating_sub(1);
        self.idle_since = Instant::now();
    }
}

/// One resumable stream.
#[derive(Debug)]
pub(crate) struct Replay {
    /// The events.
    state: Mutex<State>,
    /// Signals new events and the end.
    changed: Condvar,
    /// Stops the generation.
    pub cancel: CancelToken,
}

/// The events a reader does not have yet.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Batch {
    /// The events, empty if there was nothing new in time.
    pub bytes: Vec<u8>,
    /// The number of the last event, to continue from.
    pub last: usize,
    /// The frame to send while the stream is silent.
    pub keepalive: Option<&'static [u8]>,
    /// How the stream ended, once nothing will follow.
    pub end: Option<End>,
}

impl Replay {
    /// Creates an empty stream, read by the connection that asked for it.
    pub fn new(cancel: CancelToken) -> Self {
        Self {
            state: Mutex::new(State {
                bytes: Vec::new(),
                ends: Vec::new(),
                keepalive: None,
                end: None,
                readers: 1,
                original: true,
                idle_since: Instant::now(),
            }),
            changed: Condvar::new(),
            cancel,
        }
    }

    /// Adds whole events, each ending in an empty line, and returns them with their numbers. Every event
    /// has its own, so that a client cut off between two of them gets none twice.
    pub fn push(&self, (events, keepalive): (&[u8], Option<&'static [u8]>)) -> Vec<u8> {
        let mut state = locked(&self.state);
        let start = state.bytes.len();
        let mut rest = events;
        while !rest.is_empty() {
            let length = rest
                .windows(2)
                .position(|pair| pair == b"\n\n")
                .map_or(rest.len(), |at| at + 2);
            let (event, later) = rest.split_at(length);
            let number = state.ends.len() + 1;
            state.bytes.extend(format!("id: {number}\n").bytes());
            state.bytes.extend_from_slice(event);
            let end = state.bytes.len();
            state.ends.push(end);
            rest = later;
        }

        state.keepalive = keepalive;
        self.changed.notify_all();
        state.bytes[start..].to_vec()
    }

    /// Marks the end of the stream.
    pub fn end(&self, end: End) {
        locked(&self.state).end = Some(end);
        self.changed.notify_all();
    }

    /// Records that the original connection is gone. Later calls change nothing.
    pub fn leave_original(&self) {
        let mut state = locked(&self.state);
        if std::mem::take(&mut state.original) {
            state.leave();
        }
    }

    /// Whether the original connection is still there.
    pub fn has_original(&self) -> bool {
        locked(&self.state).original
    }

    /// Whether nobody has been reading for this long.
    pub fn is_abandoned(&self, window: Duration) -> bool {
        let state = locked(&self.state);
        state.readers == 0 && state.idle_since.elapsed() >= window
    }

    /// Starts reading after an event, 0 for all of them. `None` if there is no such event yet.
    pub fn read_after(self: &Arc<Self>, last: usize) -> Option<Reader> {
        let mut state = locked(&self.state);
        if last > state.ends.len() {
            return None;
        }

        state.readers += 1;
        Some(Reader {
            replay: Arc::clone(self),
            last,
        })
    }
}

/// A connection reading a stream. Dropping it counts it out.
#[derive(Debug)]
pub(crate) struct Reader {
    /// The stream.
    replay: Arc<Replay>,
    /// The number of the last event it has.
    last: usize,
}

impl Reader {
    /// Takes all events it does not have yet, waiting up to `limit` if there are none.
    pub fn next_batch(&mut self, limit: Duration) -> Batch {
        let last = self.last;
        let waited =
            self.replay
                .changed
                .wait_timeout_while(locked(&self.replay.state), limit, |state| {
                    state.ends.len() == last && state.end.is_none()
                });
        let (state, _) = waited.unwrap_or_else(PoisonError::into_inner);
        let start = last.checked_sub(1).map_or(0, |index| state.ends[index]);
        self.last = state.ends.len();
        Batch {
            bytes: state.bytes[start..].to_vec(),
            last: self.last,
            keepalive: state.keepalive,
            end: state.end,
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        locked(&self.replay.state).leave();
    }
}

/// The resumable streams of a server.
#[derive(Debug, Default)]
pub(crate) struct Replays(Mutex<HashMap<String, Arc<Replay>>>);

impl Replays {
    /// Adds a stream and returns its id. Whoever knows the id can read the answer, so it is random.
    pub fn add(&self, replay: &Arc<Replay>) -> std::io::Result<String> {
        let mut random = [0u8; 16];
        std::fs::File::open("/dev/urandom")?.read_exact(&mut random)?;
        let id = format!("{:032x}", u128::from_ne_bytes(random));
        locked(&self.0).insert(id.clone(), Arc::clone(replay));
        Ok(id)
    }

    /// Finds a stream.
    pub fn find(&self, id: &str) -> Option<Arc<Replay>> {
        locked(&self.0).get(id).cloned()
    }

    /// Forgets a stream.
    pub fn remove(&self, id: &str) {
        locked(&self.0).remove(id);
    }

    /// Forgets finished streams that nobody came back for within the window, and the oldest beyond the
    /// limit on the bytes of all of them.
    pub fn sweep(&self, (window, limit): (Duration, usize)) {
        let mut streams = locked(&self.0);
        let mut finished: Vec<(Instant, usize, String)> = streams
            .iter()
            .filter_map(|(id, replay)| {
                let state = locked(&replay.state);
                let idle = state.end.is_some() && state.readers == 0;
                idle.then(|| (state.idle_since, state.bytes.len(), id.clone()))
            })
            .collect();
        finished.sort_unstable_by_key(|(since, _, _)| std::cmp::Reverse(*since));
        let mut kept = 0;
        for (since, bytes, id) in finished {
            kept += bytes;
            if since.elapsed() >= window || kept > limit {
                streams.remove(&id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No time to wait.
    const NOW: Duration = Duration::ZERO;
    /// Longer than any test.
    const LONG: Duration = Duration::from_secs(600);
    /// The most bytes of finished streams.
    const LIMIT: usize = 1 << 20;

    /// A stream with events.
    fn stream(events: &[u8]) -> Arc<Replay> {
        let replay = Arc::new(Replay::new(CancelToken::new()));
        replay.push((events, None));
        replay
    }

    mod push {
        use super::*;

        #[test]
        fn numbers_every_event() {
            let replay = stream(b"data: a\n\nevent: x\ndata: b\n\n");
            let third = replay.push((b"data: c\n\n", None));
            assert_eq!(third, b"id: 3\ndata: c\n\n");
            let all = replay.read_after(0).unwrap().next_batch(NOW).bytes;
            let want = b"id: 1\ndata: a\n\nid: 2\nevent: x\ndata: b\n\nid: 3\ndata: c\n\n";
            assert_eq!(all, want);
        }
    }

    mod next_batch {
        use super::*;

        #[test]
        fn continues_after_any_event_without_gaps_or_repeats() {
            let replay = stream(b"data: a\n\ndata: b\n\n");
            let mut reader = replay.read_after(1).unwrap();
            assert_eq!(reader.next_batch(NOW).bytes, b"id: 2\ndata: b\n\n");
            assert_eq!(reader.next_batch(NOW).bytes, b"");
            replay.push((b"data: c\n\n", None));
            replay.end(End::Complete);
            let last = reader.next_batch(NOW);
            assert_eq!(last.bytes, b"id: 3\ndata: c\n\n");
            assert_eq!(last.end, Some(End::Complete));
            assert!(replay.read_after(4).is_none());
        }

        #[test]
        fn wakes_when_something_comes() {
            let replay = stream(b"");
            let mut reader = replay.read_after(0).unwrap();
            let writer = Arc::clone(&replay);
            let thread = std::thread::spawn(move || writer.push((b"data: a\n\n", None)));
            assert_eq!(reader.next_batch(LONG).bytes, b"id: 1\ndata: a\n\n");
            thread.join().unwrap();
        }
    }

    mod is_abandoned {
        use super::*;

        #[test]
        fn holds_only_without_any_reader() {
            let replay = stream(b"");
            assert!(!replay.is_abandoned(NOW));
            let reader = replay.read_after(0).unwrap();
            replay.leave_original();
            replay.leave_original();
            assert!(!replay.is_abandoned(NOW));
            drop(reader);
            assert!(replay.is_abandoned(NOW));
            assert!(!replay.is_abandoned(LONG));
        }
    }

    mod sweep {
        use super::*;

        #[test]
        fn forgets_only_finished_streams_without_readers() {
            let streams = Replays::default();
            let replay = stream(b"data: a\n\n");
            let id = streams.add(&replay).unwrap();
            replay.leave_original();
            streams.sweep((NOW, LIMIT));
            assert!(streams.find(&id).is_some(), "it still generates");
            replay.end(End::Complete);
            streams.sweep((LONG, LIMIT));
            assert!(streams.find(&id).is_some(), "the client may come back");
            let reader = replay.read_after(0);
            streams.sweep((NOW, LIMIT));
            assert!(streams.find(&id).is_some(), "someone reads it");
            drop(reader);
            streams.sweep((NOW, LIMIT));
            assert!(streams.find(&id).is_none());
        }

        #[test]
        fn forgets_the_oldest_beyond_the_size_limit() {
            let streams = Replays::default();
            let big = vec![b'x'; LIMIT / 2 + 1];
            let ids = [(); 2].map(|()| {
                let replay = stream(&big);
                replay.end(End::Complete);
                replay.leave_original();
                streams.add(&replay).unwrap()
            });
            streams.sweep((LONG, LIMIT));
            assert!(streams.find(&ids[0]).is_none());
            assert!(streams.find(&ids[1]).is_some());
        }
    }
}
