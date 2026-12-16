//! Notices at once when the reader of stdout goes away, as `head` does when it has enough.
//!
//! A write fails then, but the next write can be far off: the model may be reasoning, with nothing to
//! print. Without this it would go on generating for nobody.

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gravel_server::CancelToken;
use gravel_sys::stdout::wait_until_reader_gone;

/// Whether the reader of stdout is still there.
#[derive(Clone, Debug, Default)]
pub struct Reader(Arc<AtomicBool>);

impl Reader {
    /// Watches stdout on a thread of its own, and cancels the generation when its reader goes away.
    pub fn watch(cancel: CancelToken) -> io::Result<Self> {
        let reader = Self::default();
        let gone = Arc::clone(&reader.0);
        std::thread::Builder::new()
            .name("gravel-reader".to_owned())
            .spawn(move || {
                if wait_until_reader_gone() {
                    gone.store(true, Ordering::Release);
                    cancel.cancel();
                }
            })?;
        Ok(reader)
    }

    /// Whether the reader has gone away.
    pub fn is_gone(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}
