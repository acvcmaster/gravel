//! Notices at once when the reader of stdout goes away, as `head` does when it has enough.
//!
//! A write fails then, but the next write can be far off: the model may be reasoning, with nothing to
//! print. Without this it would go on generating for nobody.

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gravel_server::CancelToken;
use rustix::event::{PollFd, PollFlags, poll};
use rustix::io::Errno;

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
                if wait_until_gone() {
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

/// Blocks until nothing reads stdout any more. Returns false if that cannot be found out.
///
/// Errors and hang-ups are reported without asking for any event. A file never has either, so for one
/// this blocks until the process ends.
fn wait_until_gone() -> bool {
    let stdout = io::stdout();
    loop {
        let mut watched = [PollFd::new(&stdout, PollFlags::empty())];
        match poll(&mut watched, None) {
            Ok(_) => {
                let gone = PollFlags::ERR | PollFlags::HUP;
                return watched[0].revents().intersects(gone);
            }
            Err(Errno::INTR) => {}
            Err(_) => return false,
        }
    }
}
