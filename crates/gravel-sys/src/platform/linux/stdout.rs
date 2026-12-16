//! Whether the reader of stdout is gone, through `poll`.

use std::io;

use rustix::event::{PollFd, PollFlags, poll};
use rustix::io::Errno;

/// Blocks until nothing reads stdout any more. Returns false if that cannot be found out.
///
/// Errors and hang-ups are reported without asking for any event. A file never has either, so for one
/// this blocks until the process ends.
pub(crate) fn wait_until_reader_gone() -> bool {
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
