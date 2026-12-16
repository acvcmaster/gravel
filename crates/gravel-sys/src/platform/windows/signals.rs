//! The console's control events, through `SetConsoleCtrlHandler`, delivered under the numbers of the Linux signals
//! that stand for them.

use std::io;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use windows_sys::Win32::System::Console::{
    CTRL_BREAK_EVENT, CTRL_C_EVENT, CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT,
    SetConsoleCtrlHandler,
};
use windows_sys::core::BOOL;

/// `SIGHUP` on Linux: the console window was closed.
pub(crate) const HANG_UP: i32 = 1;
/// `SIGINT` on Linux: Ctrl+C or Ctrl+Break.
pub(crate) const INTERRUPT: i32 = 2;
/// `SIGTERM` on Linux: the user logs off or the system shuts down.
pub(crate) const TERMINATE: i32 = 15;

/// How long the handler holds back the end of the process after a close, log-off or shutdown event, so that the
/// command can stop. Windows ends the process anyway after about 5 seconds for a close.
const HOLD: Duration = Duration::from_secs(4);

/// Where the handler sends what it catches: the signals wanted, and their receivers.
static LISTENERS: Mutex<Vec<(Vec<i32>, Sender<i32>)>> = Mutex::new(Vec::new());

/// The signal that a console event stands for.
fn signal_of(event: u32) -> Option<i32> {
    match event {
        CTRL_C_EVENT | CTRL_BREAK_EVENT => Some(INTERRUPT),
        CTRL_CLOSE_EVENT => Some(HANG_UP),
        CTRL_LOGOFF_EVENT | CTRL_SHUTDOWN_EVENT => Some(TERMINATE),
        _ => None,
    }
}

/// Called by Windows on a thread of its own. Returns true if a listener took the event, which keeps the default
/// handler, which ends the process, from running.
unsafe extern "system" fn handler(event: u32) -> BOOL {
    let Some(signal) = signal_of(event) else {
        return 0;
    };
    let listeners = LISTENERS.lock().unwrap_or_else(PoisonError::into_inner);
    let taken = listeners
        .iter()
        .filter(|(wanted, _)| wanted.contains(&signal))
        .fold(false, |taken, (_, sender)| {
            sender.send(signal).is_ok() || taken
        });
    drop(listeners);
    if taken && signal != INTERRUPT {
        // Windows ends the process when this returns.
        std::thread::sleep(HOLD);
    }

    BOOL::from(taken)
}

/// Console events that are delivered to [`Self::wait`] instead of ending the process.
pub(crate) struct Signals(Receiver<i32>);

impl Signals {
    /// Catches these signals from now on.
    pub(crate) fn new(signals: &[i32]) -> io::Result<Self> {
        if let Some(other) = signals
            .iter()
            .find(|signal| ![HANG_UP, INTERRUPT, TERMINATE].contains(signal))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("signal {other} has no console event on Windows"),
            ));
        }

        let (sender, receiver) = channel();
        let mut listeners = LISTENERS.lock().unwrap_or_else(PoisonError::into_inner);
        if listeners.is_empty() {
            // SAFETY: the handler is a function that lives as long as the process.
            if unsafe { SetConsoleCtrlHandler(Some(handler), 1) } == 0 {
                return Err(io::Error::last_os_error());
            }
        }

        listeners.push((signals.to_vec(), sender));
        Ok(Self(receiver))
    }

    /// Blocks until one of them arrives, and returns it.
    pub(crate) fn wait(&mut self) -> Option<i32> {
        self.0.recv().ok()
    }
}

#[cfg(test)]
mod tests {
    mod signal_of {
        use super::super::{HANG_UP, INTERRUPT, TERMINATE, signal_of};
        use windows_sys::Win32::System::Console::{
            CTRL_BREAK_EVENT, CTRL_C_EVENT, CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT,
            CTRL_SHUTDOWN_EVENT,
        };

        #[test]
        fn maps_each_console_event_to_its_linux_signal() {
            assert_eq!(signal_of(CTRL_C_EVENT), Some(INTERRUPT));
            assert_eq!(signal_of(CTRL_BREAK_EVENT), Some(INTERRUPT));
            assert_eq!(signal_of(CTRL_CLOSE_EVENT), Some(HANG_UP));
            assert_eq!(signal_of(CTRL_LOGOFF_EVENT), Some(TERMINATE));
            assert_eq!(signal_of(CTRL_SHUTDOWN_EVENT), Some(TERMINATE));
            assert_eq!(signal_of(99), None);
        }
    }

    mod signals {
        use super::super::{INTERRUPT, Signals, handler};

        #[test]
        fn delivers_a_caught_event_and_refuses_unknown_numbers() {
            assert!(Signals::new(&[9]).is_err());
            let mut signals = Signals::new(&[INTERRUPT]).unwrap();
            // SAFETY: the handler may be called from any thread, as Windows does.
            assert_eq!(unsafe { handler(0) }, 1);
            assert_eq!(signals.wait(), Some(INTERRUPT));
        }
    }
}
