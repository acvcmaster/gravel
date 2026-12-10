//! Ends a command on a signal: gracefully if it reacts, and for sure if it does not.

use std::time::Duration;

use signal_hook::iterator::Signals;

/// How long a command may take to stop on its own.
const GRACE: Duration = Duration::from_millis(500);

/// What to do about a signal.
pub struct Reaction<F> {
    /// Asks the command to stop. Takes the signal's number.
    pub ask: F,
    /// The last thing to do before the process ends, if the command did not stop in time.
    pub last: fn(),
}

/// Reacts to the first of these signals, on a thread of its own.
///
/// Some waits never look at a flag: connecting, writing to a full pipe, and reading keys from a
/// terminal that is gone, where `crossterm` 0.29 loops without end. So the process is ended after a
/// grace period.
pub fn watch<F>(signals: &[i32], reaction: Reaction<F>) -> std::io::Result<()>
where
    F: FnOnce(u8) + Send + 'static,
{
    let mut signals = Signals::new(signals)?;
    std::thread::Builder::new()
        .name("gravel-signal".to_owned())
        .spawn(move || {
            let Some(signal) = signals.forever().next() else {
                return;
            };
            (reaction.ask)(u8::try_from(signal).unwrap_or_default());
            std::thread::sleep(GRACE);
            (reaction.last)();
            std::process::exit(128 + signal);
        })?;
    Ok(())
}
