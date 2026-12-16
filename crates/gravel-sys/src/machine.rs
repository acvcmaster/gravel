//! Whether this machine can run Gravel at all, before anything else is checked.

/// Why Gravel cannot run on this machine, or `None` if it can. On macOS it needs Apple Silicon and the arm64 build
/// (owner, 2026-12-16); everywhere else this is `None`.
#[must_use]
pub fn refusal() -> Option<String> {
    #[cfg(target_os = "macos")]
    return crate::platform::machine::refusal();
    #[cfg(not(target_os = "macos"))]
    None
}
