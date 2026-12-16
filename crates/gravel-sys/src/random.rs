//! Random bytes from the operating system, for ids that must not be guessed.

use crate::platform;

/// Fills `buffer` with random bytes from the operating system: `/dev/urandom` on Linux, `ProcessPrng` on Windows.
///
/// # Errors
///
/// Returns the error of the operating system if it cannot give them.
pub fn fill(buffer: &mut [u8]) -> std::io::Result<()> {
    platform::random::fill(buffer)
}

#[cfg(test)]
mod tests {
    mod fill {
        use super::super::fill;

        #[test]
        fn gives_different_bytes_each_time() {
            let (mut first, mut second) = ([0u8; 16], [0u8; 16]);
            fill(&mut first).unwrap();
            fill(&mut second).unwrap();
            assert_ne!(first, second);
            assert_ne!(first, [0u8; 16]);
        }
    }
}
