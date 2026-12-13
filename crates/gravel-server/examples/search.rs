//! Searches once with the real `DuckDuckGo`, to check by hand that its page still has the form this server reads.
//!
//! Usage: `search WORDS...`. It prints the results, or why there are none. No test runs it.

use std::io::Write as _;

use gravel_server::{DuckDuckGo, SearchError, SearchQuery, WebSearch as _};

fn main() -> Result<(), SearchError> {
    let query = SearchQuery {
        text: std::env::args().skip(1).collect::<Vec<_>>().join(" "),
        max_results: 8,
    };
    let results = DuckDuckGo::new()?.search(&query)?;
    let mut stdout = std::io::stdout().lock();
    for result in &results {
        let _ = writeln!(
            stdout,
            "{}\n  {}\n  {}",
            result.title, result.url, result.snippet
        );
    }

    let _ = writeln!(stdout, "{} results", results.len());
    Ok(())
}
