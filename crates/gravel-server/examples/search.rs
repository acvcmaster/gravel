//! Searches once with the real `DuckDuckGo` or Exa, to check by hand that this server still understands it.
//!
//! Usage: `search ddg WORDS...`, or `search exa WORDS...` with the key in `GRAVEL_EXA_API_KEY`. `MAX_RESULTS` can set the
//! number of results, which is 8 without it. It prints the results and what Exa says it cost, or why there are none. No
//! test runs it.

use std::io::Write as _;

use gravel_server::{DuckDuckGo, Exa, ExaAnswer, ExaKey, SearchError, SearchQuery, WebSearch as _};

/// Searches with the provider that is named first.
fn search((provider, query): (&str, &SearchQuery)) -> Result<ExaAnswer, SearchError> {
    let fail = |message: &str| SearchError::Failed(message.to_owned());
    match provider {
        "ddg" => Ok(ExaAnswer {
            results: DuckDuckGo::new()?.search(query)?,
            cost: None,
        }),
        "exa" => {
            let key = std::env::var("GRAVEL_EXA_API_KEY")
                .ok()
                .and_then(ExaKey::new)
                .ok_or_else(|| fail("GRAVEL_EXA_API_KEY has no usable key"))?;
            Exa::new(key)?.ask(query)
        }
        _ => Err(fail("the first argument must be ddg or exa")),
    }
}

fn main() -> std::process::ExitCode {
    let mut arguments = std::env::args().skip(1);
    let provider = arguments.next().unwrap_or_default();
    let query = SearchQuery {
        text: arguments.collect::<Vec<_>>().join(" "),
        max_results: std::env::var("MAX_RESULTS")
            .ok()
            .and_then(|number| number.parse().ok())
            .unwrap_or(8),
    };
    let mut stdout = std::io::stdout().lock();
    match search((&provider, &query)) {
        Ok(answer) => {
            for result in &answer.results {
                let (title, url, snippet) = (&result.title, &result.url, &result.snippet);
                let _ = writeln!(stdout, "{title}\n  {url}\n  {snippet}");
            }

            let count = answer.results.len();
            let cost = answer.cost.map(|cost| format!(", ${cost}"));
            let _ = writeln!(stdout, "{count} results{}", cost.unwrap_or_default());
            std::process::ExitCode::SUCCESS
        }
        Err(error) => {
            let _ = writeln!(stdout, "{error:?}");
            std::process::ExitCode::FAILURE
        }
    }
}
