//! The web search of the web page: its routes, the interface to whoever searches, and the limits on it.
//!
//! `docs/spec/web-search.md` says what leaves the machine and when. A query is private: it is in no log line and no
//! metric, and the error messages never repeat it.

mod duckduckgo;
mod exa;
mod gate;
mod https;
mod page;
mod text;

use std::sync::Arc;
use std::time::Duration;

use gravel_metrics::Outcome;
use serde_json::{Value, json};

use crate::connection::{Exchange, Finished};
use crate::error::{ApiError, ErrorKind};
use crate::http::ReadLimits;
use crate::json::{opt_u64, parse_object, req_str};

pub use duckduckgo::DuckDuckGo;
pub use exa::{Exa, ExaAnswer, ExaKey};
pub(crate) use gate::Gate;

/// The path of the page's settings.
pub(crate) const CONFIG_PATH: &str = "/web/config";

/// The path of the search.
pub(crate) const SEARCH_PATH: &str = "/web/search";

/// The most bytes in a request for a search.
const MAX_BODY: usize = 16 * 1024;

/// The most characters in a query.
const MAX_QUERY: usize = 400;

/// The results without `max_results`.
const DEFAULT_RESULTS: u64 = 8;

/// The most results that a request can ask for.
const MAX_RESULTS: u64 = 20;

/// Whose search it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SearchProvider {
    /// `DuckDuckGo`, through its page for browsers without JavaScript.
    #[default]
    Ddg,
    /// Exa, through its API.
    Exa,
}

impl SearchProvider {
    /// The name in options and for the page.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Ddg => "ddg",
            Self::Exa => "exa",
        }
    }

    /// The name for people.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ddg => "DuckDuckGo",
            Self::Exa => "Exa",
        }
    }
}

/// What to search for.
#[derive(Clone, PartialEq, Eq)]
pub struct SearchQuery {
    /// The words, without line breaks and control characters. They are private.
    pub text: String,
    /// The most results to return, at least 1.
    pub max_results: usize,
}

impl std::fmt::Debug for SearchQuery {
    /// Leaves the words out, so that no log can print them.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchQuery")
            .field("text", &"<redacted>")
            .field("max_results", &self.max_results)
            .finish()
    }
}

/// One page that a search found. All of it is text from strangers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchResult {
    /// The title, as plain text.
    pub title: String,
    /// The address, which starts with `http://` or `https://`.
    pub url: String,
    /// A piece of the page, as plain text. It can be empty.
    pub snippet: String,
}

/// Why a search gave no answer. The texts go to the client, and never hold the query.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SearchError {
    /// The search engine refused this client, or asked for a captcha.
    #[error("{0}")]
    Blocked(String),
    /// The search engine could not be reached, or gave an answer of unknown form.
    #[error("{0}")]
    Failed(String),
    /// Too many searches at once or in a short time, by this server's own limits or by the search engine's.
    #[error("{message}")]
    RateLimited {
        /// What to tell the client.
        message: String,
        /// How long the search engine wants to be left alone.
        wait: Duration,
    },
}

impl From<SearchError> for ApiError {
    fn from(error: SearchError) -> Self {
        let (kind, code) = match &error {
            SearchError::Blocked(_) => (ErrorKind::Upstream, "search_blocked"),
            SearchError::Failed(_) => (ErrorKind::Upstream, "search_failed"),
            SearchError::RateLimited { .. } => (ErrorKind::RateLimited, "search_rate_limited"),
        };
        Self {
            code: Some(code),
            ..Self::new(kind, error.to_string())
        }
    }
}

/// Something that searches the web. The server limits how often it is asked.
pub trait WebSearch: std::fmt::Debug + Send + Sync + 'static {
    /// Who answers, for the page to tell its reader.
    fn provider(&self) -> SearchProvider;

    /// Searches. This may block, but for a bounded time.
    ///
    /// # Errors
    ///
    /// Fails if there is no answer. No results are not an error.
    fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, SearchError>;
}

/// The limits on reading a request for a search, whose body is small.
pub(crate) fn read_limits(limits: &ReadLimits) -> ReadLimits {
    ReadLimits {
        max_body: limits.max_body.min(MAX_BODY),
        ..*limits
    }
}

/// Reads the body of a request.
fn parse(body: &[u8]) -> Result<SearchQuery, ApiError> {
    let object = parse_object(body)?;
    let text: String = req_str(&object, "query")?
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return Err(ApiError::invalid("query", "query is required"));
    }

    let length = text.chars().count();
    if length > MAX_QUERY {
        return Err(ApiError::invalid(
            "query",
            format!("query has {length} characters, and the limit is {MAX_QUERY}"),
        ));
    }

    let max_results = opt_u64(&object, "max_results")?.unwrap_or(DEFAULT_RESULTS);
    let max_results = usize::try_from(max_results)
        .ok()
        .filter(|_| (1..=MAX_RESULTS).contains(&max_results))
        .ok_or_else(|| {
            ApiError::invalid(
                "max_results",
                format!("max_results must be from 1 to {MAX_RESULTS}"),
            )
        })?;
    Ok(SearchQuery { text, max_results })
}

/// The response body.
fn body(query: &SearchQuery, results: &[SearchResult]) -> Value {
    let results: Vec<Value> = results
        .iter()
        .take(query.max_results)
        .map(|result| json!({"title": result.title, "url": result.url, "snippet": result.snippet}))
        .collect();
    json!({"query": query.text, "results": results})
}

/// The body of `GET /web/config`.
pub(crate) fn config(gate: Option<&Arc<Gate>>) -> Value {
    let mut config = json!({"web_search": gate.is_some()});
    if let Some(gate) = gate {
        config["web_search_provider"] = json!(gate.provider().id());
    }
    config
}

/// Serves `POST /web/search`.
pub(crate) fn search(exchange: &Exchange<'_>, request: &[u8]) -> Finished {
    let Some(gate) = &exchange.shared.search else {
        return exchange.send_error(&ApiError {
            code: Some("search_disabled"),
            ..ApiError::new(ErrorKind::NotFound, "this server has no web search")
        });
    };
    let outcome = parse(request).and_then(|query| {
        let results = gate.search(&query)?;
        Ok(body(&query, &results))
    });
    match outcome {
        Ok(body) => {
            exchange.send_json((200, &body));
            Finished::plain(200, Outcome::Ok)
        }
        Err(error) => exchange.send_error(&error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod parse {
        use super::*;

        /// Parses a JSON value.
        fn parse_json(value: &Value) -> Result<SearchQuery, ApiError> {
            parse(value.to_string().as_bytes())
        }

        #[test]
        fn cleans_the_query_and_has_a_default() {
            let query = parse_json(&json!({"query": "  a\n\tb\u{0} c "})).unwrap();
            assert_eq!(query.text, "a b c");
            assert_eq!(query.max_results, 8);
        }

        #[test]
        fn refuses_what_is_out_of_bounds_and_never_repeats_the_query() {
            let long = "secret".repeat(MAX_QUERY);
            for value in [
                json!({}),
                json!({"query": " \n"}),
                json!({"query": 1}),
                json!({"query": long}),
                json!({"query": "secret", "max_results": 0}),
                json!({"query": "secret", "max_results": 21}),
                json!({"query": "secret", "max_results": -1}),
                json!({"query": "secret", "max_results": u64::MAX}),
            ] {
                let error = parse_json(&value).unwrap_err();
                assert_eq!(error.kind, ErrorKind::Invalid);
                assert!(!error.message.contains("secret"));
            }

            // The limit counts characters, not bytes.
            let full = "東".repeat(MAX_QUERY);
            assert_eq!(parse_json(&json!({"query": full})).unwrap().text, full);
        }
    }

    mod debug {
        use super::*;

        #[test]
        fn never_prints_the_query() {
            let query = SearchQuery {
                text: "hunter2".to_owned(),
                max_results: 1,
            };
            assert!(!format!("{query:?}").contains("hunter2"));
        }
    }
}
