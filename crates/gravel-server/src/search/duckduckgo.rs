//! Asks `DuckDuckGo`, through its page for browsers without JavaScript.
//!
//! There is no official interface for full results. `docs/spec/web-search.md` says what this relies on and how
//! `DuckDuckGo` refuses. A refusal is reported and nothing is done to get around it.

use super::https::{Answer, Https, USER_AGENT};
use super::page::{self, Page};
use super::{SearchError, SearchProvider, SearchQuery, SearchResult, WebSearch};

/// The only host that is ever asked.
const HOST: &str = "html.duckduckgo.com";

/// A web search through `DuckDuckGo`.
#[derive(Debug)]
pub struct DuckDuckGo {
    /// Talks to the host.
    https: Https,
}

/// Encodes a text for the body of a form.
fn form_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 3);
    for byte in text.bytes() {
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'*' => {
                out.push(char::from(byte));
            }
            b' ' => out.push('+'),
            _ => {
                let digit = |value: u8| char::from(b"0123456789ABCDEF"[usize::from(value & 15)]);
                out.extend(['%', digit(byte >> 4), digit(byte)]);
            }
        }
    }
    out
}

/// The request for a query. It is a `POST`, so that the query is in no address.
fn request(query: &str) -> String {
    let form = format!("q={}", form_encode(query));
    format!(
        "POST /html/ HTTP/1.1\r\nHost: {HOST}\r\nUser-Agent: {USER_AGENT}\r\nAccept: text/html\r\n\
         Accept-Encoding: identity\r\nContent-Type: application/x-www-form-urlencoded\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{form}",
        form.len()
    )
}

/// The error for an answer without results.
fn failed(message: impl Into<String>) -> SearchError {
    SearchError::Failed(message.into())
}

/// The results in an answer.
fn results((answer, max_results): (&Answer, usize)) -> Result<Vec<SearchResult>, SearchError> {
    match answer.status {
        200 => {}
        // 202 is the page with the captcha.
        202 | 403 | 418 | 429 => {
            return Err(SearchError::Blocked(format!(
                "DuckDuckGo refused the search (status {})",
                answer.status
            )));
        }
        300..=399 => {
            return Err(failed(
                "DuckDuckGo sent the search to another place, as it does for words like !w, and it was not followed",
            ));
        }
        status => {
            return Err(failed(format!(
                "DuckDuckGo could not search (status {status})"
            )));
        }
    }

    match page::read((&String::from_utf8_lossy(&answer.body), max_results)) {
        Page::Results(results) => Ok(results),
        Page::Blocked => Err(SearchError::Blocked(
            "DuckDuckGo asked for a captcha, which only a person may answer".to_owned(),
        )),
        Page::Unknown => Err(failed("DuckDuckGo's answer has an unknown form")),
    }
}

impl DuckDuckGo {
    /// Prepares the search. Nothing is sent yet.
    ///
    /// # Errors
    ///
    /// Fails if the TLS library refuses its own settings.
    pub fn new() -> Result<Self, SearchError> {
        Ok(Self {
            https: Https::new(HOST)?,
        })
    }
}

impl WebSearch for DuckDuckGo {
    fn provider(&self) -> SearchProvider {
        SearchProvider::Ddg
    }

    fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, SearchError> {
        let request = request(&query.text);
        let name = self.provider().name();
        let answer = self.https.ask((name, request.as_bytes()))?;
        results((&answer, query.max_results))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page with results.
    const RESULTS: &str = include_str!("pages/results.html");

    mod request {
        use super::*;

        #[test]
        fn is_honest_and_has_the_query_in_its_body() {
            let asked = request("a b&c=é");
            let (head, body) = asked.split_once("\r\n\r\n").unwrap();
            assert_eq!(body, "q=a+b%26c%3D%C3%A9");
            let lines: Vec<&str> = head.lines().collect();
            // The version follows Cargo.toml, so a release does not break this test.
            let agent = format!("User-Agent: Gravel/{}", env!("CARGO_PKG_VERSION"));
            assert_eq!(
                lines,
                [
                    "POST /html/ HTTP/1.1",
                    "Host: html.duckduckgo.com",
                    agent.as_str(),
                    "Accept: text/html",
                    "Accept-Encoding: identity",
                    "Content-Type: application/x-www-form-urlencoded",
                    "Content-Length: 18",
                    "Connection: close",
                ]
            );
        }
    }

    mod results {
        use super::*;

        /// The outcome of a status and a page.
        fn of((status, body): (u16, &str)) -> Result<Vec<SearchResult>, SearchError> {
            let answer = Answer {
                status,
                body: body.as_bytes().to_vec(),
                ..Answer::default()
            };
            super::results((&answer, 8))
        }

        #[test]
        fn tells_results_refusals_and_failures_apart() {
            assert_eq!(of((200, RESULTS)).unwrap().len(), 3);
            assert_eq!(
                of((200, include_str!("pages/nothing.html"))),
                Ok(Vec::new())
            );
            let captcha = include_str!("pages/captcha.html");
            for refused in [(200, captcha), (202, ""), (403, ""), (429, "")] {
                assert!(matches!(of(refused), Err(SearchError::Blocked(_))));
            }

            for broken in [(200, "<html>"), (302, ""), (500, ""), (404, "")] {
                assert!(matches!(of(broken), Err(SearchError::Failed(_))));
            }
        }

        #[test]
        fn takes_bytes_that_are_not_text() {
            let mut body = b"\xff\xfe".to_vec();
            body.extend_from_slice(RESULTS.as_bytes());
            let answer = Answer {
                status: 200,
                body,
                ..Answer::default()
            };
            assert_eq!(super::results((&answer, 8)).unwrap().len(), 3);
        }
    }
}
