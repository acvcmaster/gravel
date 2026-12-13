//! Asks Exa, through its official API.
//!
//! `docs/spec/web-search.md` has the settings, what they cost and what Exa does with a query.

use std::fmt;
use std::time::Duration;

use serde_json::{Value, json};

use super::https::{Answer, Https, USER_AGENT};
use super::text;
use super::{SearchError, SearchProvider, SearchQuery, SearchResult, WebSearch};

/// The only host that is ever asked, and that gets the key.
const HOST: &str = "api.exa.ai";

/// The characters of excerpts to ask for each result, which is also the most that is passed on.
const EXCERPT: usize = 1000;

/// How long nobody is asked after Exa's limit was reached, if it does not say.
const WAIT: Duration = Duration::from_secs(5);

/// Exa's API key. Nothing can print it: it has neither `Debug` nor `Display`.
pub struct ExaKey(String);

impl ExaKey {
    /// Wraps a key. `None` if it is empty or has characters that a header cannot have.
    #[must_use]
    pub fn new(key: String) -> Option<Self> {
        let is_fine = !key.is_empty() && key.bytes().all(|byte| byte.is_ascii_graphic());
        is_fine.then_some(Self(key))
    }
}

/// A web search through Exa.
pub struct Exa {
    /// Talks to the host.
    https: Https,
    /// Who pays.
    key: ExaKey,
}

impl fmt::Debug for Exa {
    /// Leaves the key out.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Exa").finish_non_exhaustive()
    }
}

/// What a search found, and what it cost.
#[derive(Debug, PartialEq)]
pub struct ExaAnswer {
    /// The results.
    pub results: Vec<SearchResult>,
    /// The cost in dollars, as Exa estimates it.
    pub cost: Option<f64>,
}

/// The request for a query. `lite` is the cheapest kind of search, and excerpts are in its price for up to 10 results.
fn request((key, query): (&ExaKey, &SearchQuery)) -> String {
    let body = json!({
        "query": query.text,
        "type": "lite",
        "numResults": query.max_results,
        "contents": {"highlights": {"maxCharacters": EXCERPT}},
    })
    .to_string();
    format!(
        "POST /search HTTP/1.1\r\nHost: {HOST}\r\nUser-Agent: {USER_AGENT}\r\nx-api-key: {}\r\n\
         Accept: application/json\r\nAccept-Encoding: identity\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        key.0,
        body.len()
    )
}

/// The error for an answer that is none. Exa's own text is not used, because it may repeat what was sent.
fn refusal(answer: &Answer) -> SearchError {
    let body: Value = serde_json::from_slice(&answer.body).unwrap_or_default();
    let reason = match (answer.status, body["tag"].as_str().unwrap_or_default()) {
        (429, _) => {
            return SearchError::RateLimited {
                message: "Exa's own limit on searches is reached, try again soon".to_owned(),
                wait: answer.retry_after.unwrap_or(WAIT),
            };
        }
        (401, _) | (402, "X402_PAYMENT_REQUIRED") => {
            "Exa does not accept the key in GRAVEL_EXA_API_KEY"
        }
        (402, "API_KEY_BUDGET_EXCEEDED" | "TEAM_BUDGET_EXCEEDED") => {
            "the budget that was set for the Exa key is used up"
        }
        (402, _) => "the Exa account has no credit left",
        (403, "PROHIBITED_CONTENT" | "CONTENT_FILTER_ERROR") => {
            "Exa refused to search for this, by its rules on content"
        }
        (403, _) => "Exa does not let this account search",
        (300..=399, _) => "Exa sent the search to another place, and it was not followed",
        (503, _) => "Exa is overloaded",
        (status, _) => {
            return SearchError::Failed(format!("Exa could not search (status {status})"));
        }
    };
    SearchError::Failed(reason.to_owned())
}

/// The result in an entry of the answer, if it is one to show.
fn result(entry: &Value) -> Option<SearchResult> {
    let url = entry["url"].as_str()?.to_owned();
    // A page without a title is still of use by its address.
    let title = entry["title"]
        .as_str()
        .filter(|title| !title.trim().is_empty())
        .unwrap_or(&url);
    let excerpts: Vec<&str> = entry["highlights"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    text::result((title, url.clone(), &excerpts.join(" … ")))
}

/// Reads an answer.
fn read((answer, max_results): (&Answer, usize)) -> Result<ExaAnswer, SearchError> {
    if answer.status != 200 {
        return Err(refusal(answer));
    }

    // The parser refuses deep nesting, and the size was limited while reading.
    let body: Value = serde_json::from_slice(&answer.body).unwrap_or_default();
    let entries = body["results"]
        .as_array()
        .ok_or_else(|| SearchError::Failed("Exa's answer has an unknown form".to_owned()))?;
    let mut results = Vec::new();
    for found in entries.iter().filter_map(result) {
        if results.len() == max_results {
            break;
        }

        text::add(&mut results, found);
    }

    Ok(ExaAnswer {
        results,
        cost: body["costDollars"]["total"].as_f64(),
    })
}

impl Exa {
    /// Prepares the search. Nothing is sent yet, so a wrong key is only noticed by the first search.
    ///
    /// # Errors
    ///
    /// Fails if the TLS library refuses its own settings.
    pub fn new(key: ExaKey) -> Result<Self, SearchError> {
        Ok(Self {
            https: Https::new(HOST)?,
            key,
        })
    }

    /// Searches, and tells what it cost.
    ///
    /// # Errors
    ///
    /// See [`WebSearch::search`].
    pub fn ask(&self, query: &SearchQuery) -> Result<ExaAnswer, SearchError> {
        let request = request((&self.key, query));
        let answer = self
            .https
            .ask((self.provider().name(), request.as_bytes()))?;
        read((&answer, query.max_results))
    }
}

impl WebSearch for Exa {
    fn provider(&self) -> SearchProvider {
        SearchProvider::Exa
    }

    fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, SearchError> {
        let answer = self.ask(query)?;
        if let Some(cost) = answer.cost {
            tracing::info!("a search with Exa cost ${cost}");
        }

        Ok(answer.results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key that no service knows.
    const KEY: &str = "invented-key";

    /// An answer with this status and body.
    fn answer((status, body): (u16, &str)) -> Answer {
        Answer {
            status,
            body: body.as_bytes().to_vec(),
            ..Answer::default()
        }
    }

    /// An answer in the documented form, with these results.
    fn found(results: &Value) -> Answer {
        let body = json!({
            "requestId": "req_1",
            "results": results,
            "costDollars": {"total": 0.004, "search": {"neural": 0.004}},
            "searchTime": 430.5,
        });
        answer((200, &body.to_string()))
    }

    mod request {
        use super::*;

        #[test]
        fn has_the_key_in_one_header_and_the_cheapest_settings() {
            let query = SearchQuery {
                text: "東京 \"a\"\\".to_owned(),
                max_results: 3,
            };
            let key = ExaKey::new(KEY.to_owned()).unwrap();
            let sent = super::request((&key, &query));
            let (head, body) = sent.split_once("\r\n\r\n").unwrap();
            assert!(head.starts_with("POST /search HTTP/1.1\r\nHost: api.exa.ai\r\n"));
            assert!(head.contains("\r\nx-api-key: invented-key\r\n"));
            assert!(head.contains(&format!("\r\nContent-Length: {}\r\n", body.len())));
            assert_eq!(sent.matches(KEY).count(), 1);
            assert_eq!(
                serde_json::from_str::<Value>(body).unwrap(),
                json!({
                    "query": "東京 \"a\"\\",
                    "type": "lite",
                    "numResults": 3,
                    "contents": {"highlights": {"maxCharacters": 1000}},
                })
            );
        }
    }

    mod key {
        use super::*;

        #[test]
        fn is_refused_if_it_could_add_a_header() {
            for key in ["", "a b", "a\r\nHost: evil.example", "é"] {
                assert!(ExaKey::new(key.to_owned()).is_none());
            }
        }

        #[test]
        fn is_in_no_debug_output() {
            let exa = Exa::new(ExaKey::new(KEY.to_owned()).unwrap()).unwrap();
            assert!(!format!("{exa:?}").contains(KEY));
        }
    }

    mod read {
        use super::*;

        #[test]
        fn takes_titles_addresses_excerpts_and_the_cost() {
            let body = found(&json!([
                {
                    "title": "Basalt\u{202e}",
                    "url": "https://basalt.example/",
                    "publishedDate": "2025-01-15T00:00:00.000Z",
                    "author": null,
                    "id": "doc_1",
                    "highlights": ["A dark\nrock.", "Very old."],
                },
                {"title": "The same again", "url": "https://basalt.example/"},
                {"title": null, "url": "https://untitled.example/"},
                {"title": "Not an address", "url": "javascript:alert(1)"},
                {"title": "No address"},
                7,
            ]));
            let got = super::read((&body, 8)).unwrap();
            assert_eq!(got.cost, Some(0.004));
            let parts: Vec<_> = got
                .results
                .iter()
                .map(|r| (r.title.as_str(), r.url.as_str(), r.snippet.as_str()))
                .collect();
            let untitled = "https://untitled.example/";
            assert_eq!(
                parts,
                [
                    (
                        "Basalt",
                        "https://basalt.example/",
                        "A dark rock. … Very old."
                    ),
                    (untitled, untitled, ""),
                ]
            );
        }

        #[test]
        fn returns_no_more_than_asked_for_and_no_long_texts() {
            let entry = |number: u32| json!({"title": "t".repeat(5000), "url": format!("https://a.example/{number}"), "highlights": ["h".repeat(5000)]});
            let many: Vec<Value> = (0..30).map(entry).collect();
            let got = super::read((&found(&json!(many)), 2)).unwrap().results;
            assert_eq!(got.len(), 2);
            assert_eq!(got[0].title.chars().count(), 301);
            assert_eq!(got[0].snippet.chars().count(), 1001);
        }

        #[test]
        fn tells_nothing_found_from_an_unknown_form() {
            assert_eq!(super::read((&found(&json!([])), 8)).unwrap().results, []);
            let deep = format!("{{\"results\":{}", "[".repeat(1_000_000));
            for body in ["", "{", "[]", "{}", "{\"results\": {}}", &deep] {
                let error = super::read((&answer((200, body)), 8)).unwrap_err();
                assert!(matches!(error, SearchError::Failed(_)));
            }
        }

        #[test]
        fn tells_a_wrong_key_no_credit_and_a_limit_apart() {
            let of = |status: u16, tag: &str| {
                let body =
                    json!({"requestId": "1", "error": "invented-key secret words", "tag": tag});
                super::read((&answer((status, &body.to_string())), 8)).unwrap_err()
            };
            let mut seen = Vec::new();
            for (status, tag, part) in [
                (401, "INVALID_API_KEY", "GRAVEL_EXA_API_KEY"),
                (402, "NO_MORE_CREDITS", "no credit"),
                (402, "API_KEY_BUDGET_EXCEEDED", "budget"),
                (403, "PROHIBITED_CONTENT", "rules on content"),
                (403, "TEAM_BLOCKED", "this account"),
                (302, "", "not followed"),
                (503, "SERVICE_OVERLOADED", "overloaded"),
                (500, "", "status 500"),
            ] {
                let error = of(status, tag);
                assert!(matches!(error, SearchError::Failed(_)), "{tag}");
                let message = error.to_string();
                assert!(message.contains(part), "{message}");
                assert!(!message.contains("secret") && !message.contains(KEY));
                assert!(!seen.contains(&message), "{message}");
                seen.push(message);
            }

            let limited = of(429, "RATE_LIMIT_EXCEEDED");
            assert!(matches!(limited, SearchError::RateLimited { wait, .. } if wait == WAIT));
            let wait = Duration::from_secs(30);
            let told = Answer {
                status: 429,
                retry_after: Some(wait),
                ..Answer::default()
            };
            let limited = super::read((&told, 8)).unwrap_err();
            assert!(matches!(limited, SearchError::RateLimited { wait: got, .. } if got == wait));
        }
    }
}
