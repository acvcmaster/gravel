//! The web search and the page's settings over real sockets, with a made-up search behind them.

#![allow(clippy::unwrap_used, reason = "a failed unwrap is a failed test")]

mod common;

use std::sync::{Arc, Mutex};

use common::{Response, TestServer};
use gravel_metrics::{Api, Outcome};
use gravel_server::mock::MockSearch;
use gravel_server::{
    ApiKey, SearchError, SearchProvider, SearchQuery, SearchResult, ServerConfig, WebSearch,
};
use serde_json::{Value, json};

/// The search endpoint.
const SEARCH: &str = "/web/search";

/// Settings with the made-up search.
fn config() -> ServerConfig {
    ServerConfig {
        web_search: Some(Arc::new(MockSearch::default())),
        ..ServerConfig::default()
    }
}

/// Reads the page's settings.
fn page_config(server: &TestServer) -> Response {
    let mut client = server.client();
    client.get("/web/config");
    client.read_response()
}

/// Searches with these header lines.
fn search(server: &TestServer, (body, headers): (&Value, &str)) -> Response {
    server.client().exchange((SEARCH, body, headers))
}

/// Remembers the queries it got.
#[derive(Debug, Default)]
struct Recorder(Mutex<Vec<SearchQuery>>);

impl WebSearch for Recorder {
    fn provider(&self) -> SearchProvider {
        SearchProvider::Ddg
    }

    fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>, SearchError> {
        self.0.lock().unwrap().push(query.clone());
        // More than was asked for.
        let result = SearchResult {
            title: "t".into(),
            url: "https://a.example/".into(),
            snippet: "s".into(),
        };
        Ok(vec![result; query.max_results + 3])
    }
}

#[test]
fn a_search_returns_titles_addresses_and_snippets() {
    let recorder = Arc::new(Recorder::default());
    let server = TestServer::with(ServerConfig {
        web_search: Some(Arc::<Recorder>::clone(&recorder)),
        ..ServerConfig::default()
    });
    let response = search(&server, (&json!({"query": " a\nb ", "max_results": 2}), ""));
    assert_eq!(response.head.status, 200);
    let result = json!({"title": "t", "url": "https://a.example/", "snippet": "s"});
    assert_eq!(
        response.json(),
        json!({"query": "a b", "results": [result, result]})
    );
    assert_eq!(recorder.0.lock().unwrap()[0].text, "a b");
}

#[test]
fn the_page_learns_whether_there_is_a_search() {
    for (provider, id) in [(SearchProvider::Ddg, "ddg"), (SearchProvider::Exa, "exa")] {
        let server = TestServer::with(ServerConfig {
            web_search: Some(Arc::new(MockSearch { provider })),
            ..ServerConfig::default()
        });
        assert_eq!(
            page_config(&server).json(),
            json!({"web_search": true, "web_search_provider": id})
        );
    }

    let without = TestServer::start();
    assert_eq!(page_config(&without).json(), json!({"web_search": false}));
    let refused = search(&without, (&json!({"query": "a"}), ""));
    assert_eq!(refused.head.status, 404);
    assert_eq!(refused.json()["error"]["code"], "search_disabled");
}

#[test]
fn without_the_page_neither_route_is_there() {
    let server = TestServer::with(ServerConfig {
        web_ui: false,
        ..config()
    });
    assert_eq!(page_config(&server).head.status, 404);
    let response = search(&server, (&json!({"query": "a"}), ""));
    assert_eq!(response.head.status, 404);
    assert_eq!(response.json()["error"]["code"], Value::Null);
}

#[test]
fn errors_have_the_form_of_the_openai_api_and_their_codes() {
    let server = TestServer::with(config());
    for (word, status, code) in [
        ("__failed__", 502, "search_failed"),
        ("__limited__", 429, "search_rate_limited"),
        ("__blocked__", 502, "search_blocked"),
        // Nobody is asked for a while after that.
        ("a", 502, "search_blocked"),
    ] {
        let response = search(&server, (&json!({"query": format!("{word} secret")}), ""));
        assert_eq!(response.head.status, status, "{word}");
        assert_eq!(response.json()["error"]["code"], code, "{word}");
        assert!(!response.text().contains("secret"));
    }

    let wrong = {
        let mut client = server.client();
        client.get(SEARCH);
        client.read_response()
    };
    assert_eq!(wrong.head.status, 405);
    assert_eq!(wrong.head.header("allow"), Some("POST"));
}

#[test]
fn a_request_that_is_too_large_is_refused_before_it_is_read() {
    let server = TestServer::with(config());
    let response = search(&server, (&json!({"query": "a".repeat(20_000)}), ""));
    assert_eq!(response.head.status, 413);
}

#[test]
fn a_website_cannot_search_through_the_server() {
    let recorder = Arc::new(Recorder::default());
    let server = TestServer::with(ServerConfig {
        web_search: Some(Arc::<Recorder>::clone(&recorder)),
        ..ServerConfig::default()
    });
    for headers in [
        "Origin: https://evil.example\r\nSec-Fetch-Site: cross-site\r\n",
        "Origin: null\r\n",
    ] {
        let response = search(&server, (&json!({"query": "a"}), headers));
        assert_eq!(response.head.status, 403, "{headers}");
        assert_eq!(response.json()["error"]["code"], "cross_origin_request");
    }

    assert!(recorder.0.lock().unwrap().is_empty());
    // The test client's host is "x".
    let own = search(&server, (&json!({"query": "a"}), "Origin: http://x\r\n"));
    assert_eq!(own.head.status, 200);
}

#[test]
fn a_search_needs_the_api_key_and_the_settings_do_not() {
    let server = TestServer::with(ServerConfig {
        api_key: Some(ApiKey::new("s3cret")),
        ..config()
    });
    assert_eq!(page_config(&server).head.status, 200);
    let body = json!({"query": "a"});
    let refused = search(&server, (&body, "Origin: http://x\r\n"));
    assert_eq!(refused.head.status, 401);
    let key = "Authorization: Bearer s3cret\r\n";
    assert_eq!(search(&server, (&body, key)).head.status, 200);
}

#[test]
fn a_query_is_in_no_metric() {
    let server = TestServer::with(config());
    search(&server, (&json!({"query": "hunter2"}), ""));
    server.expect_count(((Api::Other, Outcome::Ok), 1));
    assert!(!server.metrics.render_prometheus().contains("hunter2"));
}
