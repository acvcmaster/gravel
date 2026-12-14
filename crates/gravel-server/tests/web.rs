//! The web page over real sockets: its routes and headers, the option to turn it off, and what websites may do.
//!
//! The page's own code is tested by `tests/web/*.test.mjs` and, in a real browser, by `tests/web/browser.mjs`. The ignored
//! tests at the end run them.

#![allow(clippy::unwrap_used, reason = "a failed unwrap is a failed test")]

mod common;

use std::path::Path;
use std::process::Command;

use common::{Response, TestServer};
use gravel_metrics::{Api, Outcome};
use gravel_server::{ApiKey, ServerConfig};
use serde_json::{Value, json};

/// The chat endpoint.
const CHAT: &str = "/v1/chat/completions";

/// A chat request.
fn chat() -> Value {
    json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
}

/// Sends a request without a body and reads the whole response.
fn request(server: &TestServer, (method, path, headers): (&str, &str, &str)) -> Response {
    let mut client = server.client();
    client.send(format!("{method} {path} HTTP/1.1\r\nHost: x\r\n{headers}\r\n").as_bytes());
    if method == "HEAD" {
        return Response {
            head: client.read_head(),
            body: Vec::new(),
        };
    }

    client.read_response()
}

/// Checks the headers that protect the page.
fn assert_protected(response: &Response) {
    let header = |name| response.head.header(name).unwrap_or_default();
    let policy = header("content-security-policy");
    for rule in [
        "default-src 'none'",
        "script-src 'self';",
        "style-src 'self';",
        // The reader's own images are shown from memory. Nothing else is allowed.
        "img-src 'self' blob:;",
        "connect-src 'self';",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
        "require-trusted-types-for 'script'",
    ] {
        assert!(policy.contains(rule), "{rule}: {policy}");
    }

    assert!(!policy.contains("unsafe"), "{policy}");
    assert_eq!(header("x-content-type-options"), "nosniff");
    assert_eq!(header("x-frame-options"), "DENY");
    assert_eq!(header("referrer-policy"), "no-referrer");
    assert_eq!(header("x-dns-prefetch-control"), "off");
    assert_eq!(header("cross-origin-resource-policy"), "same-origin");
    assert_eq!(header("access-control-allow-origin"), "");
}

#[test]
fn the_page_and_its_files_answer_beside_the_apis() {
    let server = TestServer::start();
    for (path, content_type, start) in [
        ("/", "text/html; charset=utf-8", "<!doctype html>"),
        ("/?q=1", "text/html; charset=utf-8", "<!doctype html>"),
        ("/web/style.css", "text/css; charset=utf-8", "/*"),
        ("/web/app.js", "text/javascript; charset=utf-8", "/*!"),
        ("/web/mark.svg", "image/svg+xml", "<svg"),
        (
            "/web/licenses/strata.txt",
            "text/plain; charset=utf-8",
            "MIT License",
        ),
    ] {
        let response = request(&server, ("GET", path, ""));
        assert_eq!(response.head.status, 200, "{path}");
        assert_eq!(response.head.header("content-type"), Some(content_type));
        assert!(response.text().starts_with(start), "{path}");
        assert_protected(&response);
    }

    assert_eq!(request(&server, ("GET", "/v1/models", "")).head.status, 200);
    let unknown = request(&server, ("GET", "/web/../Cargo.toml", ""));
    assert_eq!(unknown.head.status, 404);
}

#[test]
fn head_has_the_headers_and_no_body() {
    let server = TestServer::start();
    let full = request(&server, ("GET", "/", ""));
    let mut client = server.client();
    client.send(b"HEAD / HTTP/1.1\r\nHost: x\r\n\r\nGET /healthz HTTP/1.1\r\nHost: x\r\n\r\n");
    let head = client.read_head();
    assert_eq!(head.status, 200);
    assert_eq!(
        head.header("content-length"),
        Some(full.body.len().to_string().as_str())
    );
    assert_eq!(head.header("etag"), full.head.header("etag"));
    // A body would be in front of this answer.
    assert_eq!(client.read_response().json()["status"], "ok");
}

#[test]
fn a_browser_asks_again_and_keeps_what_did_not_change() {
    let server = TestServer::start();
    let first = request(&server, ("GET", "/web/app.js", ""));
    assert_eq!(first.head.header("cache-control"), Some("no-cache"));
    let tag = first.head.header("etag").unwrap();
    let other = request(&server, ("GET", "/web/style.css", ""));
    assert_ne!(other.head.header("etag"), Some(tag));

    let mut client = server.client();
    let ask =
        |tag: &str| format!("GET /web/app.js HTTP/1.1\r\nHost: x\r\nIf-None-Match: {tag}\r\n\r\n");
    client.send(ask(tag).as_bytes());
    let known = client.read_head();
    assert_eq!(known.status, 304);
    assert_eq!(known.header("etag"), Some(tag));
    client.send(ask("\"old\"").as_bytes());
    let response = client.read_response();
    assert_eq!(response.head.status, 200);
    assert_eq!(response.body, first.body);
}

#[test]
fn no_answer_of_the_api_can_pass_for_a_page_or_a_script() {
    let server = TestServer::start();
    for path in ["/v1/models", "/v1/models/<script>", "/<script>", "/metrics"] {
        let head = request(&server, ("GET", path, "")).head;
        assert_eq!(head.header("x-content-type-options"), Some("nosniff"));
        assert!(!head.header("content-type").unwrap().contains("html"));
    }
}

#[test]
fn other_methods_are_refused_with_the_allowed_ones() {
    let server = TestServer::start();
    let response = request(&server, ("POST", "/", "Content-Length: 0\r\n"));
    assert_eq!(response.head.status, 405);
    assert_eq!(response.head.header("allow"), Some("GET, HEAD"));
}

#[test]
fn the_page_can_be_turned_off_and_then_nothing_is_there() {
    let server = TestServer::with(ServerConfig {
        web_ui: false,
        ..ServerConfig::default()
    });
    for path in ["/", "/web/app.js"] {
        let response = request(&server, ("GET", path, ""));
        assert_eq!(response.head.status, 404, "{path}");
        assert_eq!(
            response.json()["error"]["message"],
            format!("no such endpoint: {path}")
        );
    }

    assert_eq!(request(&server, ("GET", "/v1/models", "")).head.status, 200);
}

#[test]
fn the_page_is_public_and_the_api_behind_it_is_not() {
    let server = TestServer::with(ServerConfig {
        api_key: Some(ApiKey::new("s3cret")),
        ..ServerConfig::default()
    });
    let page = request(&server, ("GET", "/", ""));
    assert_eq!(page.head.status, 200);
    assert!(!page.text().contains("s3cret"));
    assert_eq!(request(&server, ("GET", "/v1/models", "")).head.status, 401);
    let key = "Authorization: Bearer s3cret\r\n";
    assert_eq!(
        request(&server, ("GET", "/v1/models", key)).head.status,
        200
    );
}

#[test]
fn the_page_stays_out_of_the_request_metrics() {
    let server = TestServer::start();
    request(&server, ("GET", "/", ""));
    request(&server, ("GET", "/v1/models", ""));
    server.expect_count(((Api::OpenAiModels, Outcome::Ok), 1));
    assert_eq!(server.count((Api::Other, Outcome::Ok)), 0);
}

#[test]
fn a_website_cannot_make_the_engine_work() {
    let server = TestServer::start();
    // What a form or a fetch without CORS can send from any page.
    for headers in [
        "Origin: https://evil.example\r\nSec-Fetch-Site: cross-site\r\n",
        "Origin: https://evil.example\r\n",
        "Origin: null\r\n",
        "Origin: http://127.0.0.1:1\r\n",
    ] {
        for path in [CHAT, "/v1/completions", "/v1/messages"] {
            let response = server.client().exchange((path, &chat(), headers));
            assert_eq!(response.head.status, 403, "{headers}");
            assert_eq!(response.head.header("access-control-allow-origin"), None);
        }
    }

    let error = server
        .client()
        .exchange((CHAT, &chat(), "Origin: null\r\n"))
        .json();
    assert_eq!(error["error"]["code"], "cross_origin_request");
    let anthropic = server
        .client()
        .exchange(("/v1/messages", &chat(), "Origin: null\r\n"));
    assert_eq!(anthropic.json()["error"]["type"], "permission_error");
    assert!(server.mock.last_chat().is_none());
    assert!(server.mock.last_completion().is_none());
}

#[test]
fn a_rebound_name_cannot_use_the_engine_either() {
    let server = TestServer::start();
    let mut client = server.client();
    let body = chat().to_string();
    let length = body.len();
    let request = format!(
        "POST {CHAT} HTTP/1.1\r\nHost: evil.example:8080\r\nOrigin: http://evil.example:8080\r\n\
         Content-Type: application/json\r\nContent-Length: {length}\r\n\r\n{body}"
    );
    client.send(request.as_bytes());
    assert_eq!(client.read_response().head.status, 403);
    assert!(server.mock.last_chat().is_none());
}

#[test]
fn the_own_page_and_every_other_client_work_as_before() {
    let server = TestServer::start();
    // The test client's host is "x".
    for headers in [
        "",
        "Origin: http://x\r\n",
        "Origin: http://x\r\nSec-Fetch-Site: same-origin\r\n",
        "Origin: chrome-extension://abc\r\nSec-Fetch-Site: cross-site\r\n",
        "Sec-Fetch-Mode: cors\r\nUser-Agent: node\r\n",
    ] {
        let response = server.client().exchange((CHAT, &chat(), headers));
        assert_eq!(response.head.status, 200, "{headers}");
    }
}

#[test]
fn with_a_key_only_the_key_counts() {
    let server = TestServer::with(ServerConfig {
        api_key: Some(ApiKey::new("s3cret")),
        ..ServerConfig::default()
    });
    let foreign = "Origin: https://mine.example\r\nAuthorization: Bearer s3cret\r\n";
    let response = server.client().exchange((CHAT, &chat(), foreign));
    assert_eq!(response.head.status, 200);
    let response = server
        .client()
        .exchange((CHAT, &chat(), "Origin: https://mine.example\r\n"));
    assert_eq!(response.head.status, 401);
}

/// Runs a script with Node.
fn node(arguments: &[&str]) {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/web");
    let status = Command::new("node")
        .args(arguments)
        .current_dir(directory)
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
#[ignore = "needs Node"]
fn the_scripts_of_the_page_pass_their_tests() {
    node(&[
        "--test",
        "page.test.mjs",
        "metrics.test.mjs",
        "tools.test.mjs",
        "images.test.mjs",
        "compact.test.mjs",
    ]);
}

/// Copies a directory without what npm puts there.
fn copy((from, to): (&Path, &Path)) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let (source, target) = (entry.path(), to.join(entry.file_name()));
        if entry.file_name() == "node_modules" {
            continue;
        }

        if entry.file_type().unwrap().is_dir() {
            copy((&source, &target));
            continue;
        }

        std::fs::copy(&source, &target).unwrap();
    }
}

#[test]
#[ignore = "needs Node and npm, and a network or npm's cache"]
fn the_built_scripts_are_those_that_the_lockfile_gives() {
    let web = Path::new(env!("CARGO_MANIFEST_DIR")).join("web");
    let fresh = Path::new(env!("CARGO_TARGET_TMPDIR")).join("web-build");
    let _ = std::fs::remove_dir_all(&fresh);
    copy((&web, &fresh));
    std::fs::remove_dir_all(fresh.join("dist")).unwrap();
    let status = Command::new("npm")
        .args(["run", "build"])
        .current_dir(&fresh)
        .status()
        .unwrap();
    assert!(status.success());
    for name in ["app.js", "theme.js"] {
        let read = |root: &Path| std::fs::read(root.join("dist").join(name)).unwrap();
        assert!(read(&web) == read(&fresh), "{name} is another one");
    }
}

#[test]
#[ignore = "needs Node and Firefox, and the example mock_server to be built"]
fn the_page_works_in_a_browser() {
    let test = std::env::current_exe().unwrap();
    // Where cargo puts this test within the profile's directory depends on its version.
    let server = test
        .ancestors()
        .map(|directory| directory.join("examples/mock_server"))
        .find(|server| server.exists())
        .unwrap_or_else(|| panic!("build the example mock_server first"));
    let server = server.to_str().unwrap();
    node(&["browser.mjs", server]);
    node(&["dashboard.mjs", server]);
    node(&["tools.mjs", server]);
    node(&["images.mjs", server]);
}
