//! Keeps websites from using the server through the browser of someone who can reach it.
//!
//! A page on any website can make a browser send a `POST` to `http://127.0.0.1:8080`. Without CORS headers it cannot read
//! the answer, but the engine would still work for it. And after DNS rebinding, where the website's own name suddenly
//! leads to this machine, the browser takes both for the same site and lets the page read everything.
//!
//! Browsers say who asks: they put `Origin` in every such request, and a page cannot change or remove it. SDKs, curl and
//! servers do not send it, so nothing changes for them. The check is only needed without an API key, because no website
//! knows the key.

use std::net::IpAddr;

use crate::error::{ApiError, ErrorKind};
use crate::http::Head;

/// The names under which a machine is known only on its own network. A website cannot have one.
const LOCAL_SUFFIXES: [&str; 5] = [".localhost", ".local", ".lan", ".internal", ".home.arpa"];

/// The error for a request that a website made.
fn refused(message: &str) -> ApiError {
    ApiError {
        code: Some("cross_origin_request"),
        ..ApiError::new(ErrorKind::Forbidden, message)
    }
}

/// The host of `host`, `host:port` or `[address]:port`.
fn host_of(authority: &str) -> &str {
    if let Some(rest) = authority.strip_prefix('[') {
        return rest.split(']').next().unwrap_or(rest);
    }

    authority.split(':').next().unwrap_or(authority)
}

/// Whether a host can only be this machine or its network: an address, a name without a dot, or a local name.
fn is_local(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if host.parse::<IpAddr>().is_ok() {
        return true;
    }

    !host.is_empty()
        && (!host.contains('.') || LOCAL_SUFFIXES.iter().any(|suffix| host.ends_with(suffix)))
}

/// Refuses a request that would make the server do something, if a website sent it. Call it only without an API key.
pub(crate) fn check(head: &Head) -> Result<(), ApiError> {
    if matches!(head.method.as_str(), "GET" | "HEAD" | "OPTIONS") {
        return Ok(());
    }

    let Some(origin) = head.header("origin") else {
        return Ok(());
    };
    let origin = String::from_utf8_lossy(origin).to_ascii_lowercase();
    let authority = match origin.split_once("://") {
        Some(("http" | "https", authority)) => Some(authority),
        // Browser extensions and desktop apps have schemes of their own, which no website can have.
        Some(_) => return Ok(()),
        // "null": a sandboxed frame, for example.
        None => None,
    };
    let foreign = || {
        refused(
            "a website made this request. Only the server's own page may, unless the server has an API key \
             (GRAVEL_API_KEY)",
        )
    };
    match head.header("sec-fetch-site") {
        // Only sent for HTTPS and for localhost, where rebinding is impossible.
        Some(b"same-origin" | b"none") => return Ok(()),
        Some(_) => return Err(foreign()),
        None => {}
    }

    let host = head.header("host").unwrap_or_default();
    let Some(authority) =
        authority.filter(|authority| host.eq_ignore_ascii_case(authority.as_bytes()))
    else {
        return Err(foreign());
    };
    if !is_local(host_of(authority)) {
        return Err(refused(
            "a web page reached this server under a public name. That could be DNS rebinding, so it needs an API key \
             (GRAVEL_API_KEY). An IP address or a local name works without one",
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    mod host_of {
        use super::*;

        #[test]
        fn drops_the_port_and_the_brackets() {
            assert_eq!(host_of("a.b:80"), "a.b");
            assert_eq!(host_of("a.b"), "a.b");
            assert_eq!(host_of("[::1]:8080"), "::1");
        }
    }

    mod is_local {
        use super::*;

        #[test]
        fn takes_addresses_and_names_that_no_website_has() {
            for host in [
                "127.0.0.1",
                "::1",
                "192.168.1.5",
                "localhost",
                "app.localhost",
                "desktop",
                "Desktop.local",
                "box.lan.",
            ] {
                assert!(is_local(host), "{host}");
            }
        }

        #[test]
        fn refuses_public_and_empty_names() {
            for host in [
                "",
                ".",
                "evil.example",
                "127.0.0.1.evil.example",
                "evillan.com",
                "local.evil.example",
            ] {
                assert!(!is_local(host), "{host}");
            }
        }
    }

    mod check {
        use super::*;

        /// Whether a `POST` with these headers is let through.
        fn passes(headers: &[(&str, &str)]) -> bool {
            passes_with("POST", headers)
        }

        /// Whether a request with this method and these headers is let through.
        fn passes_with(method: &str, headers: &[(&str, &str)]) -> bool {
            let headers = headers
                .iter()
                .map(|(name, value)| ((*name).to_owned(), value.as_bytes().to_vec()))
                .collect();
            check(&Head {
                method: method.to_owned(),
                path: "/v1/chat/completions".to_owned(),
                query: String::new(),
                minor: 1,
                headers,
                keep_alive: true,
            })
            .is_ok()
        }

        #[test]
        fn ignores_clients_that_are_not_browsers() {
            assert!(passes(&[("host", "public.example")]));
            assert!(passes(&[]));
            assert!(passes(&[("host", "x"), ("sec-fetch-mode", "cors")]));
        }

        #[test]
        fn lets_the_own_page_through() {
            for host in [
                "127.0.0.1:8080",
                "localhost:8080",
                "[::1]:8080",
                "192.168.1.5:8080",
                "desktop:8080",
            ] {
                let origin = format!("http://{host}");
                assert!(passes(&[("host", host), ("origin", &origin)]), "{host}");
            }
        }

        #[test]
        fn refuses_other_sites_and_hidden_ones() {
            let host = ("host", "127.0.0.1:8080");
            assert!(!passes(&[host, ("origin", "https://evil.example")]));
            assert!(!passes(&[host, ("origin", "http://127.0.0.1:9999")]));
            assert!(!passes(&[host, ("origin", "null")]));
            assert!(!passes(&[host, ("origin", "")]));
            assert!(!passes(&[("origin", "http://127.0.0.1:8080")]));
        }

        #[test]
        fn refuses_a_rebound_public_name() {
            let host = ("host", "evil.example:8080");
            assert!(!passes(&[host, ("origin", "http://evil.example:8080")]));
        }

        #[test]
        fn believes_the_browser_about_the_site() {
            let proxied = [("host", "127.0.0.1:8080"), ("origin", "https://my.example")];
            let with = |site| passes(&[proxied[0], proxied[1], ("sec-fetch-site", site)]);
            assert!(with("same-origin"));
            assert!(!with("cross-site"));
            assert!(!with("same-site"));
        }

        #[test]
        fn lets_extensions_and_apps_through() {
            let extension = ("origin", "chrome-extension://abcdef");
            assert!(passes(&[("host", "127.0.0.1:8080"), extension]));
            assert!(passes(&[extension, ("sec-fetch-site", "cross-site")]));
            assert!(passes(&[("origin", "app://obsidian.md")]));
        }

        #[test]
        fn leaves_requests_alone_that_change_nothing() {
            let foreign = [
                ("host", "127.0.0.1:8080"),
                ("origin", "https://evil.example"),
            ];
            assert!(passes_with("GET", &foreign));
            assert!(passes_with("OPTIONS", &foreign));
            assert!(!passes_with("DELETE", &foreign));
        }
    }
}
