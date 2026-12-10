//! The server's address.

/// A server's address, from a URL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Endpoint {
    /// The host name or address, without the brackets of an IPv6 address.
    pub host: String,
    /// The port.
    pub port: u16,
    /// The path that the API paths follow, ending in `/v1`.
    pub base: String,
}

impl Endpoint {
    /// Parses a URL. The messages never repeat it, since it may hold a password.
    pub fn parse(url: &str) -> Result<Self, String> {
        let bad = |message: &str| Err(format!("invalid server URL: {message}"));
        if url.is_empty() {
            return bad("it is empty");
        }

        if !url.bytes().all(|byte| byte.is_ascii_graphic()) {
            return bad("it has spaces, control or non-ASCII characters");
        }

        let Some((scheme, rest)) = url.split_once("://") else {
            return bad("it must start with http://");
        };
        if scheme.eq_ignore_ascii_case("https") {
            return bad("HTTPS is not supported; use http://, through a tunnel if needed");
        }

        if !scheme.eq_ignore_ascii_case("http") {
            return bad("it must start with http://");
        }

        if rest.contains(['?', '#']) {
            return bad("it must not have a query or fragment");
        }

        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        if authority.contains('@') {
            return bad("it must not hold credentials; set GRAVEL_API_KEY instead");
        }

        let (host, port) = split_port(authority)?;
        if host.is_empty() {
            return bad("it has no host");
        }

        let path = path.trim_end_matches('/');
        let base = match path {
            "" => "/v1".to_owned(),
            path if path == "v1" || path.ends_with("/v1") => format!("/{path}"),
            prefix => format!("/{prefix}/v1"),
        };
        Ok(Self {
            host: host.to_owned(),
            port,
            base,
        })
    }

    /// The host and port, as in a `Host` header and in messages.
    pub fn authority(&self) -> String {
        if self.host.contains(':') {
            return format!("[{}]:{}", self.host, self.port);
        }

        format!("{}:{}", self.host, self.port)
    }
}

/// Splits a host from its port, which defaults to 80.
fn split_port(authority: &str) -> Result<(&str, u16), String> {
    let (host, port) = match authority.strip_prefix('[') {
        Some(rest) => rest
            .split_once(']')
            .ok_or("invalid server URL: a bracket is not closed")?,
        None => match authority.find(':') {
            Some(at) => authority.split_at(at),
            None => (authority, ""),
        },
    };
    if port.is_empty() {
        return Ok((host, 80));
    }

    port.strip_prefix(':')
        .filter(|digits| digits.bytes().all(|byte| byte.is_ascii_digit()))
        .and_then(|digits| digits.parse().ok())
        .filter(|port| *port != 0)
        .map(|port| (host, port))
        .ok_or_else(|| "invalid server URL: the port is not a number from 1 to 65535".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    mod parse {
        use super::*;

        #[test]
        fn finds_the_parts() {
            for (url, host, port, base) in [
                ("http://127.0.0.1:8080", "127.0.0.1", 8080, "/v1"),
                ("http://localhost", "localhost", 80, "/v1"),
                ("HTTP://h:1/", "h", 1, "/v1"),
                ("http://h:1/v1", "h", 1, "/v1"),
                ("http://h:1/v1/", "h", 1, "/v1"),
                ("http://h:1/proxy/gravel", "h", 1, "/proxy/gravel/v1"),
                ("http://h:1/proxy/v1", "h", 1, "/proxy/v1"),
                ("http://h:1/proxyv1", "h", 1, "/proxyv1/v1"),
                ("http://[::1]:8080", "::1", 8080, "/v1"),
                ("http://[::1]", "::1", 80, "/v1"),
            ] {
                let want = Endpoint {
                    host: host.to_owned(),
                    port,
                    base: base.to_owned(),
                };
                assert_eq!(Endpoint::parse(url), Ok(want), "{url}");
            }
        }

        #[test]
        fn refuses_what_it_cannot_use_without_repeating_it() {
            for url in [
                "",
                "SECRET",
                "https://SECRET",
                "ftp://SECRET",
                "http://",
                "http://:80",
                "http://user:SECRET@h",
                "http://h:SECRET",
                "http://h:+80",
                "http://h:0",
                "http://h:65536",
                "http://[::1",
                "http://[::1]SECRET",
                "http://h/?key=SECRET",
                "http://h/\r\nSECRET: x",
            ] {
                let message = Endpoint::parse(url).unwrap_err();
                assert!(!message.contains("SECRET"), "{message}");
            }
        }
    }

    mod authority {
        use super::*;

        #[test]
        fn brackets_ipv6() {
            let of = |url| Endpoint::parse(url).unwrap().authority();
            assert_eq!(of("http://[::1]:8080"), "[::1]:8080");
            assert_eq!(of("http://h"), "h:80");
        }
    }
}
