//! Turns text from strangers into results that are safe to pass on, whoever searched.

use super::SearchResult;

/// The most bytes of an address.
const MAX_URL: usize = 2048;

/// The most characters of a title.
const MAX_TITLE: usize = 300;

/// The most characters of a snippet.
const MAX_SNIPPET: usize = 1000;

/// Whether a character shows nothing, and can hide text or change the order in which it is shown.
fn is_invisible(c: char) -> bool {
    matches!(c,
        '\u{ad}' | '\u{61c}' | '\u{180e}' | '\u{200b}' | '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}'
        | '\u{2060}'..='\u{206f}' | '\u{feff}' | '\u{fff9}'..='\u{fffb}' | '\u{e0000}'..='\u{e0fff}')
}

/// Makes plain text on one line of a decoded one, with at most so many characters.
fn clean(text: &str, limit: usize) -> String {
    let visible: String = text
        .chars()
        .filter(|c| !is_invisible(*c))
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let line = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    match line.char_indices().nth(limit) {
        Some((end, _)) => format!("{}…", line[..end].trim_end()),
        None => line,
    }
}

/// The scheme, the host with any user and port, and the rest of an `http` or `https` address.
pub(super) fn split_url(url: &str) -> Option<(&str, &str, &str)> {
    let (scheme, rest) = url.split_once("://")?;
    let is_web = scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https");
    let end = rest.find(['/', '?', '#', '\\']).unwrap_or(rest.len());
    (is_web && end > 0).then(|| (scheme, &rest[..end], &rest[end..]))
}

/// Whether an address may be shown: `http` or `https`, with a host, and nothing that misleads or breaks out of markup.
fn is_fine(url: &str) -> bool {
    let Some((_, host, _)) = split_url(url) else {
        return false;
    };
    // A user in front of the host only serves to mislead.
    url.len() <= MAX_URL
        && !host.contains('@')
        && !url.contains(['\\', '"', '<', '>', '`'])
        && !url
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || is_invisible(c))
}

/// Makes a result of a title, an address and a snippet. `None` without a title or with another kind of address.
pub(super) fn result((title, url, snippet): (&str, String, &str)) -> Option<SearchResult> {
    let title = clean(title, MAX_TITLE);
    (!title.is_empty() && is_fine(&url)).then(|| SearchResult {
        title,
        url,
        snippet: clean(snippet, MAX_SNIPPET),
    })
}

/// Adds a result, unless its page is there already.
pub(super) fn add(results: &mut Vec<SearchResult>, new: SearchResult) {
    if results.iter().all(|old| old.url != new.url) {
        results.push(new);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod result {
        use super::*;

        #[test]
        fn cleans_the_texts_and_cuts_them() {
            let long = "東".repeat(5000);
            let url = "HTTPS://a.example/".to_owned();
            let got = result((" a\n\u{202e}b\u{1b} ", url.clone(), &long)).unwrap();
            assert_eq!((got.title.as_str(), &got.url), ("a b", &url));
            assert_eq!(got.snippet.chars().count(), MAX_SNIPPET + 1);
        }

        #[test]
        fn refuses_what_has_no_title_or_no_web_address() {
            assert_eq!(
                result((" \u{200b}", "https://a.example/".to_owned(), "s")),
                None
            );
            for url in [
                "javascript:alert(1)",
                "file:///etc/passwd",
                "https://",
                "https://bank.example@evil.example/",
                "https://a.example/\r\nX",
                "https://a.example/\"><script>",
            ] {
                assert_eq!(result(("t", url.to_owned(), "s")), None, "{url}");
            }
        }
    }
}
