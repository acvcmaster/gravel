//! Reads `DuckDuckGo`'s result page for browsers without JavaScript.
//!
//! The page is text from strangers. Nothing here trusts its form: one pass from the front, every text has a limit, and
//! what is not understood is left out.

use super::SearchResult;

/// The most bytes of an address.
const MAX_URL: usize = 2048;

/// The most characters of a title.
const MAX_TITLE: usize = 300;

/// The most characters of a snippet.
const MAX_SNIPPET: usize = 1000;

/// The most bytes read for one text, before markup and entities are gone.
const MAX_RAW: usize = 64 * 1024;

/// The most bytes of an entity, without its `&` and `;`.
const MAX_ENTITY: usize = 10;

/// What a page says.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Page {
    /// Results, without the advertisements. Empty if the page says that there are none.
    Results(Vec<SearchResult>),
    /// A captcha, or a notice that programs are not welcome.
    Blocked,
    /// Anything else.
    Unknown,
}

/// A tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tag<'a> {
    /// Whether it is an end tag.
    is_end: bool,
    /// The name, in lower case on this page.
    name: &'a str,
    /// What follows the name.
    attributes: &'a str,
}

impl<'a> Tag<'a> {
    /// The raw value of an attribute in quotes.
    fn attribute(&self, name: &str) -> Option<&'a str> {
        let mut rest = self.attributes;
        loop {
            let (key, after) = rest.split_once('=')?;
            let after = after.trim_start();
            let quote = after.chars().next().filter(|c| matches!(c, '"' | '\''));
            let Some(quote) = quote else {
                // A value without quotes, which this page does not have where it matters.
                rest = after.split_once(char::is_whitespace)?.1;
                continue;
            };
            let (value, after) = after[1..].split_once(quote)?;
            let key = key.split_whitespace().next_back().unwrap_or_default();
            if key == name {
                return Some(value);
            }

            rest = after;
        }
    }

    /// The classes.
    fn classes(&self) -> impl Iterator<Item = &'a str> {
        self.attribute("class")
            .unwrap_or_default()
            .split_whitespace()
    }

    /// Whether it has a class.
    fn has_class(&self, name: &str) -> bool {
        self.classes().any(|class| class == name)
    }
}

/// A piece of the page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Piece<'a> {
    /// Text between tags, with its entities.
    Text(&'a str),
    /// A tag.
    Tag(Tag<'a>),
}

/// Splits a page into text and tags. It ends early at a tag or a comment that does not end.
struct Pieces<'a>(&'a str);

/// The length of a tag's inside, up to the `>` that is not in quotes.
fn tag_length(inside: &str) -> Option<usize> {
    let mut quote = None;
    inside.bytes().position(|byte| {
        match (quote, byte) {
            (None, b'>') => return true,
            (None, b'"' | b'\'') => quote = Some(byte),
            (Some(open), _) if open == byte => quote = None,
            _ => {}
        }

        false
    })
}

impl<'a> Iterator for Pieces<'a> {
    type Item = Piece<'a>;

    fn next(&mut self) -> Option<Piece<'a>> {
        loop {
            let rest = self.0;
            if rest.is_empty() {
                return None;
            }

            let Some(inside) = rest.strip_prefix('<') else {
                let end = rest.find('<').unwrap_or(rest.len());
                self.0 = &rest[end..];
                return Some(Piece::Text(&rest[..end]));
            };
            if let Some(comment) = inside.strip_prefix("!--") {
                self.0 = comment.split_once("-->").map_or("", |(_, after)| after);
                continue;
            }

            let is_tag = inside.starts_with(|c: char| c.is_ascii_alphabetic() || "/!?".contains(c));
            if !is_tag {
                self.0 = inside;
                return Some(Piece::Text("<"));
            }

            let Some(length) = tag_length(inside) else {
                self.0 = "";
                return None;
            };
            self.0 = &inside[length + 1..];
            let inside = &inside[..length];
            let name = inside.strip_prefix('/').unwrap_or(inside);
            let end = name
                .find(|c: char| !c.is_ascii_alphanumeric())
                .unwrap_or(name.len());
            return Some(Piece::Tag(Tag {
                is_end: inside.starts_with('/'),
                name: &name[..end],
                attributes: &name[end..],
            }));
        }
    }
}

/// The character of an entity, given without its `&` and `;`.
fn entity(name: &str) -> Option<char> {
    let Some(number) = name.strip_prefix('#') else {
        return Some(match name {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            "nbsp" => ' ',
            "hellip" => '…',
            "ndash" => '–',
            "mdash" => '—',
            "lsquo" => '‘',
            "rsquo" => '’',
            "ldquo" => '“',
            "rdquo" => '”',
            "laquo" => '«',
            "raquo" => '»',
            "middot" => '·',
            "bull" => '•',
            "copy" => '©',
            "reg" => '®',
            "trade" => '™',
            _ => return None,
        });
    };
    let (digits, radix) = number
        .strip_prefix(['x', 'X'])
        .map_or((number, 10), |digits| (digits, 16));
    if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
        return None;
    }

    let code = u32::from_str_radix(digits, radix).unwrap_or(u32::MAX);
    Some(char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER))
}

/// Replaces the entities of a text, once. Unknown ones stay as they are.
fn decode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some((before, after)) = rest.split_once('&') {
        out.push_str(before);
        let end = after
            .bytes()
            .take(MAX_ENTITY + 1)
            .position(|byte| byte == b';');
        let known = end.and_then(|end| Some((entity(&after[..end])?, end)));
        rest = if let Some((character, end)) = known {
            out.push(character);
            &after[end + 1..]
        } else {
            out.push('&');
            after
        };
    }
    out.push_str(rest);
    out
}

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

/// Decodes `%41` and `+` in a query.
fn percent_decode(text: &str) -> Option<String> {
    let mut bytes = text.bytes();
    let mut out = Vec::with_capacity(text.len());
    while let Some(byte) = bytes.next() {
        out.push(match byte {
            b'+' => b' ',
            b'%' => {
                let high = char::from(bytes.next()?).to_digit(16)?;
                let low = char::from(bytes.next()?).to_digit(16)?;
                u8::try_from(high * 16 + low).ok()?
            }
            other => other,
        });
    }

    String::from_utf8(out).ok()
}

/// The scheme, the host with any user and port, and the rest of an `http` or `https` address.
fn split_url(url: &str) -> Option<(&str, &str, &str)> {
    let (scheme, rest) = url.split_once("://")?;
    let is_web = scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https");
    let end = rest.find(['/', '?', '#', '\\']).unwrap_or(rest.len());
    (is_web && end > 0).then(|| (scheme, &rest[..end], &rest[end..]))
}

/// Whether a host is `DuckDuckGo`'s.
fn is_duckduckgo(host: &str) -> bool {
    let host = host.to_ascii_lowercase();
    host == "duckduckgo.com" || host.ends_with(".duckduckgo.com")
}

/// The address that a link of the page leads to. `None` if it is an advertisement, or not an address to show.
fn target(href: &str) -> Option<String> {
    let mut url = decode(href.trim());
    if url.starts_with("//") {
        url.insert_str(0, "https:");
    }

    if url.starts_with('/') {
        url.insert_str(0, "https://duckduckgo.com");
    }

    let (_, host, rest) = split_url(&url)?;
    if is_duckduckgo(host) {
        let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
        // "y.js" counts the clicks on advertisements.
        if path.ends_with("/y.js") {
            return None;
        }

        if path.trim_end_matches('/') == "/l" {
            let wrapped = query
                .split('&')
                .find_map(|pair| pair.strip_prefix("uddg="))?;
            url = percent_decode(wrapped)?;
        }
    }

    let (_, host, rest) = split_url(&url)?;
    let is_advertisement = is_duckduckgo(host) && rest.starts_with("/y.js");
    // A user in front of the host only serves to mislead.
    let is_fine = !is_advertisement
        && url.len() <= MAX_URL
        && !host.contains('@')
        && !url.contains(['\\', '"', '<', '>', '`'])
        && !url
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || is_invisible(c));
    is_fine.then_some(url)
}

/// What is known of one result so far.
#[derive(Debug, Default)]
struct Draft {
    /// Whether it is an advertisement.
    is_advertisement: bool,
    /// The link, as on the page.
    href: String,
    /// The title's text, with its entities.
    title: String,
    /// The snippet's text, with its entities.
    snippet: String,
}

impl Draft {
    /// The result, if there is one to show.
    fn finish(&self) -> Option<SearchResult> {
        if self.is_advertisement {
            return None;
        }

        let url = target(&self.href)?;
        let title = clean(&decode(&self.title), MAX_TITLE);
        (!title.is_empty()).then(|| SearchResult {
            title,
            url,
            snippet: clean(&decode(&self.snippet), MAX_SNIPPET),
        })
    }
}

/// The text of a draft that is being read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Field {
    /// The title.
    Title,
    /// The snippet.
    Snippet,
}

/// Collects the results of a page.
#[derive(Debug, Default)]
struct Reader<'a> {
    /// The finished ones.
    results: Vec<SearchResult>,
    /// The one being read.
    draft: Draft,
    /// Its text being read, and the name of the tag that ends it.
    field: Option<(Field, &'a str)>,
    /// Whether the page says that there are no results.
    says_none: bool,
    /// Whether the page has any result at all, an advertisement or not.
    has_any: bool,
    /// Whether the page is a captcha.
    is_blocked: bool,
}

impl<'a> Reader<'a> {
    /// Ends the current result.
    fn finish_draft(&mut self) {
        let draft = std::mem::take(&mut self.draft);
        self.field = None;
        self.has_any |= !draft.href.is_empty();
        let result = draft.finish();
        // The same page twice only takes up room.
        self.results
            .extend(result.filter(|new| self.results.iter().all(|old| old.url != new.url)));
    }

    /// Takes in a start tag.
    fn start(&mut self, tag: Tag<'a>) {
        let is_captcha = |class: &str| class.starts_with("anomaly-modal");
        self.is_blocked |= tag.classes().any(is_captcha)
            || tag
                .attribute("action")
                .is_some_and(|action| action.contains("/anomaly.js"));
        if tag.has_class("result") {
            self.finish_draft();
            self.says_none |= tag.has_class("result--no-result");
        }

        let is_advertisement =
            |class: &str| class.starts_with("result--ad") || class.starts_with("badge--ad");
        self.draft.is_advertisement |= tag.classes().any(is_advertisement);
        if tag.has_class("result__a") && self.draft.href.is_empty() {
            let href = tag.attribute("href").unwrap_or_default();
            href.clone_into(&mut self.draft.href);
            self.field = Some((Field::Title, tag.name));
        }

        if tag.has_class("result__snippet") && self.draft.snippet.is_empty() {
            self.field = Some((Field::Snippet, tag.name));
        }
    }

    /// Takes in a piece of the page.
    fn take(&mut self, piece: Piece<'a>) {
        match (piece, self.field) {
            (Piece::Text(text), Some((field, _))) => {
                let into = match field {
                    Field::Title => &mut self.draft.title,
                    Field::Snippet => &mut self.draft.snippet,
                };
                if into.len() + text.len() <= MAX_RAW {
                    into.push_str(text);
                }
            }
            (Piece::Text(_), None) => {}
            (Piece::Tag(tag), Some((_, name))) if tag.is_end && tag.name == name => {
                self.field = None;
            }
            (Piece::Tag(tag), _) if tag.is_end => {}
            (Piece::Tag(tag), _) => self.start(tag),
        }
    }
}

/// Reads a page.
pub(super) fn read((html, max_results): (&str, usize)) -> Page {
    let mut reader = Reader::default();
    for piece in Pieces(html) {
        reader.take(piece);
        if reader.results.len() >= max_results {
            return Page::Results(reader.results);
        }
    }

    reader.finish_draft();
    match () {
        () if reader.has_any => Page::Results(reader.results),
        () if reader.is_blocked => Page::Blocked,
        () if reader.says_none => Page::Results(Vec::new()),
        () => Page::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page in the form of the real ones, written for this test.
    const RESULTS: &str = include_str!("pages/results.html");

    /// The same without results.
    const NOTHING: &str = include_str!("pages/nothing.html");

    /// The page that asks for a captcha.
    const CAPTCHA: &str = include_str!("pages/captcha.html");

    /// The results of a page.
    fn results(html: &str) -> Vec<SearchResult> {
        match read((html, 20)) {
            Page::Results(results) => results,
            other => panic!("{other:?}"),
        }
    }

    /// A result's markup.
    fn result((href, title, snippet): (&str, &str, &str)) -> String {
        format!(
            "<div class=\"result web-result\"><a class=\"result__a\" href=\"{href}\">{title}</a>\
             <a class=\"result__snippet\" href=\"{href}\">{snippet}</a></div>"
        )
    }

    mod read {
        use super::*;

        #[test]
        fn finds_the_results_and_leaves_out_the_advertisements() {
            let found = results(RESULTS);
            let urls: Vec<&str> = found.iter().map(|result| result.url.as_str()).collect();
            assert_eq!(
                urls,
                [
                    "https://basalt.example/",
                    "https://wiki.example/wiki/Basalt_(rock)?a=1&b=2",
                    "http://old.example/stones"
                ]
            );
            assert_eq!(found[0].title, "Basalt & Gravel - \"Stones\"");
            assert_eq!(
                found[0].snippet,
                "Basalt is a dark rock. It's 45 < 52 % silica …"
            );
            assert_eq!(found[2].snippet, "");
        }

        #[test]
        fn returns_no_more_than_asked_for() {
            assert_eq!(
                read((RESULTS, 1)),
                Page::Results(results(RESULTS)[..1].to_vec())
            );
        }

        #[test]
        fn tells_nothing_found_from_a_captcha_and_from_something_else() {
            assert_eq!(read((NOTHING, 8)), Page::Results(Vec::new()));
            assert_eq!(read((CAPTCHA, 8)), Page::Blocked);
            assert_eq!(read(("<html><body>hello</body></html>", 8)), Page::Unknown);
            assert_eq!(read(("", 8)), Page::Unknown);
        }

        #[test]
        fn does_not_take_a_result_about_captchas_for_one() {
            let html = result(("https://a.example/", "anomaly-modal", "/anomaly.js"));
            assert_eq!(results(&html).len(), 1);
        }

        #[test]
        fn has_no_results_if_all_are_advertisements() {
            let html = result(("//duckduckgo.com/y.js?ad_domain=a.example", "Buy", "now"));
            assert_eq!(results(&html), []);
        }

        #[test]
        fn never_panics_on_a_broken_page() {
            for page in [RESULTS, NOTHING, CAPTCHA] {
                for (at, c) in page.char_indices() {
                    read((&page[..at], 8));
                    read((&page[at..], 8));
                    // Without one character, and with a stray one.
                    let after = &page[at + c.len_utf8()..];
                    read((&format!("{}{after}", &page[..at]), 8));
                    read((&format!("{}<\"&é{after}", &page[..at]), 8));
                }
            }
        }

        #[test]
        fn takes_little_time_for_a_hostile_page() {
            let start = std::time::Instant::now();
            let open = "<div class=\"result\"><a class=\"result__a\" href=\"https://a.example/\">";
            for piece in [
                "<",
                "<!--",
                "<a ",
                "&",
                "&#x",
                "=\"",
                "<a class=",
                open,
                "\u{202e}",
            ] {
                let page = format!("{open}{}", piece.repeat((1 << 20) / piece.len()));
                read((&page, 8));
            }

            assert!(start.elapsed() < std::time::Duration::from_secs(10));
        }
    }

    mod target {
        use super::*;

        #[test]
        fn unwraps_the_links_of_duckduckgo() {
            let wrapped = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2F%3Fq%3D1%26r%3D%25C3%25A9&amp;rut=ab";
            assert_eq!(
                target(wrapped).as_deref(),
                Some("https://a.example/?q=1&r=%C3%A9")
            );
            // Its own pages are results too.
            let own = "https://duckduckgo.com/about";
            assert_eq!(target(own).as_deref(), Some(own));
        }

        #[test]
        fn refuses_everything_but_plain_web_addresses() {
            for href in [
                "",
                "javascript:alert(1)",
                "data:text/html,a",
                "ftp://a.example/",
                "https://",
                "https:///path",
                "https://bank.example@evil.example/",
                "https://a.example/\u{202e}gpj.exe",
                "https://a.example/&#10;b",
                "https://a.example/a b",
                "https://a.example\\@b.example/",
                "https://a.example/&quot;&gt;&lt;script&gt;",
                "//duckduckgo.com/l/?uddg=javascript%3Aalert(1)",
                "//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2F%0d%0aX",
                "//duckduckgo.com/l/?uddg=%",
                "//duckduckgo.com/l/?uddg=%ff",
                "//duckduckgo.com/l/?rut=1",
                "//duckduckgo.com/y.js?ad_domain=a.example",
                "//duckduckgo.com/l/?uddg=https%3A%2F%2Fduckduckgo.com%2Fy.js%3Fad_domain%3Da",
            ] {
                assert_eq!(target(href), None, "{href}");
            }

            let long = format!("https://a.example/{}", "a".repeat(MAX_URL));
            assert_eq!(target(&long), None);
        }
    }

    mod clean {
        use super::*;

        #[test]
        fn strips_markup_control_characters_and_what_hides_text() {
            let html = result((
                "https://a.example/",
                "A<b>B</b>\u{7}\u{1b}[31m",
                "x\u{202e}y\u{200b}z\u{e0041} <br/>\n w<script src=\"a>b\">",
            ));
            let found = results(&html);
            assert_eq!(found[0].title, "AB [31m");
            assert_eq!(found[0].snippet, "xyz w");
        }

        #[test]
        fn cuts_long_texts_between_characters() {
            let html = result(("https://a.example/", &"東".repeat(5000), "s"));
            let title = &results(&html)[0].title;
            assert_eq!(title.chars().count(), MAX_TITLE + 1);
            assert!(title.ends_with("東…"));
        }
    }

    mod decode {
        use super::*;

        #[test]
        fn decodes_once_and_keeps_what_it_does_not_know() {
            assert_eq!(
                decode("a &amp;lt; b &#x27;c&#39; &#X1F600;"),
                "a &lt; b 'c' 😀"
            );
            for same in [
                "&", "&;", "&#;", "&#x;", "&#+1;", "&nope;", "& b;", "&é;", "&ampamp",
            ] {
                assert_eq!(decode(same), same);
            }

            assert_eq!(decode("&#xD800;&#99999999;"), "\u{fffd}\u{fffd}");
        }
    }
}
