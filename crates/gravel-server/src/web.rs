//! The web page at `/`: static files, embedded in the binary.
//!
//! The files are in `web/`, as they are served: there is no build step. `docs/spec/web-ui.md` describes them. The page is
//! public, like `/healthz`, and holds nothing private. What it shows comes from the API.

use std::sync::OnceLock;

/// What a browser may do with the page. Nothing comes from elsewhere, and text can never become a script or HTML.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; \
                      base-uri 'none'; form-action 'none'; frame-ancestors 'none'; \
                      require-trusted-types-for 'script'; trusted-types 'none'";

/// HTML's content type.
const HTML: &str = "text/html; charset=utf-8";

/// The content type of a style sheet.
const STYLE: &str = "text/css; charset=utf-8";

/// JavaScript's content type.
const SCRIPT: &str = "text/javascript; charset=utf-8";

/// Plain text's content type.
const TEXT: &str = "text/plain; charset=utf-8";

/// One file.
#[derive(Debug)]
pub(crate) struct Asset {
    /// The path in the URL.
    path: &'static str,
    /// The content type.
    pub content_type: &'static str,
    /// The contents.
    pub body: &'static [u8],
    /// The entity tag, once computed.
    tag: OnceLock<String>,
}

impl PartialEq for Asset {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path
    }
}

impl Eq for Asset {}

/// Describes a file: its path in the URL, its content type and the path of its source.
macro_rules! asset {
    ($path:literal, $content_type:expr, $source:literal) => {
        Asset {
            path: $path,
            content_type: $content_type,
            body: include_bytes!($source),
            tag: OnceLock::new(),
        }
    };
}

/// All files.
static ASSETS: [Asset; 17] = [
    asset!("/", HTML, "../web/index.html"),
    asset!("/web/style.css", STYLE, "../web/style.css"),
    asset!("/web/mark.svg", "image/svg+xml", "../web/mark.svg"),
    asset!("/web/theme.js", SCRIPT, "../web/theme.js"),
    asset!("/web/app.js", SCRIPT, "../web/app.js"),
    asset!("/web/history.js", SCRIPT, "../web/history.js"),
    asset!("/web/store.js", SCRIPT, "../web/store.js"),
    asset!("/web/stream.js", SCRIPT, "../web/stream.js"),
    asset!("/web/markdown.js", SCRIPT, "../web/markdown.js"),
    asset!("/web/math.js", SCRIPT, "../web/math.js"),
    asset!("/web/ime.js", SCRIPT, "../web/ime.js"),
    asset!("/web/dashboard.js", SCRIPT, "../web/dashboard.js"),
    asset!("/web/charts.js", SCRIPT, "../web/charts.js"),
    asset!("/web/metrics.js", SCRIPT, "../web/metrics.js"),
    asset!(
        "/web/vendor/katex-0.19.0.min.js",
        SCRIPT,
        "../web/vendor/katex-0.19.0.min.js"
    ),
    asset!(
        "/web/licenses/strata.txt",
        TEXT,
        "../../../notices/Strata-MIT.txt"
    ),
    asset!(
        "/web/licenses/katex.txt",
        TEXT,
        "../../../notices/KaTeX-MIT.txt"
    ),
];

/// Finds the file of a path.
pub(crate) fn find(path: &str) -> Option<&'static Asset> {
    ASSETS.iter().find(|asset| asset.path == path)
}

impl Asset {
    /// The entity tag: a hash of the contents (FNV-1a), so that a browser asks again and gets a 304 until they change.
    fn tag(&self) -> &str {
        self.tag.get_or_init(|| {
            let hash = self
                .body
                .iter()
                .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                    (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
                });
            format!("\"{hash:016x}\"")
        })
    }

    /// Whether the client already has this file, by its `If-None-Match` header.
    pub fn is_known(&self, if_none_match: Option<&[u8]>) -> bool {
        let Some(tags) = if_none_match else {
            return false;
        };
        tags.split(|byte| *byte == b',').any(|tag| {
            let tag = tag.trim_ascii();
            tag == b"*" || tag.strip_prefix(b"W/").unwrap_or(tag) == self.tag().as_bytes()
        })
    }

    /// The header lines of this file, beyond those of every response.
    ///
    /// Without the one about DNS, a browser looks up the names in links before anyone clicks them. A name could carry
    /// part of the conversation.
    pub fn headers(&self) -> String {
        format!(
            "Cache-Control: no-cache\r\nETag: {}\r\nContent-Security-Policy: {POLICY}\r\n\
             X-Frame-Options: DENY\r\nReferrer-Policy: no-referrer\r\nX-DNS-Prefetch-Control: off\r\n\
             Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Resource-Policy: same-origin\r\n",
            self.tag()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text of a file.
    fn text(path: &str) -> &'static str {
        std::str::from_utf8(find(path).unwrap().body).unwrap()
    }

    /// The files of this page, without the vendored one and the licences.
    fn sources() -> impl Iterator<Item = (&'static str, &'static str)> {
        ASSETS
            .iter()
            .map(|asset| asset.path)
            .filter(|path| !path.contains("/vendor/") && !path.contains("/licenses/"))
            .map(|path| (path, text(path)))
    }

    /// Those of them that are scripts.
    fn scripts() -> impl Iterator<Item = (&'static str, &'static str)> {
        sources().filter(|(path, _)| find(path).unwrap().content_type == SCRIPT)
    }

    mod assets {
        use super::*;

        #[test]
        fn never_turn_text_into_html_or_code() {
            for (path, source) in scripts() {
                for sink in [
                    "innerHTML",
                    "outerHTML",
                    "insertAdjacentHTML",
                    "document.write",
                    "createContextualFragment",
                    "DOMParser",
                    "srcdoc",
                    "eval(",
                    "new Function",
                ] {
                    assert!(!source.contains(sink), "{path} uses {sink}");
                }
            }
        }

        #[test]
        fn have_no_inline_script_or_style() {
            for tag in text("/").split('<').skip(1) {
                let tag = tag.split('>').next().unwrap();
                let name = tag.split_whitespace().next().unwrap_or_default();
                assert_ne!(name, "style");
                assert!(name != "script" || tag.contains(" src="), "{tag}");
                let inline = tag
                    .split_whitespace()
                    .filter_map(|attribute| attribute.split_once('='))
                    .any(|(name, _)| name.starts_with("on") || name == "style");
                assert!(!inline, "{tag}");
            }
        }

        #[test]
        fn name_no_other_server() {
            for (path, source) in sources() {
                for (at, _) in source.match_indices("://") {
                    let rest = &source[at + 3..];
                    // Links for people, names of formats, and the prefixes that the link parser looks for.
                    let allowed = [
                        "github.com/Niko1221/Strata",
                        "katex.org",
                        "www.w3.org/2000/svg",
                        "www.w3.org/1998/Math/MathML",
                        "\"",
                    ];
                    let end = rest.char_indices().nth(40).map_or(rest.len(), |(at, _)| at);
                    let fine = allowed.iter().any(|start| rest.starts_with(start));
                    assert!(fine, "{path}: ://{}", &rest[..end]);
                }
            }
        }

        #[test]
        fn are_all_there_that_the_page_names() {
            let names = |text: &'static str, start: &'static str| {
                text.split(start)
                    .skip(1)
                    .map(|rest| rest.split('"').next().unwrap())
            };
            let in_page = names(text("/"), "\"web/");
            let in_scripts = scripts().flat_map(|(_, source)| {
                names(source, "from \"./").chain(names(source, "import(\"./"))
            });
            let used: Vec<_> = in_page.chain(in_scripts).collect();
            for name in &used {
                assert!(find(&format!("/web/{name}")).is_some(), "{name}");
            }

            for asset in ASSETS.iter().skip(1) {
                let name = asset.path.strip_prefix("/web/").unwrap();
                assert!(used.contains(&name), "nothing uses {name}");
            }
        }

        #[test]
        fn keep_the_notices_of_their_authors() {
            let strata = "Copyright (c) 2026 Niko1221 and the Strata contributors";
            for name in [
                "app", "history", "store", "markdown", "math", "ime", "stream",
            ] {
                assert!(text(&format!("/web/{name}.js")).contains(strata), "{name}");
            }

            assert!(text("/").contains("Based on the web UI of"));
            assert!(text("/").contains(strata));
            assert!(text("/web/licenses/strata.txt").contains(strata));
            assert!(text("/web/licenses/katex.txt").contains("Khan Academy"));
        }

        #[test]
        fn stay_small() {
            let total: usize = ASSETS.iter().map(|asset| asset.body.len()).sum();
            assert!(total < 400 * 1024, "{total} bytes");
        }
    }

    mod is_known {
        use super::*;

        #[test]
        fn compares_tags_weakly_and_in_lists() {
            let asset = find("/").unwrap();
            let known = |value: &str| asset.is_known(Some(value.as_bytes()));
            assert!(known(asset.tag()));
            assert!(known(&format!("\"x\", W/{}", asset.tag())));
            assert!(known("*"));
            assert!(!known("\"x\""));
            assert!(!asset.is_known(None));
        }
    }
}
