# The web search

The web page can let the model search the web. The browser cannot ask DuckDuckGo itself, so the server does. `crates/gravel-server/src/search`
has it: `mod.rs` the routes, `gate.rs` the limits, `duckduckgo.rs` the connection, `page.rs` the parser.

## What leaves the machine, and when

| When | What | To whom |
|---|---|---|
| At startup, while loading, while chatting without a search | Nothing | |
| For each `POST /web/search` | The query, this machine's public IP address, `User-Agent: Gravel/VERSION`, and what every TLS connection shows | `html.duckduckgo.com`, port 443 |
| Before it | A lookup of that name | The system's DNS server |

- **The query holds words from the conversation,** because the model writes it. DuckDuckGo passes searches on to its own providers under its own
  privacy policy. The page has the search off until its reader turns it on, and `gravel serve --no-web-search` removes it. `--no-web-ui`
  removes it too, with both routes.
- **No cookie, no identifier, no address of a page, no header about the user or the browser.** The query is in the body of a `POST`, so it is in
  no address.
- **Nothing is fetched from the results.** The server returns titles, addresses and snippets. A link only opens when the reader clicks it.
- **The query stays out of logs, metrics and error messages.** The request line in the log has the id, the status and the time.
- **No proxy is used,** also if `HTTPS_PROXY` is set.

## Routes

`GET /web/config` returns `{"web_search": true|false}`. It is public, like the page.

`POST /web/search` takes `query` (1 to 400 characters) and `max_results` (1 to 20, 8 without it). DuckDuckGo's page has about 10. It returns

```json
{"query": "...", "results": [{"title": "...", "url": "https://...", "snippet": "..."}]}
```

It is guarded like `POST /v1/*`: by the API key, or by the origin check without one (`web-ui.md`). Errors have the form of the OpenAI API:

| Status | `code` | Meaning |
|---|---|---|
| 404 | `search_disabled` | The server was started with `--no-web-search` |
| 429 | `search_rate_limited` | Over this server's own limits |
| 502 | `search_blocked` | DuckDuckGo refused or asked for a captcha, now or in the last 5 minutes |
| 502 | `search_failed` | Not reachable, too slow, or an answer of unknown form |

## DuckDuckGo

**There is no official API for full results.** The Instant Answer API only has short facts for some topics. This uses the page for browsers without
JavaScript, `https://html.duckduckgo.com/html/`, which can change or close at any time. Looked at on 2026-12-13:

- **`robots.txt`** of `html.duckduckgo.com` allows everything, and so does that of `lite.duckduckgo.com`. That of `duckduckgo.com` forbids `/html` and
  `/lite`, so the same page there is not used.
- **The terms and the acceptable use policy** say nothing about programs that search. The policy forbids to "interfere with or disrupt the integrity
  or performance of the services", to "sell or resell any portion of the services", and to "frame, inline link, or similarly display any
  portion of the services within another service". **Whoever reads the last one strictly can count a list of results in the chat as
  that.** It also says that they may end the access of anyone against the spirit of these rules. A person who searches now and then is
  one thing, a service for many is another: ask DuckDuckGo before that.
- **How it answers a program:** five requests from here with the honest `User-Agent` were served, three with curl and two with this client.
- **How it refuses** was not seen here. Other clients of this page report status 202 with
  a captcha ("Unfortunately, bots use DuckDuckGo too"), also with status 200. DuckDuckGo documents none of it. The parser knows the
  captcha by its form and its classes. That page in the tests is written from what they describe.
- **Words like `!w`** make it redirect to another site. No redirect is followed, so that is `search_failed`.

**A refusal is final.** The server says so, asks nobody for 5 minutes, and does nothing to get around it: no browser's name, no other address, no
solving. Keep it that way.

**When the form changes,** every search becomes `search_failed` with "unknown form". `cargo run -p gravel-server --example search -- WORDS` searches
once with the real one. Update `page.rs` and the pages in `search/pages`, which are written by hand in the form of the real ones.

## Limits

| What | Limit |
|---|---|
| Request | 16 KB, query 400 characters |
| Searches at once | 2 |
| Searches in a row | 6, and then one every 5 s |
| After a refusal | None for 5 minutes |
| Time | 10 s for connecting, asking and reading, and 15 s until the client gets an answer, also if the DNS server hangs |
| DuckDuckGo's answer | 64 KB of headers, 2 MB of page. A normal page has 30 KB |
| A result | Title 300 characters, snippet 1,000, address 2,048 bytes |

They were chosen, not measured. They are for the whole server, whoever asks.

A search runs on a short-lived thread of its own. It waits for the network, and reading a page is little work. It takes no slot of the engine, and
none of the threads that matter for speed has anything to do with it.

## It is no proxy

The host, the port and the path are constants. A client chooses only the words. Certificates are checked against Mozilla's list, which is
in the binary. In tests, the code that asks and reads runs over a plain connection to a server on the same machine. No option or variable
leads there.

## The answer is hostile text

Anyone can write a page that shows up in a search. So the parser

- goes over the page once, with a limit for every text, and no input makes it panic;
- drops tags, control characters and the invisible characters that hide text or turn it around, and decodes entities once;
- unwraps `duckduckgo.com/l/?uddg=...`, and drops advertisements, by their class and by their address `y.js`;
- lets an address through only if it is `http` or `https`, with a host, without a user in front of it, and without spaces, quotes and angle brackets.

A title can still say `<script>`, as text. The page shows it as text.

**The model reads it, too.** A snippet can tell it to do something. All that it can do with the page's tools is to search again, so a hostile
snippet could make it put words from the conversation into a query. That goes to DuckDuckGo and not to the snippet's author.

## TLS

| Option | Crates new to `Cargo.lock` on Linux | Why not |
|---|---|---|
| **`rustls` with `ring`, and `webpki-roots`** | 12 | Chosen. The HTTP for one fixed request is 150 lines here |
| `ureq` 3.6 | 23, with `aws-lc-rs` by default | Redirects, proxies and pools that this must not use |
| `attohttpc` 0.30 | 39 | MPL-2.0 |
| `minreq` 2.14 | 11 | An old `rustls` (0.21), and roots under MPL-2.0 |
| `native-tls` | 11 | Needs OpenSSL of the system and its headers |

- **Licences:** MIT, Apache-2.0, ISC and BSD-3-Clause, and CDLA-Permissive-2.0 for the list of certificate authorities. `notices/gravel-server-tls.md`
  has them all.
- **`ring` has no post-quantum key exchange,** which `rustls` warns about. Someone who records the connection today could read the query with a
  quantum computer one day. `aws-lc-rs` has one, and is a much larger C library to build.
- **Only TLS 1.3.**
