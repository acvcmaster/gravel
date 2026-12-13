# The web search

The web page can let the model search the web. The browser cannot ask a search engine itself, so the server does. **It is off unless whoever starts the
server chooses a provider,** and then the reader of the page still has to turn it on.

| Option | Who answers | Needs |
|---|---|---|
| none | Nobody. Nothing is sent anywhere | |
| `--web-search ddg` | DuckDuckGo, through a page made for browsers | No key. Read "DuckDuckGo" below first |
| `--web-search exa` | Exa, through its official API | A key in `GRAVEL_EXA_API_KEY`. Each search costs its owner money |

With `--no-web-ui` the option is refused, because only the page uses the search. `exa` without a key is refused before the pack is loaded.

`crates/gravel-server/src/search` has it: `mod.rs` the routes, `gate.rs` the limits, `https.rs` the connection, `text.rs` the cleaning of results, and then
`duckduckgo.rs` with `page.rs`, and `exa.rs`.

## What leaves the machine, and when

| When | What | To whom |
|---|---|---|
| At startup, while loading, while chatting without a search | Nothing | |
| For each `POST /web/search` | The query, this machine's public IP address, `User-Agent: Gravel/VERSION`, and what every TLS connection shows | `html.duckduckgo.com` or `api.exa.ai`, port 443 |
| With it, for `exa` only | The key and the number of results | `api.exa.ai` |
| Before it | A lookup of that name | The system's DNS server |

- **The query holds words from the conversation,** because the model writes it. What the provider does with it is in its section below.
- **No cookie, no address of a page, no header about the user or the browser.** With `ddg` there is no identifier either. With `exa` the key says whose
  search it is. The query is in the body of a `POST`, so it is in no address.
- **Nothing is fetched from the results.** The server returns titles, addresses and snippets. A link only opens when the reader clicks it.
- **The query stays out of logs, metrics and error messages.** The request line in the log has the id, the status and the time. A failed search
  adds the reason, and one with Exa what it cost.
- **No proxy is used,** also if `HTTPS_PROXY` is set.

## Routes

`GET /web/config` returns `{"web_search": true, "web_search_provider": "ddg"}`, or `"exa"`, or only `{"web_search": false}`. It is public, like the page.

`POST /web/search` takes `query` (1 to 400 characters) and `max_results` (1 to 20, 8 without it). DuckDuckGo's page has about 10. It is the same
for both providers, and returns

```json
{"query": "...", "results": [{"title": "...", "url": "https://...", "snippet": "..."}]}
```

It is guarded like `POST /v1/*`: by the API key, or by the origin check without one (`web-ui.md`). Errors have the form of the OpenAI API:

| Status | `code` | Meaning |
|---|---|---|
| 404 | `search_disabled` | The server was started without `--web-search` |
| 429 | `search_rate_limited` | Over this server's own limits, or over Exa's |
| 502 | `search_blocked` | DuckDuckGo refused or asked for a captcha, now or in the last 5 minutes |
| 502 | `search_failed` | Not reachable, too slow, or an answer of unknown form. With Exa also a wrong key, no credit or a used up budget, each with its own message |

## DuckDuckGo

**There is no official API for full results.** The Instant Answer API only has short facts for some topics. This uses the page for browsers without
JavaScript, `https://html.duckduckgo.com/html/`, which can change or close at any time. Looked at on 2026-12-13:

- **`robots.txt`** of `html.duckduckgo.com` allows everything, and so does that of `lite.duckduckgo.com`. That of `duckduckgo.com` forbids `/html` and
  `/lite`, so the same page there is not used.
- **The terms** say nothing about programs that search. The terms include the acceptable use policy, `https://duckduckgo.com/acceptable-use`. The lines of it
  that matter here, word for word: "In using any of DuckDuckGo's Services, you agree not to:"

  > Frame, inline link, or similarly display any portion of the services within another service
  >
  > Sell or resell any portion of the services
  >
  > Interfere with or disrupt the integrity or performance of the services

  **Read strictly, the first one covers a list of results in the chat.** They "reserve the right to suspend or terminate access for any users who we
  deem in violation of the spirit of these conditions". So the search through DuckDuckGo is off, and the help of the option says this: whoever turns it on
  decides. A service for many people is another matter than one person who searches now and then. Ask them before that.
- **Privacy:** DuckDuckGo passes searches on to its own providers, under its own privacy policy.
- **How it answers a program:** five requests from here with the honest `User-Agent` were served, three with curl and two with this client.
- **How it refuses** was not seen here. Other clients of this page report status 202 with
  a captcha ("Unfortunately, bots use DuckDuckGo too"), also with status 200. DuckDuckGo documents none of it. The parser knows the
  captcha by its form and its classes. That page in the tests is written from what they describe.
- **Words like `!w`** make it redirect to another site. No redirect is followed, so that is `search_failed`.

**A refusal is final.** The server says so, asks nobody for 5 minutes, and does nothing to get around it: no browser's name, no other address, no
solving. Keep it that way.

**When the form changes,** every search becomes `search_failed` with "unknown form". `cargo run -p gravel-server --example search -- ddg WORDS`
searches once with the real one. Update `page.rs` and the pages in `search/pages`, which are written by hand in the form of the real ones.

## Exa

The official API, `POST https://api.exa.ai/search`, as documented at `https://docs.exa.ai/reference/search` on 2026-12-13, and checked with a real key
that day.

**What is asked for:** `type: "lite"`, `numResults` as the page asked, and `contents.highlights` with at most 1,000 characters for each result. `lite` is the
cheapest kind. Highlights are passages copied from the page, and no text is made by a model. No whole pages and no summaries are asked for.

**What it costs:** $4 for 1,000 searches with up to 10 results, excerpts included. More than 10 results cost $1 for 1,000 results on top, so a search with 20
may cost $0.014. Exa said $0.004 for each search of the check. The price list is at `https://exa.ai/pricing`. A new account has $10 of credit, and it says that
the free balance goes back to $10 every month.

**Their limit:** 10 searches a second on the free plan. This server's own limits are far below. After a 429 nobody is asked for as long as `Retry-After`
says, at most 5 minutes, and for 5 s without it.

**The terms** (`https://exa.ai/terms-of-service`, without a date) allow it as far as I can tell, but do not say so in one sentence:

- 1.1 gives "you and your Authorized Users" the right "to use our APIs for the limited purposes set forth in the documentation". The documentation is
  about giving results to models and chats, also with these excerpts.
- 4.2(a) forbids to "copy, distribute, transmit, display" what comes from the service, "except [...] as otherwise expressly permitted in these Terms".
- 4.2(e) forbids to "resell, lease or sublicense the Services to any third party". **So the search is for the owner of the key and people they answer for, and
  not for a public server.** By 2.1 those need accounts of their own.
- 4.2(f) forbids to use it for a competing product.

**What Exa does with a query:** by 1.2(c) of the terms it gets a "perpetual and irrevocable license" to store and use it to "develop and improve" its products. The
privacy policy says that it is used for "training and fine-tuning models", and names no time after which it is deleted. A company with a contract of
its own may have other rules.

**The key** comes from `GRAVEL_EXA_API_KEY` only: there is no option for it, because other programs can see those. Its type has no `Debug`. It goes into one header of
a request to `api.exa.ai` whose certificate was checked, and no redirect is followed. Exa's own error texts are never passed on, because they could repeat
what was sent: the status and the `tag` choose one of our own messages.

| Exa's answer | Message | `code` |
|---|---|---|
| 401, or 402 `X402_PAYMENT_REQUIRED` | Exa does not accept the key | `search_failed` |
| 402 | No credit left, or the budget of the key is used up | `search_failed` |
| 403 | Against its rules on content, or this account may not search | `search_failed` |
| 429 | Exa's own limit is reached | `search_rate_limited` |
| Others | Overloaded, or the status | `search_failed` |

The 401 was seen with an invented key. The others are only tested with answers written from the documentation.

`GRAVEL_EXA_API_KEY=... cargo run -p gravel-server --example search -- exa WORDS` searches once and prints the cost. Write the key with
`"$(< FILE)"`, or it stays in the shell's history.

## Limits

| What | Limit |
|---|---|
| Request | 16 KB, query 400 characters |
| Searches at once | 2 |
| Searches in a row | 6, and then one every 5 s |
| After a refusal by DuckDuckGo | None for 5 minutes |
| Time | 10 s for connecting, asking and reading, and 15 s until the client gets an answer, also if the DNS server hangs |
| An answer | 64 KB of headers and 2 MB of body. A page of DuckDuckGo has 30 KB |
| A result | Title 300 characters, snippet 1,000, address 2,048 bytes |

They were chosen, not measured. They are for the whole server, whoever asks.

A search runs on a short-lived thread of its own. It waits for the network, and reading a page is little work. It takes no slot of the engine, and
none of the threads that matter for speed has anything to do with it.

## It is no proxy

For each provider the host, the port and the path are constants. A client chooses only the words. Certificates are checked against Mozilla's list, which is
in the binary. In tests, the code that asks and reads runs over a plain connection to a server on the same machine. No option or variable
leads there.

## The answer is hostile text

Anyone can write a page that shows up in a search. So both providers' results go through `text.rs`, which

- drops control characters and the invisible characters that hide text or turn it around;
- lets an address through only if it is `http` or `https`, with a host, without a user in front of it, and without spaces, quotes and angle brackets;
- cuts every text.

Exa's JSON is read with `serde_json`, which refuses more than 128 levels. DuckDuckGo's page needs more. Its parser

- goes over the page once, with a limit for every text, and no input makes it panic;
- drops tags, and decodes entities once;
- unwraps `duckduckgo.com/l/?uddg=...`, and drops advertisements, by their class and by their address `y.js`.

A title can still say `<script>`, as text. The page shows it as text.

**The model reads it, too.** A snippet can tell it to do something. All that it can do with the page's tools is to search again, so a hostile
snippet could make it put words from the conversation into a query. That goes to the provider and not to the snippet's author.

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
