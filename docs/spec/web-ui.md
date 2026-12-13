# The web page

`gravel serve` answers `GET /` with a page for chatting, on the port of the APIs. It is on by default, and `--no-web-ui` turns it
off. Where it comes from and what was left out is in `notices/gravel-server-web.md`.

## Files

`crates/gravel-server/web` holds the files as they are served. There is no build step and nothing is generated, so `cargo build`
needs neither Node nor a network. `src/web.rs` embeds them and lists them by path: a new file is a line there.

| File | Holds |
|---|---|
| `index.html`, `style.css`, `mark.svg` | The page, its look and the mark. The icons are symbols in the page |
| `app.js` | The page's behaviour |
| `markdown.js`, `math.js` | An answer's text as a tree, and the tree as elements |
| `history.js` | What is done with messages: the request, titles, search, the line of figures |
| `stream.js` | The streamed answer, coming back to it and stopping it |
| `store.js`, `ime.js`, `theme.js` | What the browser keeps, input methods, the theme before the first paint |
| `vendor/katex-0.19.0.min.js` | KaTeX, loaded with the first formula |

**To update KaTeX**, take `dist/katex.min.js` from the npm tarball, check the tarball against the registry's SHA-512, put the version
into the file's name, and change `web.rs`, `math.js` and the notice.

## What it does with the API

- **Earlier answers go back exactly as they came, with their reasoning,** so that the engine continues from the tokens it has
  (`prefix-reuse.md`). An answer without any text is left out with its question, as in `gravel chat`, and the page says so.
- **What is not set is not sent.** Only the reasoning effort always is. The model has no medium level, so the page has none.
- **Streams are resumable,** so that a phone that loses its connection goes on where it was. Stop therefore sends the `DELETE`,
  and so does closing or reloading the page: otherwise the engine would go on for 5 minutes for nobody. A reload thus ends an
  answer. What was written is kept.
- **The figures** come from the running counts. The times are the page's and include the network. After a broken connection there is
  no speed, because the missed tokens come at once.
- **Images** have a place above the text field. `requestMessages` and `img-src` in the policy are what else has to change.

## Keeping the end in view

The page follows the end of the conversation until the reader scrolls up. New text is not the only thing that moves the end: formulas are
drawn later, the text field grows, and a phone shows its keyboard. So a `ResizeObserver` on the messages and on their area does the
following, and no other code has to think of it. Short notices are at the top, because the figures and the button to send are at the bottom.

## Security

**Text from the model is never HTML.** The parser makes plain objects, and `build` makes elements from a fixed list of them.
Addresses must be `http`, `https` or `mailto`. Images become links, because loading one would tell its server about the reader, and could
carry a conversation away. Formulas go through KaTeX with `trust: false`.

**The policy stops what would get past that:** no script or style that is not a file of the page, no connection to another server, no
frames, and Trusted Types with no policy allowed, which makes `innerHTML` throw. Tests in `web.rs` read the sources for such sinks.

**The API key** goes into a header and nowhere else. The browser keeps it for the tab, or for longer if the user wants that. Chats
are in IndexedDB. Both belong to the address of the page, so another program that later listens on the same port could read them.

**Names in links are not looked up** before someone clicks them (`X-DNS-Prefetch-Control: off`). Browsers do that on pages without HTTPS, and
a name such as `SECRET.evil.example` would carry text out without a click. A click on a link still goes where the link says.

**No text may freeze the page.** The parser reads the whole answer again with every repaint, so a pattern that takes the square of a line's
length stops the tab. A new pattern needs a line in the "long lines" tests.

**Stored chats are checked** by `readChat`: what is not a chat is left out, and parts of the wrong type are dropped.

**Every response of the server has `nosniff`,** also those of the APIs.

### Other websites

A website can make a browser send requests to a server on the reader's machine. What that could do, and can do now:

| | Before | Now, without a key |
|---|---|---|
| `POST` without CORS from any website | The engine ran it. The website could not read the answer | 403, before the body is read |
| DNS rebinding, `POST` | The website used the engine and read the answers | 403 |
| DNS rebinding, `GET` | It could read `/v1/models`, `/metrics` and `/healthz` | The same. Streams have random ids of 128 bits |
| Reading an answer across origins | Not possible: no CORS headers | The same |
| The page in a frame, for clickjacking | There was no page | Refused |

`src/origin.rs` decides by `Origin`, which browsers put in every such request and websites cannot change. **SDKs, curl and servers do not send it, so
nothing changes for them.** Extensions and desktop apps with a scheme of their own pass. With an API key the check is off, because no
website has the key.

**What it can get in the way of,** each time with a message that names the way out, which is an API key:

- The page under a public name over plain HTTP, such as `http://gravel.example.org`. An address, a name without a dot, and `.local`, `.lan`,
  `.internal` and `.home.arpa` work, and so does any name over HTTPS.
- A reverse proxy over plain HTTP that changes `Host` but passes `Origin` on.
- A desktop app that loads its page from a file and has web security turned off, because it then sends `Origin: null`.

The rest of the `GET` row is open because browsers do not mark a `GET` within one site. Refusing public names in `Host` would close it, and would
break clients that reach the server through a name. An API key closes `/v1/models`, but not `/metrics` and `/healthz`, which are public.

## Tests

| Command | Checks |
|---|---|
| `cargo test -p gravel-server` | Routes, headers, `HEAD`, caching, the option, websites, and the sources |
| `node --test crates/gravel-server/tests/web/page.test.mjs` | The scripts: Markdown, attacks, time for hostile text, the request, the stream |
| `node crates/gravel-server/tests/web/browser.mjs target/debug/examples/mock_server [PICTURES]` | The page in a Firefox without a window, against the mock, also with a slow stream |
| `node crates/gravel-server/tests/web/real.mjs PATH_OF_GRAVEL PACK [PICTURES]` | One conversation with the real engine on the first card: reasoning, a second turn, Stop, a prompt that is too long |

The scripts need Node 22 or later and no packages. `cargo test -p gravel-server --test web -- --ignored` runs the second and third.
Only Firefox was tried.
