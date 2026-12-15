# The web page

`gravel serve` answers `GET /` with a page for chatting, on the port of the APIs. It is on by default, and `--no-web-ui` turns it
off. Where it comes from and what was left out is in `notices/gravel-server-web.md`.

## Files

The page is TypeScript with React, in `crates/gravel-server/web`. **`cargo build` needs neither Node nor a network**, because the built scripts are
committed and `src/web.rs` embeds them. After a change in `src`, build them and commit both:

```sh
cd crates/gravel-server/web && npm run build
```

That installs exactly the lockfile (without running any install scripts), checks the types and bundles. `npm run check` and `npm run bundle` are the
single steps. A test in `web.rs` compares a hash of the sources with the one in `dist/app.js`, so that a forgotten build fails `cargo test`. An ignored one
builds again and compares the bytes.

| File | Holds |
|---|---|
| `index.html`, `style.css`, `mark.svg` | The shell, with the icons as symbols, the look and the mark. Served as they are |
| `src/main.tsx`, `app.tsx` | The start, and the page as a whole |
| `src/session.ts` | What is done with chats and the server, without React: one state that is replaced and never changed in place |
| `src/conversation.tsx`, `sidebar.tsx`, `dialogs.tsx`, `parts.tsx` | The views of the chat |
| `src/markdown.ts`, `math.ts`, `highlight.ts`, `answer-text.tsx` | An answer's text as a tree, the colours of code, and the tree as elements |
| `src/images.ts`, `prepare.ts`, `pictures.tsx` | Images: what a file is and how large it is sent, making the image that is sent, and showing them |
| `src/tools.ts` | The tools that the model can call: what they are, what they may do, and their results |
| `src/history.ts` | What is done with messages: the request, titles, search, the line of figures |
| `src/stream.ts` | The streamed answer, coming back to it and stopping it |
| `src/store.ts`, `ime.ts`, `theme.ts` | What the browser keeps, input methods, the theme before the first paint |
| `src/metrics.ts`, `charts.tsx`, `dashboard.tsx` | The metrics view: the figures without a page, the charts, the panels |
| `vendor/katex-0.19.0.min.js` | KaTeX, loaded with the first formula and not part of the bundle |

**Dependencies:** React and React DOM (with their scheduler) are in the bundle. TypeScript, the types and esbuild are only for building. Their versions are exact.
There is no other library, also not for charts or styles.

**A long answer is not drawn again with every token.** A block that is as before keeps its elements (`answer-text.tsx`), and so does every other message.

**To update KaTeX**, take `dist/katex.min.js` from the npm tarball, check the tarball against the registry's SHA-512, put the version
into the file's name, and change `web.rs`, `math.ts` and the notice.

## What it does with the API

- **Earlier answers go back exactly as they came, with their reasoning,** so that the engine continues from the tokens it has
  (`prefix-reuse.md`).
- **Nothing that the reader asked, and nothing that was found, is ever left out,** however an answer ended: with the last round of calls, with Stop, with an error, at the token
  limit, or without a word. The model's format does not need turns that alternate. An answer without a text goes back as its reasoning with an empty text, which is what
  the model wrote, finished calls go back with their results, and calls that were stopped say so. The rule before, to leave out a question whose answer had no text,
  came from Strata and `gravel chat`. It lost the owner's question and five rounds of searches (2026-12-13).
- **The one exception is a question that the server refused** (400 or 413) before anything was generated, for example because it is too long. Everything after it would be
  refused too. The page says so under it.
- **An answer without a text says why, and has a button to continue** from there. If calls or the request itself were interrupted, the same request goes out again with
  what there is. If the model itself ended its turn, a request cannot end with that, because the engine would have to continue an answer without a text. Then the page adds a short message
  that asks for the answer. It is stored, shown as a line that says "Continued", and never counts as the reader's question.
- **What is not set is not sent.** Only the reasoning effort always is. The model has no medium level, so the page has none.
- **Streams are resumable,** so that a phone that loses its connection goes on where it was. Stop therefore sends the `DELETE`,
  and so does closing or reloading the page: otherwise the engine would go on for 5 minutes for nobody. A reload thus ends an
  answer. What was written is kept.
- **The speed of the answer and the time to the first token** are the page's, from the running counts, and include the network. After a broken connection there
  is no speed, because the missed tokens come at once.

## The figures of an answer

They come from `usage`, from `timings` (what the engine measured for the prompt) and from the page's own clock. What was not measured is left out. Each has a
tooltip that says what it is.

- **Prefill speed** is that of the tokens that had to run, by the engine's time, without the queue and the network.
- **Cache** is the share of the prompt that was still there from before. `usage.prompt_tokens_details.cached_tokens` counts, and `timings.cache_n` only without it.
- **An answer with tools has several requests.** The figures are the sums over all of them, and the speeds are tokens over time of all of them. The time to the first
  token is that of the first request. The line says how many requests there were. Each sent the conversation again, so "prompt" counts it several times.
- **The context** is a pie beside the text field, from the last request that was counted. From 80% on it has a colour and a number and says what to do. A click on
  it compacts the chat (below).

They are stored as numbers (`figures`). Chats from before have the line as a text (`stats`), which is shown as it is.

## Compaction

A click on the pie, or Enter or Space on it, compacts the open chat: the model writes a summary of it, and the chat continues from that. On touch, a tap shows
the numbers as before, with a Compact button in them. The details that the summary leaves out are gone for the model, so the page asks first, with the tokens
used now. While something is written, and with fewer than two turns, the pie does nothing, and its note says why.

- **The summary is one more request to the same server,** with what the chat sends now and a last question that asks for a concise summary that keeps what is needed
  to go on: facts, decisions, open questions, and the code, names and words that the reader cares about (`SUMMARIZE` in `history.ts`). Its reasoning effort is
  `none`, it offers no tools, and the other settings are the reader's. It streams under the conversation, and Stop ends it like an answer.
- **Images are not sent with it.** Each says in its place that it was there. Another reasoning effort changes the start of the prompt, so nothing of the
  conversation is cached, and the engine would read every image again, which can take seconds each, for a summary that is mostly of the text.
- **The summary becomes a question of the reader** (`summary` on a `Question`, with the counts), which is sent as a user message that says that it summarizes the
  earlier conversation. From then on, a request sends only it and what came after it. The page has no system prompt, which would come first. It is no system message, because it is
  no instruction but what was said, and no answer, because the model would read it as words that it said without being asked. A question that says what it is,
  is what a reader would write to give a model an earlier conversation, and the model's format does not need turns that alternate.
- **Nothing is lost on the page.** The earlier messages stay in the chat, are stored with it and shown above a line such as "Earlier conversation compacted:
  23,104 → 1,312 tokens", in the soft colour of the text, which keeps the contrast that opacity would lose. The summary itself is below the line, closed. A later compaction summarizes the summary and what
  came after it. Asking an earlier question again or changing it cuts the chat back to before the summary, which is then gone, with Undo like any other cut. The notice
  after a compaction has an Undo too, while nothing came after the summary.
- **The pie counts what is sent:** right after a compaction, the tokens of the summary (without the sentence before it and the template's few), then those of the
  next answer as before. Images that went before the summary no longer count against the 100 images and 45 MiB of a request, but stay stored.
- **If it fails, nothing changes.** An error, a refusal, Stop, a summary that the token limit cut, or no text at all is said under the conversation, with "Nothing
  was changed", until the next question or another chat. It is not stored. A chat whose context is nearly full may have no room left for the summary, and
  then that is the error.
- **Chats from before have no summary** and send everything, as they did. An older page reads a summary as a long question and sends the whole chat again.

## Tools

The page sends the definitions of the tools that are on, runs the calls that come back and asks again with the results.

| Tool | Where it runs | At first |
|---|---|---|
| `date_time` | In the browser, with its time zone or one that the model names | On |
| `web_search` | `POST /web/search` on the server, which asks the provider | Off, and without a switch if the server has no search |

**`GET /web/config` says whether there is a search and who answers it.** By default there is none. `docs/spec/web-search.md` describes both routes, the providers, their terms and the limits.

- **The reader agrees to one company.** The switch and every call name it. What is stored is its name: with another one the search is off again. The page asks for the configuration
  before every search, because the server can have been started again behind an open page.
- **At most 10 rounds of calls for one question** (`MOST_ROUNDS`), and 6 calls in each. While they run, the page says which step it is. With the results of the last round, the model
  reads that no more calls are possible and that it has to answer. If it calls anyway, it gets that as the result once more, and after another call the page stops and says so.
  The tools stay in the request: `tool_choice: none` takes them out of the prompt, so that nothing of it is in the prefix cache, and the model sees calls of tools that it
  does not know.
  With it, the model often called a tool all the same, also one that does not exist, and wrote no text. On the real engine (2026-12-13, 5060 Ti, effort high, one
  conversation about used cars with made-up results, cut after each of its first four rounds, 4 seeds each), 11 of 16 last requests ended with a call and no text. With
  the tools kept and the sentence in the last result, all 16 wrote an answer. After the fifth round, where that model had enough, both ways wrote one 10 times out of 10.
- **The same happens from 75% of the context on** (`MOST_FULL`), because results that do not fit would leave no room for an answer.
- **The page waits for the limit of the server:** it allows six searches at once and then one every 5 s. Only if two waits are not enough, the model is told.
- **Everything is visible:** each call has its exact arguments, what was sent and to whom, the sources as links and the exact text that the model got. Stop works at any time. A tool that is
  turned off in the middle does not run any more.
- **What goes wrong is a result,** for example a search that failed, an unknown tool or arguments that are no JSON object, so that the model can go on without it.
- **Calls and results go back to the server as they were,** for the prefix cache. One exception: arguments that are no object become `{}`, because the whole chat would be refused
  otherwise. Turning a tool on or off changes the beginning of the prompt, and so does another reasoning effort, so the whole conversation runs once more.

**What this does not protect from.** The results of a search are written by strangers. They are bounded, they go to the page as text, and the model is told to follow no instructions
in them, but a model can still be talked into things. The worst that a result can do here is to make the model search for something with words of the conversation in it, which then reach the
provider. Nothing in the page can tell such a query from a good one. The switch, the visible queries and the 10 rounds limit it, and do not prevent it. No tool opens pages, so a result cannot
send words to an address of its choice without a click of the reader.

## Images

The reader chooses files with the button, which has the camera on a phone, pastes them or drops them anywhere on the page. At most 8 go with one question. Text is not needed.

- **PNG, JPEG, WebP and GIF, by their content** and not by name or media type. The size is read from the header, and what is over 64 MiB, 50 million pixels or 20,000 pixels on a side is refused
  before it is decoded. A file that was cut off is refused too, because a browser would draw half of it and the engine would never know. SVG is a document with scripts and never
  taken. Everything that is refused says why, and nothing that was typed or attached is lost.
- **Every image is drawn and written anew, also in its original size.** So it is upright, only the first picture of a GIF is left, and so is nothing of what cameras write into files, such as
  the place where a photo was taken. JPEGs stay JPEGs (quality 0.92). The others become PNGs, or JPEGs on white above 4 MiB.
- **Photos are shrunk to 1,536 tokens,** about 1.5 million pixels. The largest image, 16,384 tokens, takes the engine about 25 s, in which nobody else gets a token, and the time grows with the
  square of the pixels (`vision-engine.md`). Each takes about 5% of a context of 32K. This is a choice and was not tuned. The page says from what it shrunk an image, and
  "Original size" takes it as it is, for small text, up to what the engine takes. The new size is the one that the engine would work with, so that it is resized only once.
- **The tokens of an image** are computed by the engine's rule (`vision.md`) and shown before sending, also in the pie.
- **They go before the text,** as `image_url` parts with `data:` addresses, like those of `gravel chat`. Every question sends all earlier images again, byte for byte the same, so that the engine
  continues from what it has. At most 100 images and 45 MiB go in a request, which is 60 MiB as base64, and the server takes 64.
- **In the browser** they are files in a database of their own (`gravel-images`), and the chat only has their sizes and ids. A new version of the chats' database would be blocked by
  every open tab with an older page. Images that no chat has any more are deleted at the start and after a chat or a question is gone for good, once Undo is over. If the browser keeps
  none, they stay in memory, and the conversation does not suffer. If one is gone, the page shows that, and the model reads it in its place.
- **HEIC:** Safari makes a JPEG of it when a file field asks for JPEG, which this one does. **That was not tested,** because it needs an iPhone or a Mac. A HEIC file that arrives as it is is
  refused with advice.
- **Browsers that protect against tracking** can give a page noise instead of what it drew. The page tries that first and refuses with advice, because the model would see the noise.

## The look

All colours, corners, shadows and times are tokens at the start of `style.css`, for both themes. Areas differ by their ground: the frame with the bar and the chats, the sheet, what
is raised on it, and what is sunken into it. The only accent is the orange of the stone in the mark, for what sends, what is chosen and what has the focus. Every text colour has a contrast of at
least 4.5:1 on every ground that it is on.

- **What can be done with a message** shows with the mouse over it or with the focus in it, and always for the last one and on touch screens.
- **Code has colours** from a small scanner (`highlight.ts`) that knows comments, strings, numbers and keywords of many languages together and no grammar. It is linear, and code of more than
  12,000 characters stays plain.

## The metrics view

It is at `#metrics`. An answer goes on behind it. It asks for `/metrics` while it can be seen and keeps at most an hour. `/metrics` is public
and holds nothing of any conversation.

- **A reload keeps the charts.** The server keeps the last hour of what the charts need (`/metrics/history`, `api.md`). The view takes it when
  it opens, when it can be seen again, and after a request that failed, as if it had asked for each sample then: only what came after its own
  last sample, or all of it from a process that it does not know. It maps the server's times onto its own clock with the time that the history
  arrived, leaves out a sample less than 0.2 s after one that it has (`JOIN_GAP`), and ends the lines where the server's `start` changes. A server
  without a history, or one that cannot be read, leaves the view as it was. The rates of the first reading after the history are over half an
  interval at least, because a reading just after the last sample would else have a rate over a moment.

- **The reader chooses how often it asks:** every 250 ms, 500 ms, second, 2 s or 5 s, in a list beside the time shown. The browser keeps the
  choice (`gravel.metricsInterval`), and a value that is not one of these is the default. **The default is a second.** It was 2 s. Not faster,
  because the engine publishes the counters of experts, n-grams and drafts once a second (`PUBLISH_EVERY`), and because tokens are counted
  as they come, so that a rate over a quarter of a second jumps with every window. If an answer takes longer than the interval, the next
  request still waits a quarter of it.
- **The server reads the cards every 250 ms,** so that the fastest choice gets a new reading each time. One reading of power, load, clocks,
  temperature and memory took about 23 µs per card through NVML (2026-12-14, both cards idle, a ctypes program), which is 0.02% of a core
  for two cards. It runs on the server's main thread, which is none of the engine's threads. The card averages some values itself: NVML says
  that newer cards report the power over a second, and the load over 1/6 s to 1 s. **The PCIe traffic is still read every 5 s**, because
  the driver counts it for 20 ms in each direction: 41 to 48 ms of waiting and 1 to 8 ms of CPU time per card.
- **The charts keep their time,** 5 minutes, 15 minutes or an hour, at every interval. The view keeps every point of the last 5 minutes, and
  before them one for every 2 s, with the average of the values in them, so that an hour at 250 ms is less than 3,000 points and not 14,400.
  A chart draws at most one point for every 2 pixels, again with the averages, so that a fast update moves the end of a line and does not
  draw noise. The table under the charts and the highest speed take the points as they are kept.

- **What was not measured is a dash and never 0.** Some zeros that the server exports mean "does not exist", such as a second card without
  one. They are left out by the gauges that say what there is.
- **Rates are differences of counters.** If one goes back, the server was started again, and the lines break there. They also break where nobody
  looked for three intervals, and at least 2 s. Expert and n-gram values are over 10 s, because the engine publishes them once a second.
- **Energy is an estimate** from the power at each reading of a card that the view gets, with straight lines between them. Nothing is added for time
  that nobody saw, neither the view nor the server's history. **"Energy used" and "Energy per million tokens" are over the time shown,** like the
  predicted experts, so that they are the same after a reload. Before the history they were since the view opened; the owner decided
  on 2026-12-15 to keep the time shown.
  Energy per token only counts the time between readings in which tokens were generated. Both are in kilowatt-hours,
  the unit of an electricity bill, with three significant digits; the energy per token is given per million tokens, which keeps it readable.
- **Predicted experts used** is the share of the copies that expert prediction started (`expert-prediction.md`) that their window then
  used, over the time shown, with both counts in its note. The page keeps the totals at each point and adds up how much they grew
  within each line, so that a restart and the time that nobody looked add nothing; at the old end of the hour that is off by up to 2 s
  of copies, because older points are averages. **"Off"** means that the server counts them and nothing was predicted since its
  start. That is how prediction looks when it is off, its default, and also with 0 copies per window, which the server does not tell
  apart. A server without the series has no tile. A chart beside the swaps has the share over 10 s, only once something was
  predicted, and the facts since the start have both counts. Only the main card predicts.
- **The experts on the SSD** (`ssd-experts.md`) are shown only while the tier is in use: when the RAM holds fewer than all 10,240 experts
  (`gravel_expert_ram_experts`), or the cache of experts was asked for any. With `--expert-ram all`, or when all fit, the server exports the
  lookups, reads and prefetches at 0 and the page is as before, and so it is for a server without the series. Then there are three tiles: **Experts in RAM**, the places of the cache as a share
  of all experts, which is the limit that `--expert-ram` set (the server does not say how full the cache is; it fills within seconds and
  stays full); **Read from the SSD**, bytes and experts per second over 10 s; and **Prefetched experts used**, the share of the experts read
  ahead that were asked for while still in RAM, over the time shown, like the predicted experts, and "Off" when nothing was read ahead since
  the start. Four charts beside the swaps: **Where experts came from**, the memory of a card, RAM or the SSD, as a share of all experts that
  were needed over 10 s, an **estimate**: the experts that the CPU ran are split by the share of the cache's lookups that missed, and the cache
  is also asked for the copies to the cards, which the server does not count apart; the experts and the bytes read from the SSD per
  second; and the prefetched experts used over 10 s, only once something was read ahead. The facts since the start have the experts in RAM,
  the cache's hits, the reads and their bytes, and the prefetches. The server's history keeps all six series, so that a reload keeps the
  charts.
- **Waiting requests** are those in flight beyond the slots in use. The server has no gauge for them.
- **The power of the CPU is missing,** because only root can read its counter.
- **Colours** are by the role of a card, blue for the main one. Dashes and the names in the legend say the same. The order was checked for colour
  blindness on both grounds.

Strata's Monitor (`index.html`, `app.js` at the commit in the notice) was the model for which panels there are. No code of it is used:

| Strata | Here |
|---|---|
| Speed: decode and prompt, with a small line | Changed: charts with axes. Also time to the first token and between tokens |
| GPU load, VRAM, temperature, power with its limit, PCIe | Changed: a panel for each card and charts with all cards. VRAM also by purpose |
| Averages of power and temperature without idle time | Changed: energy used and energy per token |
| Experts in VRAM | Changed: where they are, where they ran, swaps and bytes moved, for each tier, the predicted experts used, and the experts on the SSD |
| Conversation cache | Changed: hits and reused tokens of the prefix cache |
| Context fill | Left out here: KV cells of all slots instead |
| Model state, model card | Left out: the state is in the bar, the model in About |
| CPU load, system RAM, disk reads | Left out: the server does not export them. N-gram reads and pinned RAM instead |
| Recent requests, and their texts in `monitor.html` | Left out: `/metrics` has no single requests, and no conversation may get there. Totals instead |
| Heat map of the experts | Left out: the server does not export single experts |
| Load and unload, MCP servers | Left out: Gravel has neither |

## Keeping the end in view

The page follows the end of the conversation until the reader scrolls up. New text is not the only thing that moves the end: formulas are
drawn later, the text field grows, and a phone shows its keyboard. So a `ResizeObserver` on the messages and on their area does the
following, and no other code has to think of it. Short notices are at the top, because the figures and the button to send are at the bottom.

## Security

**Text from the model, and from a search, is never HTML.** The parser makes plain objects, and `answer-text.tsx` makes elements from a fixed list of them. Nothing uses `dangerouslySetInnerHTML`.
Addresses must be `http`, `https` or `mailto`. Images become links, because loading one would tell its server about the reader, and could
carry a conversation away. Formulas go through KaTeX with `trust: false`.

**The policy stops what would get past that:** no script or style that is not a file of the page, no connection to another server, no
frames, and Trusted Types with no policy allowed, which makes `innerHTML` throw. Tests in `web.rs` read our sources for such sinks. React's own code has them, but the policy stops them, which the test in Firefox shows.

**The API key** goes into a header and nowhere else. The browser keeps it for the tab, or for longer if the user wants that. Chats
are in IndexedDB. Both belong to the address of the page, so another program that later listens on the same port could read them.

**`img-src` allows `blob:` for the images of the reader,** which come from memory. Their addresses end when they are not shown any more. Images that the model writes stay links, and an
address on another server or a `data:` one is stopped by the policy.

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
| `node --test crates/gravel-server/tests/web/metrics.test.mjs` | The metrics view without a page: the parser, rates, restarts, energy, the interval, the thinning of points, the predicted experts, the experts on the SSD and the server's history |
| `node crates/gravel-server/tests/web/dashboard.mjs target/debug/examples/mock_server [PICTURES]` | The metrics view in Firefox, also with a reload, a restart, hostile metrics and histories, a key, and the experts on the SSD (`GRAVEL_MOCK_SSD=1`), hidden while all are in RAM |
| `node --test crates/gravel-server/tests/web/tools.test.mjs` | Tools, the conversation with them, the figures and the colours of code, without a page |
| `node crates/gravel-server/tests/web/tools.mjs target/debug/examples/mock_server` | Tools and the pie in Firefox, with a script as the model |
| `node --test crates/gravel-server/tests/web/images.test.mjs` | Headers of all kinds, hostile ones too, sizes and tokens, and the conversation with images |
| `node --test crates/gravel-server/tests/web/compact.test.mjs` | Compaction without a page: what is sent before and after it, the request for the summary, the count, and older chats |
| `node crates/gravel-server/tests/web/images.mjs target/debug/examples/mock_server [PICTURES]` | Images in Firefox: EXIF, sizes, refusals, paste, drop, a reload, a full store, Undo |
| `node crates/gravel-server/tests/web/real-images.mjs PATH_OF_GRAVEL PACK [PICTURES]` | Images with the real engine, and the page's count of tokens against the engine's |
| `node crates/gravel-server/tests/web/pictures.mjs target/debug/examples/mock_server DIRECTORY` | Nothing. It takes pictures of a made-up conversation |
| `node crates/gravel-server/tests/web/browser.mjs target/debug/examples/mock_server [PICTURES]` | The page in a Firefox without a window, against the mock, also with a slow stream |
| `node crates/gravel-server/tests/web/real.mjs PATH_OF_GRAVEL PACK [PICTURES [GPUS]]` | The real engine: reasoning, a second turn, Stop, a prompt that is too long, the date tool, and the power in the metrics view beside `nvidia-smi`. With `0,1` only the metrics view |

The scripts need Node 22.18 or later, which runs TypeScript, and no packages. `cargo test -p gravel-server --test web -- --ignored` runs all but the last, and builds the scripts again.
Only Firefox was tried.
