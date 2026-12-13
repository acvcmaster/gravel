// The scripts of the web page, without a browser: `node --test page.test.mjs`. Needs no packages.

import assert from "node:assert/strict";
import {describe, it} from "node:test";

import {chatTitle, filterChats, groupName, newChat, readChat, requestBody, requestMessages, retry, statsLine} from "../../web/src/history.ts";
import {createGuard} from "../../web/src/ime.ts";
import {parse, safeUrl} from "../../web/src/markdown.ts";
import {split} from "../../web/src/math.ts";
import {ServerError, eventParser, startAnswer} from "../../web/src/stream.ts";

// A short form of the tree: tag(children), with texts in quotes.
function brief(node) {
  if (typeof node === "string") return JSON.stringify(node);
  const inner = node.children.map(brief).join(" ");
  switch (node.tag) {
    case "code": return `code[${node.lang}](${JSON.stringify(node.text)})`;
    case "math": return `math${node.display ? "!" : ""}(${JSON.stringify(node.source)})`;
    case "a": return `a[${node.href}](${inner})`;
    case "ol": return `ol[${node.start}](${inner})`;
    default: return inner ? `${node.tag}(${inner})` : node.tag;
  }
}
const md = (text) => parse(text).map(brief).join(" ");

function* walk(nodes) {
  for (const node of nodes) {
    yield node;
    if (typeof node !== "string") yield* walk(node.children);
  }
}
// What a reader sees of a text.
const visible = (text) => [...walk(parse(text))].map((node) => (typeof node === "string" ? node : node.text ?? node.raw ?? "")).join("");

describe("markdown", () => {
  it("reads paragraphs, breaks and headings", () => {
    assert.equal(md("a\nb\n\nc"), 'p("a" br "b") p("c")');
    assert.equal(md("# One\n### Three ##\n#no"), 'h3("One") h4("Three") p("#no")');
    assert.equal(md("a\n\n---\nb"), 'p("a") hr p("b")');
  });
  it("reads emphasis, also inside each other, and leaves stray signs alone", () => {
    assert.equal(md("**a** *b* ~~c~~ __d__ _e_"), 'p(strong("a") " " em("b") " " del("c") " " strong("d") " " em("e"))');
    assert.equal(md("***a***"), 'p(strong(em("a")))');
    assert.equal(md("**a *b* c**"), 'p(strong("a " em("b") " c"))');
    assert.equal(md("2 * 3 * 4, 2*3*4, snake_case_name"), 'p("2 * 3 * 4, 2*3*4, snake_case_name")');
    assert.equal(visible("**open and *also"), "**open and *also");
    assert.equal(md("\\*a\\*"), 'p("*a*")');
  });
  it("reads code", () => {
    assert.equal(md("`a*b*` ``c`d``"), 'p(codespan("a*b*") " " codespan("c`d"))');
    assert.equal(md("```rust\nfn a() {}\n\n# b\n```\nc"), 'code[rust]("fn a() {}\\n\\n# b") p("c")');
    assert.equal(md("````\n```\na\n```\n````"), 'code[]("```\\na\\n```")');
    assert.equal(md("~~~py\na\n~~~"), 'code[py]("a")');
    assert.equal(md("```js\nstill writ"), 'code[js]("still writ")');
    assert.equal(md("```make\na:\n\tb\n```"), 'code[make]("a:\\n\\tb")');
  });
  it("reads lists with other blocks in them", () => {
    assert.equal(md("- a\n- b\n  - c\n- d"), 'ul(li("a") li("b" ul(li("c"))) li("d"))');
    assert.equal(md("3. a\n4. b"), 'ol[3](li("a") li("b"))');
    assert.equal(md("1. a\n\n   ```sh\n   x\n     y\n   ```\n\n2. b"), 'ol[1](li(p("a") code[sh]("x\\n  y")) li(p("b")))');
    assert.equal(md("- a\nmore\n\nafter"), 'ul(li("a" br "more")) p("after")');
    assert.equal(md("* a\n\n1. b"), 'ul(li("a")) ol[1](li("b"))');
    assert.equal(md("1. a\n\n   ```make\n   x:\n   \ty\n   ```"), 'ol[1](li(p("a") code[make]("x:\\n\\ty")))');
  });
  it("reads quotes and tables", () => {
    assert.equal(md("> a\n> - b"), 'blockquote(p("a") ul(li("b")))');
    assert.equal(md("| a | b |\n|---|:-:|\n| 1 | x \\| y |\n\nz"),
      'table(thead(tr(th("a") th("b"))) tbody(tr(td("1") td("x | y")))) p("z")');
    assert.equal(md("| a | b |\nno"), 'p("| a | b |" br "no")');
  });
  it("links to web addresses", () => {
    assert.equal(md("[a](https://x.example/b)"), 'p(a[https://x.example/b]("a"))');
    assert.equal(md("[a](https://x.example/b_(c)) d"), 'p(a[https://x.example/b_(c)]("a") " d")');
    assert.equal(md("see https://x.example/a_b_c. And (https://x.example/d)"),
      'p("see " a[https://x.example/a_b_c]("https://x.example/a_b_c") ". And (" a[https://x.example/d]("https://x.example/d") ")")');
    assert.equal(md("<https://x.example/>"), 'p(a[https://x.example/]("https://x.example/"))');
  });
  it("draws formulas and leaves prices and code alone", () => {
    assert.equal(md("a $x_1*y*$ b"), 'p("a " math("x_1*y*") " b")');
    assert.equal(md("\\[\na\n\n- b\n\\]"), 'p(math!("\\na\\n\\n- b\\n"))');
    assert.equal(md("It is $5 and $10."), 'p("It is $5 and $10.")');
    assert.equal(md("`$a$` and\n```\n$b$\n```"), 'p(codespan("$a$") " and") code[]("$b$")');
    assert.equal(md("**$a$**"), 'p(strong(math("a")))');
    assert.equal(md("> ```\n> $b$\n> ```"), 'blockquote(code[]("$b$"))');
    assert.equal(md("an open \\( stays **text**"), 'p("an open ( stays " strong("text"))');
  });
  it("cannot be confused by the characters it uses itself", () => {
    assert.equal(md("\uE0000\uE001 $a$"), 'p("\uFFFD0\uFFFD " math("a"))');
  });
});

describe("injection", () => {
  const attacks = [
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    "**<img src=x onerror=alert(1)>**",
    "# <svg/onload=alert(1)>",
    "| <img src=x onerror=alert(1)> | b |\n|---|---|\n| <iframe srcdoc='<script>1</script>'> | c |",
    "[a](javascript:alert(1))",
    "[a](JaVaScRiPt:alert(1))",
    "[a](\tjavascript:alert(1))",
    "[a](java\nscript:alert(1))",
    "[a](data:text/html,<script>alert(1)</script>)",
    "[a](vbscript:x)",
    "[a](file:///etc/passwd)",
    "[a](//evil.example)",
    "[a](/v1/models)",
    "[a](blob:https://x.example/1)",
    '[a](https://x.example/"onmouseover="alert(1))',
    "<javascript:alert(1)>",
    "![x](https://evil.example/?secret=1)",
    "```\"><img src=x onerror=alert(1)>\n</code></pre><script>alert(1)</script>\n```",
    "`</code><script>alert(1)</script>`",
    "$\\href{javascript:alert(1)}{x}$",
    "$</span><script>alert(1)</script>$",
    "<a href=\"javascript:alert(1)\">a</a>",
  ];
  const tags = new Set(["p", "br", "hr", "h3", "h4", "h5", "ul", "ol", "li", "blockquote", "table", "thead", "tbody", "tr", "th", "td",
    "strong", "em", "del", "codespan", "a", "code", "math"]);
  const fields = new Set(["tag", "children", "href", "start", "lang", "text", "source", "display", "raw"]);
  for (const attack of attacks) {
    it(`has only known elements and web addresses: ${JSON.stringify(attack).slice(0, 60)}`, () => {
      for (const node of walk(parse(attack))) {
        if (typeof node === "string") continue;
        assert.ok(tags.has(node.tag), node.tag);
        for (const field of Object.keys(node)) assert.ok(fields.has(field), field);
        if (node.tag === "a") assert.match(node.href, /^(https?|mailto):/);
      }
    });
  }
  it("shows HTML as the text that it is", () => {
    for (const attack of attacks.slice(0, 2)) assert.equal(visible(attack), attack);
  });
  it("only links to images, which would tell their server about the reader", () => {
    assert.equal(md("![x](https://evil.example/a)"), 'p(a[https://evil.example/a]("x"))');
  });
  it("accepts three kinds of address", () => {
    assert.equal(safeUrl("https://x.example"), "https://x.example/");
    assert.equal(safeUrl("mailto:a@x.example"), "mailto:a@x.example");
    for (const bad of ["javascript:1", "data:,x", "/v1", "", " javascript:1", "ftp://x"]) assert.equal(safeUrl(bad), null, bad);
  });
  it("takes no time to speak of for text made to take long", () => {
    const n = 30000;
    for (const text of ["[", "*", "`", "$", "\\(", "\\", "_a", "**a", "[a](", "<", "> ", "- ", "|", "~~", "``a", "$a ", "![a](h", "(h", "\n- a",
      "\n```\n", "http://(", "[a[b", "`a``"]) {
      const start = performance.now();
      parse(text.repeat(n));
      const spent = performance.now() - start;
      assert.ok(spent < 2000, `${JSON.stringify(text)} took ${spent} ms`);
    }
  });
});

describe("long lines", () => {
  const space = " ".repeat(100000), word = "a".repeat(100000);
  const lines = {
    "a divider of a table": `| a |\n---${space}x`,
    "a heading": `# a${space}b`,
    "a heading with marks": `# a ${"#".repeat(100000)}x`,
    "a code span": `\` ${word}\``,
    "a code span of words": `\` ${"a ".repeat(50000)}b\``,
    "a fence": `\`\`\`${space}\``,
    "a fence of tildes": `${"~".repeat(100000)}\``,
    "addresses": `https://a.example/${")".repeat(1900)} `.repeat(50),
  };
  for (const [name, line] of Object.entries(lines)) {
    it(`takes no time to speak of for ${name}`, () => {
      const start = performance.now();
      parse(line);
      const spent = performance.now() - start;
      assert.ok(spent < 1000, `${spent} ms`);
    });
  }
  it("still reads the short ones", () => {
    assert.equal(md("## a b ##"), 'h3("a b")');
    assert.equal(md("# a#"), 'h3("a#")');
    assert.equal(md("# C # #"), 'h3("C #")');
    assert.equal(md("`` `a` `` and ` `"), 'p(codespan("`a`") " and " codespan(" "))');
    assert.equal(md("| a |\n:-: \n| b |"), 'table(thead(tr(th("a"))) tbody(tr(td("b"))))');
    assert.equal(md("~~~ rust x\na\n~~~"), 'code[rust x]("a")');
    assert.equal(md("(https://x.example/b_(c))."), 'p("(" a[https://x.example/b_(c)]("https://x.example/b_(c)") ").")');
  });
});

describe("stored chats", () => {
  it("are read as they were written", () => {
    const chat = {id: "c1", title: "t", time: 5, messages: [
      {role: "user", text: "a", time: 1, reasoning: ""},
      {role: "assistant", text: "b", reasoning: "r", time: 2, seconds: 1.5, stats: "s", error: "e", stopped: true, limited: true},
    ]};
    assert.deepEqual(readChat(structuredClone(chat)), chat);
  });
  it("are left out if they are not chats", () => {
    const message = {role: "user", text: "a"};
    for (const bad of [null, 1, "x", {}, {id: 1, messages: []}, {id: "a"}, {id: "a", messages: "b"}, {id: "a", messages: [null]},
      {id: "a", messages: [message, {role: "system", text: "a"}]}, {id: "a", messages: [{role: "user", text: {}}]}]) {
      assert.equal(readChat(bad), null, JSON.stringify(bad));
    }
  });
  it("lose the parts that have another type", () => {
    const bad = {id: "a", title: {}, time: "x", messages: [{role: "assistant", text: "b", reasoning: 1, seconds: "9", stats: {}, onclick: "x"}]};
    assert.deepEqual(readChat(bad), {id: "a", title: "", time: 0, messages: [{role: "assistant", text: "b", reasoning: ""}]});
  });
});

describe("math", () => {
  it("keeps the text whole", () => {
    for (const text of ["a $b$ c", "\\(a\\) `\\(b\\)` $$c$$ \\[d", "$1 $x$ \\$y$", "```\n$a$\n```\n$b$"]) {
      assert.equal(split(text).map((part) => part.raw).join(""), text);
    }
  });
});

describe("history", () => {
  const user = (text) => ({role: "user", text});
  const answer = (text, reasoning = "") => ({role: "assistant", text, reasoning});

  it("sends answers back exactly, with their reasoning", () => {
    const messages = [user("a"), answer(" b\n\n", "\n r \n"), user("c")];
    assert.deepEqual(requestMessages(messages), [
      {role: "user", content: "a"},
      {role: "assistant", content: " b\n\n", reasoning_content: "\n r \n"},
      {role: "user", content: "c"},
    ]);
  });
  it("never leaves out a question, however its answer ended", () => {
    assert.deepEqual(requestMessages([user("a"), answer("", "thinking"), user("b")]),
      [{role: "user", content: "a"}, {role: "assistant", content: "", reasoning_content: "thinking"}, {role: "user", content: "b"}]);
    // Stopped before anything came, or the server could not be reached.
    for (const end of [{stopped: true}, {error: "The server cannot be reached."}]) {
      assert.deepEqual(requestMessages([user("a"), {...answer(""), ...end}, user("b")]), [{role: "user", content: "a"}, {role: "user", content: "b"}]);
    }
  });
  it("leaves out only what the server refused before it generated anything", () => {
    const refused = {...answer(""), error: "too long", refused: true};
    assert.deepEqual(requestMessages([user("a"), answer("b"), user("long"), refused, user("c")]).map(({content}) => content), ["a", "b", "c"]);
  });
  it("sends only what was set", () => {
    const settings = {effort: "low", temperature: 0, top_p: null, top_k: null, max_tokens: 9};
    const body = requestBody([user("a")], {model: "m", settings});
    assert.deepEqual(body, {
      model: "m",
      messages: [{role: "user", content: "a"}],
      stream: true,
      stream_options: {include_usage: true, continuous_usage_stats: true},
      reasoning_effort: "low",
      temperature: 0,
      max_tokens: 9,
    });
  });
  it("goes back to the question of an answer", () => {
    const messages = [user("a"), answer("b"), user("c"), answer("d")];
    assert.deepEqual(retry(messages, 1), messages.slice(0, 1));
    assert.deepEqual(retry(messages, 3), messages.slice(0, 3));
    assert.equal(retry([answer("x")], 0), null);
  });
  it("names, finds and groups chats", () => {
    const now = new Date(2026, 11, 11, 12).getTime();
    const chat = (text, days) => ({...newChat(now - days * 86400000), messages: [user(text)]});
    const list = [chat("old thing", 3), chat("new thing\nmore", 0)];
    assert.deepEqual(filterChats(list, "").map(chatTitle), ["new thing", "old thing"]);
    assert.deepEqual(filterChats(list, "MORE").map(chatTitle), ["new thing"]);
    assert.equal(chatTitle(newChat()), "New chat");
    assert.deepEqual([0, 1, 3, 20, 90].map((days) => groupName(now - days * 86400000, now)),
      ["Today", "Yesterday", "Previous 7 days", "Previous 30 days", "Older"]);
  });
  it("tells speed, waiting, cache and counts", () => {
    const usage = {prompt_tokens: 1000, completion_tokens: 101, prompt_tokens_details: {cached_tokens: 999},
      completion_tokens_details: {reasoning_tokens: 40}};
    const timing = {usage, startedAt: 0, firstAt: 150, countedAt: 1150, resumed: false};
    assert.equal(statsLine(timing, 32768),
      "100.0 tok/s · first token 150 ms · cache 99% · 101 output (40 reasoning) · 1,000 prompt (999 cached) · context 1,101 of 32,768");
    assert.ok(!statsLine({...timing, resumed: true}, 0).includes("tok/s"));
    assert.equal(statsLine({...timing, usage: null}, 0), "");
    // Before the engine has looked, no cached tokens means nothing.
    const early = {prompt_tokens: 10, completion_tokens: 0};
    assert.equal(statsLine({...timing, usage: early, firstAt: 0}, 0), "0 output · 10 prompt");
  });
});

describe("ime", () => {
  it("keeps the Enter that ends a conversion, and only that one", () => {
    const guard = createGuard();
    const enter = {key: "Enter", keyCode: 13, isComposing: false};
    assert.equal(guard.keyDown({...enter, isComposing: true}, 0), true);
    guard.compositionEnd(100);
    assert.equal(guard.keyDown(enter, 110), true);
    assert.equal(guard.keyDown(enter, 120), false);
  });
});

describe("stream", () => {
  const chunk = (text) => JSON.stringify({choices: [{delta: {content: text}}]});
  const frame = (id, data) => `id: ${id}\ndata: ${data}\n\n`;

  it("splits events wherever the network cuts them", () => {
    const text = `: keep-alive\n\n${frame(1, '{"a":"é"}')}${frame(2, "[DONE]")}`;
    for (let size = 1; size < text.length; size++) {
      const parser = eventParser(), events = [];
      for (let i = 0; i < text.length; i += size) events.push(...parser(text.slice(i, i + size)));
      assert.deepEqual(events, [{id: 1, data: '{"a":"é"}'}, {id: 2, data: "[DONE]"}]);
    }
  });

  // A server whose connections each send some text and then end, break or stay silent.
  function server(connections) {
    const calls = [];
    const fetch = async (url, options = {}) => {
      calls.push({method: options.method || "GET", url, headers: options.headers});
      if (options.method === "DELETE") return new Response("{}");
      const {text = "", status = 200, then = "end", id = "abc", unreachable = false} = connections.shift();
      if (unreachable) throw new TypeError("unreachable");
      const body = new ReadableStream({
        start(controller) {
          options.signal?.addEventListener("abort", () => controller.error(new DOMException("aborted", "AbortError")));
          controller.enqueue(new TextEncoder().encode(text));
        },
        pull(controller) {
          if (then === "end") controller.close();
          if (then === "break") controller.error(new TypeError("network"));
          return then === "wait" ? new Promise(() => {}) : undefined;
        },
      });
      return new Response(body, {status, headers: id ? {"x-gravel-stream": id} : {}});
    };
    return {calls, fetch};
  }
  function ask({fetch}, pauses = [1, 1, 1]) {
    const out = {text: "", connection: []};
    const request = startAnswer({
      body: {}, headers: () => ({Authorization: "Bearer k"}), fetch, pauses,
      onChunk(part) { out.text += part.choices[0].delta.content; },
      onConnection(is) { out.connection.push(is); },
    });
    return {...request, out};
  }

  it("reads an answer to its end", async () => {
    const fake = server([{text: frame(1, chunk("a")) + frame(2, chunk("b")) + frame(3, "[DONE]")}]);
    const {done, out} = ask(fake);
    await done;
    assert.equal(out.text, "ab");
    assert.equal(fake.calls.length, 1);
    assert.equal(fake.calls[0].headers["x-gravel-resumable"], "true");
  });
  it("comes back after a break, without a gap or a repetition", async () => {
    const fake = server([
      {text: `${frame(1, chunk("a"))}id: 2\ndata: {"cho`, then: "break"},
      {unreachable: true},
      {text: frame(2, chunk("b"))},
      {text: frame(3, chunk("c")) + frame(4, "[DONE]")},
    ]);
    const {done, out} = ask(fake);
    await done;
    assert.equal(out.text, "abc");
    assert.deepEqual(fake.calls.slice(1).map((call) => [call.url, call.headers["Last-Event-ID"]]),
      [["v1/streams/abc", "1"], ["v1/streams/abc", "1"], ["v1/streams/abc", "2"]]);
    assert.equal(fake.calls[1].headers.Authorization, "Bearer k");
  });
  it("gives up when the server stays away", async () => {
    const fake = server([{then: "break"}, {unreachable: true}, {unreachable: true}, {unreachable: true}]);
    await assert.rejects(ask(fake).done, /connection to the server was lost/);
  });
  it("tells why the server refused, and does not come back for it", async () => {
    const text = JSON.stringify({error: {message: "too long"}});
    await assert.rejects(ask(server([{text, status: 400, id: null}])).done,
      (error) => error instanceof ServerError && error.status === 400 && error.message === "too long");
    await assert.rejects(ask(server([{text: frame(1, text)}])).done, /too long/);
  });
  it("stops the generation on the server, and not only here", async () => {
    const fake = server([{text: frame(1, chunk("a")), then: "wait"}]);
    const {done, stop, out} = ask(fake);
    while (!out.text) await new Promise((resolve) => { setTimeout(resolve, 1); });
    await stop();
    await done;
    const last = fake.calls.at(-1);
    assert.deepEqual([last.method, last.url, last.headers.Authorization], ["DELETE", "v1/streams/abc", "Bearer k"]);
  });
  it("stops a request that has no id yet once it has one", async () => {
    const fake = server([{then: "wait"}]);
    const {done, stop} = ask(fake);
    await Promise.all([stop(), done]);
    assert.equal(fake.calls.at(-1).method, "DELETE");
  });
});
