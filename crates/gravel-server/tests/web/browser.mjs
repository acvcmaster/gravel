// The web page in a real browser against the mock server: `node browser.mjs PATH_OF_MOCK_SERVER [DIRECTORY_FOR_SCREENSHOTS]`.
// With `ONLY=words`, only the checks whose names have these words run.
//
// The page reaches the server through a small proxy in this script, which can cut the connection and records the requests. It
// passes every byte on as it is.

import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {mkdir} from "node:fs/promises";
import {createServer} from "node:net";
import {connect} from "node:net";
import {join} from "node:path";

import {lineOf, startFirefox} from "./firefox.mjs";

const [, , binary, pictures] = process.argv;
if (pictures) await mkdir(pictures, {recursive: true});

async function startServer(key) {
  const server = spawn(binary, ["0"], {stdio: ["ignore", "pipe", "inherit"], env: {...process.env, GRAVEL_API_KEY: key || undefined}});
  const [, port] = await lineOf(server.stdout, /listening on .*:(\d+)/);
  return {port: Number(port), stop: () => server.kill()};
}

// Splits what comes over a connection into requests.
function requestReader(onRequest) {
  let rest = Buffer.alloc(0);
  return (data) => {
    rest = Buffer.concat([rest, data]);
    for (let end; (end = rest.indexOf("\r\n\r\n")) >= 0;) {
      const head = rest.toString("utf8", 0, end);
      const length = Number(/^content-length: (\d+)/im.exec(head)?.[1] ?? 0);
      if (rest.length < end + 4 + length) return;
      onRequest({head, body: rest.toString("utf8", end + 4, end + 4 + length)});
      rest = rest.subarray(end + 4 + length);
    }
  };
}

const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

// Passes connections on to a port. `cut` breaks those that are open. With `pace.pause`, answers arrive in pieces of
// `pace.bytes` with so many milliseconds between them, as from an engine.
async function startProxy(port) {
  const open = new Set(), requests = [], pace = {pause: 0, bytes: 2000};
  async function slowly(far, near) {
    for await (const data of far) {
      for (let at = 0; at < data.length && !near.destroyed;) {
        const end = pace.pause ? at + pace.bytes : data.length;
        near.write(data.subarray(at, end));
        at = end;
        if (pace.pause) await sleep(pace.pause);
      }
    }
    near.end();
  }
  const proxy = createServer((near) => {
    const far = connect(port, "127.0.0.1");
    open.add(near);
    near.on("data", requestReader((request) => requests.push(request)));
    near.pipe(far);
    slowly(far, near).catch(() => near.destroy());
    for (const socket of [near, far]) {
      socket.on("error", () => {});
      socket.on("close", () => { open.delete(near); near.destroy(); far.destroy(); });
    }
  });
  await new Promise((resolve) => { proxy.listen(0, "127.0.0.1", resolve); });
  return {
    origin: `http://127.0.0.1:${proxy.address().port}`,
    requests,
    pace,
    sent: (start) => requests.filter(({head}) => head.startsWith(start)),
    cut() { for (const socket of open) socket.resetAndDestroy(); },
    stop() { proxy.close(); for (const socket of open) socket.destroy(); },
  };
}

const ENTER = "";
const idle = () => document.getElementById("stop-button").hidden;
async function ask(tab, text, wait = true) {
  const count = await tab.run(() => document.querySelectorAll(".message").length);
  await tab.run((value) => {
    const input = document.getElementById("input");
    input.value = value;
    input.dispatchEvent(new Event("input", {bubbles: true}));
    input.focus();
  }, text);
  await tab.press(ENTER);
  await tab.until("the question", (before) => document.querySelectorAll(".message").length >= before + 2, count);
  if (wait) await tab.until("the answer", idle);
}
const bodies = (proxy) => proxy.sent("POST /v1/").map(({body}) => JSON.parse(body));
async function eventually(what, condition) {
  for (let i = 0; i < 200; i++) {
    if (condition()) return;
    await new Promise((resolve) => { setTimeout(resolve, 50); });
  }
  throw new Error(`timed out: ${what}`);
}
const answerText = () => [...document.querySelectorAll(".answer")].at(-1).innerText;

const ATTACK = [
  "<script>window.hacked = 1</script> <img src=x onerror='window.hacked = 2'>",
  "",
  "[click](javascript:window.hacked=3) [data](data:text/html,<script>opener.hacked=10</script>) [fine](https://fine.example/\"onmouseover=\"window.hacked=4) ![i](https://evil.example/leak)",
  "",
  "| <svg onload=window.hacked=5> | b |",
  "|---|---|",
  "| <iframe srcdoc='<script>parent.hacked=6</script>'></iframe> | $\\href{javascript:window.hacked=7}{x}$ |",
  "",
  "```html\"><img src=x onerror=window.hacked=8>",
  "</code></pre><script>window.hacked = 9</script>",
  "```",
].join("\n");

const SAMPLE = `The sum of the first *n* numbers is $\\frac{n(n+1)}{2}$, because the pairs from both ends are all alike:

$$\\sum_{k=1}^{n} k = \\frac{n(n+1)}{2}$$

1. Take a list, for example \`[1, 2, 3, 4]\`.
2. Pair the ends:
   - \`1 + 4 = 5\`
   - \`2 + 3 = 5\`

\`\`\`rust
/// The sum of the first \`n\` numbers.
fn sum(n: u64) -> u64 {
    n * (n + 1) / 2
}
\`\`\`

| n | Sum |
|---|---|
| 4 | 10 |
| 100 | **5,050** |

See [triangular numbers](https://en.wikipedia.org/wiki/Triangular_number).`;

const FORMULAS = Array.from({length: 30}, (_, i) => `Step ${i}:\n\n$$\\sum_{k=1}^{n} k = \\frac{\\frac{a}{b}}{\\frac{c}{${i}}}$$`).join("\n\n");
const PARAGRAPHS = Array.from({length: 40}, (_, i) => `${i}. Some words that go on for long enough to need a second line on a phone.`).join("\n\n");
const CODE = `\`\`\`rust\n${"let x = 1;\n".repeat(60)}\`\`\``;

// Whether the figures under the last answer are whole and above the composer, and how far the end of the chat is away.
const figures = () => {
  const area = document.getElementById("scroll"), box = [...document.querySelectorAll(".stats")].at(-1).getBoundingClientRect();
  const middle = document.elementFromPoint(box.left + 10, box.bottom - 4);
  return {
    seen: box.height > 10 && box.top >= area.getBoundingClientRect().top && box.bottom <= document.getElementById("composer").getBoundingClientRect().top
      && !!middle?.closest(".stats"),
    away: Math.abs(area.scrollHeight - area.scrollTop - area.clientHeight) > 2,
  };
};
const settle = (tab) => tab.run(() => new Promise((resolve) => { setTimeout(resolve, 400); }));
const draft = (tab, text) => tab.run((value) => {
  document.getElementById("input").value = value;
  document.getElementById("input").dispatchEvent(new Event("input", {bubbles: true}));
}, text);

const checks = {
  async "shows the figures under the last answer whole"({tab, proxy}) {
    const whole = {seen: true, away: false};
    for (const [name, width, height] of [["desktop", 1200, 900], ["phone", 390, 800]]) {
      await tab.size(width, height);
      for (const [kind, text] of Object.entries({short: "Yes.", long: PARAGRAPHS, formulas: FORMULAS, code: CODE})) {
        await tab.run(() => document.getElementById("new-button").click());
        await ask(tab, `__echo__ ${text}`);
        await settle(tab);
        assert.deepEqual(await tab.run(figures), whole, `${name}, ${kind}`);
        if (pictures) await tab.screenshot(join(pictures, `figures-${name}-${kind}.png`));
        await draft(tab, "a\nb\nc\nd\ne\nf");
        await settle(tab);
        assert.deepEqual(await tab.run(figures), whole, `${name}, ${kind}, with a long draft`);
        await draft(tab, "");
      }
      // A chat that is opened again, and a window that gets lower, as with the keyboard of a phone.
      await tab.open(`${proxy.origin}/`);
      await tab.until("the chat", () => document.querySelectorAll(".message").length >= 2);
      await tab.size(width, height / 2);
      await settle(tab);
      assert.deepEqual(await tab.run(figures), whole, `${name}, lower`);
    }
    await tab.size(1200, 900);
  },

  async "follows an answer while it is written, until the reader scrolls up"({tab, proxy}) {
    const away = () => {
      const area = document.getElementById("scroll");
      return Math.round(area.scrollHeight - area.scrollTop - area.clientHeight);
    };
    try {
      for (const [name, width] of [["desktop", 1200], ["phone", 390]]) {
        await tab.size(width, 800);
        for (const [kind, text] of Object.entries({long: PARAGRAPHS, formulas: FORMULAS})) {
          await tab.run(() => document.getElementById("new-button").click());
          proxy.pace.pause = kind === "formulas" ? 60 : 15;
          await ask(tab, `__echo__ ${text}`, false);
          // Looks after every layout, behind the page's own observer.
          await tab.run(() => {
            const area = document.getElementById("scroll");
            window.worst = 0;
            window.looks = 0;
            window.looking = new ResizeObserver(() => {
              window.looks++;
              window.worst = Math.max(window.worst, area.scrollHeight - area.scrollTop - area.clientHeight);
            });
            window.looking.observe(document.getElementById("messages"));
          });
          await sleep(1500);
          assert.equal(await tab.run(idle), false, "too fast to see anything");
          if (pictures) await tab.screenshot(join(pictures, `writing-${name}-${kind}.png`));
          const {worst, looks} = await tab.run(() => { window.looking.disconnect(); return {worst: window.worst, looks: window.looks}; });
          assert.ok(looks > 5, `${looks} looks`);
          assert.ok(worst <= 2, `${name}, ${kind}: ${worst} px behind`);

          await tab.wheel(width - 60, 300, -200);
          // The browser scrolls smoothly, which takes longer on a busy machine.
          await tab.run(async () => {
            const area = document.getElementById("scroll");
            for (let last = null, same = 0; same < 10; last = area.scrollTop) { same = area.scrollTop === last ? same + 1 : 0; await new Promise((resolve) => { setTimeout(resolve, 50); }); }
          });
          assert.ok(await tab.run(away) > 50, "the wheel did nothing");
          // The text that the reader sees has to stay where it is. The number of the scroll position can change, when a formula above is drawn late.
          const place = () => { window.seen ??= [...document.querySelectorAll(".answer > *, .answer li")].find((element) => element.getBoundingClientRect().top > 150); return window.seen.getBoundingClientRect().top; };
          await tab.run(() => { window.seen = null; });
          const before = await tab.run(place);
          await sleep(500);
          const after = await tab.run(place);
          assert.ok(Math.abs(after - before) <= 2 && await tab.run(() => window.seen.isConnected), `the page took the reader away: ${before} and ${after}, ${kind}, ${name}, ${await tab.run(away)} from the end`);
          await tab.wheel(width - 60, 300, 100000);
          await sleep(500);
          assert.ok(await tab.run(away) <= 2, "it does not follow again");
          proxy.pace.pause = 0;
          await tab.until("the answer", idle);
          await settle(tab);
          assert.deepEqual(await tab.run(figures), {seen: true, away: false});
        }
      }
    } finally { proxy.pace.pause = 0; }
    await tab.run(() => [...document.querySelectorAll(".reasoning summary")].at(-1).click());
    const place = () => [...document.querySelectorAll(".reasoning summary")].at(-1).getBoundingClientRect().top;
    const before = await tab.run(place);
    await settle(tab);
    assert.equal(await tab.run(place), before, "opening the reasoning moved it away");
    await tab.size(1200, 900);
    await tab.run(() => document.getElementById("new-button").click());
  },

  async "does not take a text that gets shorter and longer again for a reader who scrolls up"({tab}) {
    await tab.run(() => document.getElementById("new-button").click());
    await ask(tab, `__echo__ ${PARAGRAPHS}`);
    await settle(tab);
    // Both between two frames, as when the reasoning closes and the rest of the answer comes with it. The browser tells of the scrolling only afterwards.
    await tab.run(async () => {
      const area = document.getElementById("scroll"), messages = document.getElementById("messages"), box = document.createElement("div");
      messages.lastElementChild.style.display = "none";
      void area.scrollHeight;
      messages.lastElementChild.style.display = "";
      box.style.height = "300px";
      messages.prepend(box);
      await new Promise((resolve) => { setTimeout(resolve, 300); });
      box.remove();
    });
    await settle(tab);
    assert.deepEqual(await tab.run(figures), {seen: true, away: false});
  },

  async "leaves finished blocks alone while a long answer is written"({tab, proxy}) {
    await tab.run(() => document.getElementById("new-button").click());
    await ask(tab, "__echo__ An earlier **answer**.");
    try {
      proxy.pace.pause = 15;
      await ask(tab, `__echo__ ${PARAGRAPHS}\n\n${CODE}\n\n${PARAGRAPHS.replaceAll(".", "!")}`, false);
      await tab.until("some blocks", () => [...document.querySelectorAll(".answer")].at(-1).children.length > 0
        && [...document.querySelectorAll(".answer")].at(-1).innerText.length > 400);
      await tab.run(() => {
        const answers = [...document.querySelectorAll(".answer")], first = answers.at(-1).querySelector("li");
        getSelection().selectAllChildren(first);
        window.kept = {first, text: first.textContent, earlier: answers.at(-2).firstChild, changes: 0};
        // Everything before the last answer, which nothing may touch.
        for (const message of [...document.querySelectorAll(".message")].slice(0, -1)) {
          new MutationObserver((list) => { window.kept.changes += list.length; }).observe(message, {subtree: true, childList: true, characterData: true, attributes: true});
        }
      });
      await sleep(1500);
      assert.equal(await tab.run(idle), false, "too fast to see anything");
      const found = await tab.run(() => ({there: window.kept.first.isConnected && window.kept.earlier.isConnected, changes: window.kept.changes,
        selected: getSelection().toString().trim() === window.kept.text.trim()}));
      assert.deepEqual(found, {there: true, changes: 0, selected: true});
    } finally { proxy.pace.pause = 0; }
    await tab.until("the end", idle);
    await tab.run(() => document.getElementById("new-button").click());
  },

  async "answers with reasoning and sends both back exactly"({tab, proxy}) {
    await ask(tab, "__echo__ One  **two**\n\n- three");
    assert.equal(await tab.run(() => document.querySelector(".answer strong").textContent), "two");
    const reasoning = () => {
      const details = [...document.querySelectorAll(".reasoning")].at(-1);
      return {hidden: details.hidden, open: details.open, text: details.querySelector(".reasoning-text").textContent};
    };
    assert.deepEqual(await tab.run(reasoning), {hidden: false, open: false, text: ""});
    await tab.run(() => [...document.querySelectorAll(".reasoning summary")].at(-1).click());
    await tab.until("the reasoning", () => [...document.querySelectorAll(".reasoning-text")].at(-1).textContent === "Let me think about it.");
    assert.match(await tab.run(() => document.querySelector(".stats").textContent), /cache \d+% · \d+ output \(5 reasoning\) · \d+ prompt/);
    await ask(tab, "next");
    const body = bodies(proxy).at(-1);
    assert.deepEqual(body.messages[1], {role: "assistant", content: "One  **two**\n\n- three", reasoning_content: "Let me think about it."});
    assert.equal(body.messages.length, 3);
    assert.equal(body.reasoning_effort, "high");
    assert.deepEqual(body.stream_options, {include_usage: true, continuous_usage_stats: true});
  },

  async "never runs or loads what the model writes"({tab, firefox}) {
    await ask(tab, `__echo__ ${ATTACK}`);
    await tab.run(() => new Promise((resolve) => { setTimeout(resolve, 300); }));
    const found = await tab.run(() => ({
      hacked: window.hacked ?? null,
      foreign: document.querySelectorAll(".answer :is(script, img, iframe, svg:not(.icon), object, embed, form, style)").length,
      handlers: [...document.querySelectorAll("#messages *")].flatMap((element) => [...element.attributes])
        .filter(({name}) => name.startsWith("on") || name === "srcdoc" || name === "style").length,
      links: [...document.querySelectorAll(".answer a")].map((a) => [a.protocol, a.target, a.rel]),
      text: document.querySelectorAll(".answer")[document.querySelectorAll(".answer").length - 1].innerText,
    }));
    assert.equal(found.hacked, null);
    assert.equal(found.foreign, 0);
    assert.equal(found.handlers, 0);
    assert.equal(found.links.length, 2);
    for (const link of found.links) assert.deepEqual(link, ["https:", "_blank", "noopener noreferrer nofollow"]);
    assert.match(found.text, /<script>window\.hacked = 1<\/script>/);
    const urls = firefox.logs.filter((event) => event.method === "network.beforeRequestSent" && event.params.context === tab.context)
      .map((event) => event.params.request.url)
      // Firefox draws formulas with a font of its own, from a data address.
      .filter((url) => !/^(?:about|data):/.test(url));
    assert.ok(urls.length > 10);
    assert.deepEqual(urls.filter((url) => !url.startsWith("http://127.0.0.1:")), []);
  },

  async "shows stored chats as text, and starts in spite of broken ones"({firefox, proxy}) {
    const tab = await firefox.openTab();
    await tab.open(`${proxy.origin}/`);
    await tab.run(async (attack) => {
      const open = indexedDB.open("gravel", 1);
      await new Promise((resolve) => { open.onsuccess = resolve; });
      const chats = open.result.transaction("chats", "readwrite").objectStore("chats");
      const html = "<img src=x onerror='window.hacked = 1'>";
      const answer = {role: "assistant", text: attack, reasoning: html, error: html, stats: html, time: 1, seconds: 1};
      chats.put({id: "hostile", title: html, time: Date.now(), messages: [{role: "user", text: html, time: 1}, answer]});
      chats.put({id: "broken", title: 5, time: {}, messages: [{role: "assistant", text: "a", seconds: "x", stats: {}}]});
      chats.put({id: "worse", messages: [{role: "user", text: null}]});
      await new Promise((resolve) => { chats.transaction.oncomplete = resolve; });
      localStorage.setItem("gravel.chat", '"hostile"');
      localStorage.setItem("gravel.settings", JSON.stringify({effort: html, temperature: html, show_reasoning: html}));
      localStorage.setItem("gravel.theme", JSON.stringify(html));
    }, ATTACK);
    await tab.open(`${proxy.origin}/`);
    await tab.until("the chat", () => document.querySelectorAll(".message").length === 2);
    await tab.run(() => document.querySelector(".reasoning summary").click());
    await settle(tab);
    const found = await tab.run(() => ({
      hacked: window.hacked ?? null,
      foreign: document.querySelectorAll("main :is(script, img:not([src='web/mark.svg']), iframe, object, embed, style)").length,
      stats: document.querySelector(".stats").textContent,
      titles: [...document.querySelectorAll(".chat-title")].filter((title) => title.textContent.startsWith("<img")).length,
      effort: document.getElementById("effort").value,
      theme: document.documentElement.dataset.theme,
    }));
    const html = "<img src=x onerror='window.hacked = 1'>";
    assert.deepEqual(found, {hacked: null, foreign: 0, stats: html, titles: 1, effort: "high", theme: "light"});
    await tab.run(async () => {
      const open = indexedDB.open("gravel", 1);
      await new Promise((resolve) => { open.onsuccess = resolve; });
      const chats = open.result.transaction("chats", "readwrite").objectStore("chats");
      for (const id of ["hostile", "broken", "worse"]) chats.delete(id);
      await new Promise((resolve) => { chats.transaction.oncomplete = resolve; });
      localStorage.clear();
      localStorage.setItem("gravel.tools", '{"date_time": false}');
    });
    await tab.close();
  },

  async "survives formulas that are made to break it"({tab}) {
    await ask(tab, `__echo__ $${"\\sqrt{".repeat(1500)}x${"}".repeat(1500)}$\n\n$\\kern-20em\\kern-20em\\rule{20em}{20em} a$`);
    await settle(tab);
    await ask(tab, "__echo__ still here");
    assert.equal((await tab.run(answerText)).trim(), "still here");
  },

  async "is protected even if a script of the page made a mistake"({tab}) {
    const results = await tab.run(async () => {
      const out = {};
      const box = document.createElement("div");
      document.body.append(box);
      try { box.innerHTML = "<img src=x onerror='window.hacked = 1'>"; } catch (error) { out.html = error.name; }
      const script = document.createElement("script");
      try { script.text = "window.hacked = 2"; document.body.append(script); } catch (error) { out.script = error.name; }
      try { await fetch("http://evil.example/"); } catch (error) { out.fetch = error.name; }
      await new Promise((resolve) => { setTimeout(resolve, 200); });
      box.remove();
      script.remove();
      return {...out, hacked: window.hacked ?? null};
    });
    assert.deepEqual(results, {html: "TypeError", script: "TypeError", fetch: "TypeError", hacked: null});
  },

  async "draws formulas, code, lists and tables"({tab}) {
    await ask(tab, `__echo__ ${SAMPLE}`);
    await tab.until("the formulas", () => document.querySelectorAll(".answer math mfrac").length === 2);
    const height = await tab.run(() => document.querySelector(".answer math mfrac").getBoundingClientRect().height);
    assert.ok(height > 15, `a fraction ${height} px high`);
    assert.match(await tab.run(() => [...document.querySelectorAll(".code pre")].at(-1).textContent), /^\/\/\/ The sum.*\n.*\n {4}n \*/);
  },

  async "stops on the server too"({tab, proxy}) {
    await ask(tab, "__wait_cancel__", false);
    await tab.until("the start", () => document.getElementById("messages").innerText.includes("waiting"));
    await tab.run(() => document.getElementById("stop-button").click());
    await tab.until("the end", idle);
    await tab.until("the remark", () => [...document.querySelectorAll(".remark")].at(-1).textContent === "Stopped.");
    await eventually("the DELETE", () => proxy.sent("DELETE ").length > 0);
    assert.match(proxy.sent("DELETE ")[0].head, /^DELETE \/v1\/streams\/[0-9a-f]{32} /);
    assert.equal(proxy.sent("DELETE ").length, 1);
  },

  async "picks an answer up after the connection broke"({tab, proxy}) {
    await ask(tab, "__wait_cancel__", false);
    await tab.until("the start", answerText);
    proxy.cut();
    await tab.until("the return", () => document.getElementById("status").dataset.state === "busy");
    await eventually("the return", () => proxy.sent("GET /v1/streams/").length > 0);
    assert.match(proxy.sent("GET /v1/streams/")[0].head, /last-event-id: [1-9]/i);
    assert.equal(await tab.run(idle), false);
    assert.equal((await tab.run(answerText)).trim(), "waiting");
    await tab.run(() => document.getElementById("stop-button").click());
    await tab.until("the end", idle);
  },

  async "tries again, edits a question and takes it back"({tab, proxy}) {
    await tab.run(() => document.getElementById("new-button").click());
    await ask(tab, "__echo__ first");
    const before = bodies(proxy).length;
    await tab.run(() => document.querySelector('.message.assistant [aria-label="Try again"]').click());
    await tab.until("the next answer", idle);
    assert.equal(bodies(proxy).length, before + 1);
    assert.deepEqual(bodies(proxy).at(-1).messages, [{role: "user", content: "__echo__ first"}]);
    assert.equal(await tab.run(() => document.querySelectorAll(".message").length), 2);
    await tab.run(() => document.querySelector('[aria-label="Edit and ask again"]').click());
    assert.equal(await tab.run(() => document.getElementById("input").value), "__echo__ first");
    assert.equal(await tab.run(() => document.querySelectorAll(".message").length), 0);
    await tab.run(() => [...document.querySelectorAll(".toast button")].at(-1).click());
    assert.equal(await tab.run(() => document.querySelectorAll(".message").length), 2);
  },

  async "shows what went wrong, and leaves it out of the next question"({tab, proxy}) {
    await ask(tab, "__reject__");
    assert.equal(await tab.run(() => [...document.querySelectorAll(".problem")].at(-1).textContent), "the mock rejects this request");
    await ask(tab, "__stream_error__");
    assert.match(await tab.run(() => [...document.querySelectorAll(".problem")].at(-1).textContent), /mid-stream/);
    await ask(tab, "after");
    const contents = bodies(proxy).at(-1).messages.map((message) => message.content);
    assert.ok(!contents.includes("__reject__"));
    assert.ok(contents.includes("partial"));
  },

  async "sends the settings, and only those that were set"({tab, proxy}) {
    await tab.run(() => document.getElementById("settings-button").click());
    await tab.run(() => {
      for (const [id, value] of [["temperature", "0.3"], ["max_tokens", "2"], ["top_k", "999"]]) {
        document.getElementById(id).value = value;
        document.getElementById(id).dispatchEvent(new Event("input", {bubbles: true}));
      }
      document.querySelector('#settings [value="done"]').click();
    });
    assert.equal(await tab.run(() => document.getElementById("settings").open), true, "999 is over the limit of top-k");
    await tab.run(() => {
      document.getElementById("top_k").value = "";
      document.getElementById("top_k").dispatchEvent(new Event("input", {bubbles: true}));
      document.querySelector('#settings [value="done"]').click();
      document.getElementById("effort").value = "none";
      document.getElementById("effort").dispatchEvent(new Event("change", {bubbles: true}));
    });
    assert.equal(await tab.run(() => document.getElementById("settings").open), false);
    await ask(tab, "__echo__ one two three");
    const {temperature, max_tokens: limit, top_k: topK, reasoning_effort: effort} = bodies(proxy).at(-1);
    assert.deepEqual({temperature, limit, topK, effort}, {temperature: 0.3, limit: 2, topK: undefined, effort: "none"});
    assert.match(await tab.run(() => [...document.querySelectorAll(".remark")].at(-1).textContent), /token limit/);
    await tab.run(() => document.getElementById("reset-button").click());
  },

  async "keeps the chats over a reload, and finds, renames and deletes them"({tab, proxy}) {
    const shown = () => document.getElementById("messages").innerText;
    const before = await tab.run(shown);
    await tab.open(`${proxy.origin}/`);
    await tab.until("the chat", () => document.querySelectorAll(".message").length > 2);
    assert.equal(await tab.run(shown), before);
    const titles = () => [...document.querySelectorAll(".chat-title")].map((element) => element.textContent);
    const count = (await tab.run(titles)).length;
    assert.ok(count >= 2);
    await tab.run(async () => {
      document.querySelector('.chat.open [aria-label="Rename"]').click();
      await new Promise((resolve) => { setTimeout(resolve); });
      const field = document.querySelector(".chat input");
      field.value = "<b>Named</b>";
      field.blur();
    });
    assert.ok((await tab.run(titles)).includes("<b>Named</b>"));
    await tab.run(() => {
      document.getElementById("search").value = "named";
      document.getElementById("search").dispatchEvent(new Event("input", {bubbles: true}));
    });
    assert.deepEqual(await tab.run(titles), ["<b>Named</b>"]);
    await tab.run(() => document.querySelector('.chat [aria-label="Delete"]').click());
    await tab.run(() => {
      document.getElementById("search").value = "";
      document.getElementById("search").dispatchEvent(new Event("input", {bubbles: true}));
    });
    assert.equal((await tab.run(titles)).length, count - 1);
  },

  async "stops when the page closes"({firefox, proxy}) {
    const tab = await firefox.openTab();
    await tab.open(`${proxy.origin}/`);
    const stops = () => proxy.sent("DELETE ").length;
    const before = stops();
    await ask(tab, "__wait_cancel__", false);
    await tab.until("the start", answerText);
    await tab.open("about:blank");
    await eventually("the DELETE", () => stops() > before);
    assert.equal(stops(), before + 1);
    await tab.close();
  },

  async "changes the theme of everything at once"({tab}) {
    const colours = () => Object.fromEntries(["body", "#new-button", "#chat-list", "#search", ".select select", "#send-button", "#theme-button", ".switch", "#composer"].map((name) => {
      const style = getComputedStyle(document.querySelector(name));
      return [name, `${style.backgroundColor} ${style.color} ${style.boxShadow}`];
    }));
    for (let turn = 0; turn < 2; turn++) {
      // In the next moment after the click, while a transition would be at its start.
      const at = await tab.run(`async () => { const colours = ${colours}; const before = colours(); document.getElementById("theme-button").click();
        await new Promise((resolve) => { setTimeout(resolve); }); return [before, colours()]; }`);
      await sleep(500);
      const after = await tab.run(colours);
      assert.deepEqual(at[1], after);
      assert.notDeepEqual(at[0], after);
    }
    await tab.run(() => localStorage.removeItem("gravel.theme"));
  },

  async "names those it is based on"({tab}) {
    await tab.run(() => document.getElementById("about-button").click());
    assert.match(await tab.run(() => document.getElementById("credit").innerText), /^Based on the web UI of Strata, MIT licence/);
    assert.match(await tab.run(async () => (await fetch(document.querySelector('#credit a[href^="web/"]').href)).text()), /Niko1221/);
    await tab.run(() => document.getElementById("about").close());
  },

  async "fits a phone and a narrow window"({tab}) {
    for (const width of [320, 390, 800]) {
      await tab.size(width, 700);
      const found = await tab.run(() => {
        const inside = (id) => {
          const box = document.getElementById(id).getBoundingClientRect();
          return box.left >= 0 && box.right <= innerWidth && box.bottom <= innerHeight && box.width > 0;
        };
        return {wide: document.documentElement.scrollWidth > innerWidth, all: ["send-button", "settings-button", "about-button", "input"].every(inside)};
      });
      assert.deepEqual(found, {wide: false, all: true}, `${width} px`);
    }
    await tab.run(() => document.getElementById("sidebar-button").click());
    assert.ok(await tab.run(() => document.getElementById("sidebar").getBoundingClientRect().width > 200));
    await tab.run(() => document.getElementById("scrim").click());
    await tab.size(1200, 900);
  },

  async "asks for the key and puts it only into a header"({firefox}) {
    const secret = "key-for-the-browser-test";
    const server = await startServer(secret);
    const proxy = await startProxy(server.port);
    const tab = await firefox.openTab();
    try {
      await tab.open(`${proxy.origin}/`);
      await tab.run(() => localStorage.setItem("gravel.tools", '{"date_time": false}'));
      await tab.open(`${proxy.origin}/`);
      await tab.until("the question for the key", () => document.getElementById("key-dialog").open);
      const enter = async (value) => tab.run((text) => {
        document.getElementById("key").value = text;
        document.querySelector("#key-form .primary").click();
      }, value);
      await enter("wrong");
      await tab.until("the wrong key", () => document.getElementById("key-dialog").open && /does not take/.test(document.getElementById("key-note").textContent));
      await enter(secret);
      await tab.until("the model", () => document.getElementById("status-text").textContent === "mock-qwen4");
      await ask(tab, "__echo__ with a key");
      assert.equal((await tab.run(answerText)).trim(), "with a key");
      const kept = await tab.run(() => [JSON.stringify(localStorage), sessionStorage.getItem("gravel.key"), location.href]);
      assert.deepEqual([kept[0].includes(secret), kept[1]], [false, secret]);
      const lines = proxy.requests.flatMap(({head, body}) => [...head.split("\r\n"), body]).filter((text) => text.includes(secret));
      assert.ok(lines.length >= 2);
      for (const line of lines) assert.equal(line.toLowerCase(), `authorization: bearer ${secret}`);
    } finally {
      await tab.close();
      proxy.stop();
      server.stop();
    }
  },

  async "keeps other websites out"({firefox, proxy}) {
    // Another port is another origin, as a website would be. This one answers with an empty page.
    const other = createServer((socket) => {
      socket.on("error", () => {});
      socket.once("data", () => socket.end("HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n<p>evil"));
    });
    await new Promise((resolve) => { other.listen(0, "127.0.0.1", resolve); });
    const tab = await firefox.openTab();
    try {
      await tab.open(`http://127.0.0.1:${other.address().port}/`);
      const before = proxy.requests.length;
      const results = await tab.run(async (origin) => {
        const body = JSON.stringify({model: "m", messages: [{role: "user", content: "from evil"}]});
        const out = [];
        // Without CORS a page may send this, and may not read the answer.
        out.push((await fetch(`${origin}/v1/chat/completions`, {method: "POST", mode: "no-cors", body})).type);
        out.push(await fetch(`${origin}/v1/models`).then(() => "read", (error) => error.name));
        const frame = document.createElement("iframe");
        frame.src = `${origin}/`;
        document.body.append(frame);
        await new Promise((resolve) => { setTimeout(resolve, 500); });
        let inner = "closed";
        try { inner = frame.contentDocument?.title ?? "closed"; } catch { /* another origin */ }
        return [...out, inner];
      }, proxy.origin);
      assert.deepEqual(results, ["opaque", "TypeError", "closed"]);
      const sent = proxy.requests.slice(before);
      const attack = sent.find(({body}) => body.includes("from evil"));
      assert.match(attack.head, /^origin: http:\/\/127/im);
      const metrics = await (await fetch(`${proxy.origin}/metrics`)).text();
      assert.match(metrics, /gravel_requests_total\{[^}]*unauthorized[^}]*\} 1\n/);
      // The frame got the page and refused to show it, so that its scripts were never asked for.
      assert.ok(sent.some(({head}) => head.startsWith("GET / ")));
      assert.ok(!sent.some(({head}) => head.startsWith("GET /web/")));
    } finally {
      await tab.close();
      other.close();
    }
  },
};

const server = await startServer("");
const proxy = await startProxy(server.port);
const firefox = await startFirefox();
let failures = 0;
try {
  const tab = await firefox.openTab();
  await tab.size(1200, 900);
  await tab.open(`${proxy.origin}/`);
  await tab.until("the model", () => document.getElementById("status-text").textContent === "mock-qwen4");
  // The mock would call a tool for every question. `tools.mjs` is about them.
  await tab.run(() => { document.getElementById("tool-date_time").click(); });
  for (const [name, check] of Object.entries(checks).filter(([name]) => name.includes(process.env.ONLY ?? ""))) {
    const before = firefox.logs.length;
    try {
      await check({tab, proxy, firefox});
      // Only the check that breaks the rules on purpose may make the browser complain about the page.
      const complaints = firefox.logs.slice(before).filter(({method, params}) => method === "log.entryAdded"
        && params.level === "error" && params.source.context === tab.context).map(({params}) => params.text);
      if (!name.startsWith("is protected")) assert.deepEqual(complaints, []);
      console.log(`ok      ${name}`);
    } catch (error) {
      failures++;
      console.log(`FAILED  ${name}\n${error.stack}`);
      if (pictures) await tab.screenshot(join(pictures, `failure-${failures}.png`)).catch(() => {});
    }
  }
} finally {
  await firefox.stop();
  proxy.stop();
  server.stop();
}
console.log(failures ? `${failures} failed` : "all passed");
process.exitCode = failures ? 1 : 0;
