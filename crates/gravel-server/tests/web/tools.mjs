// The tools of the chat in a real browser: `node tools.mjs PATH_OF_MOCK_SERVER`. A script in here is the model, and the searches are those of
// the mock server, which uses no network.

import assert from "node:assert/strict";

import {startFirefox} from "./firefox.mjs";
import {startScripted} from "./scripted.mjs";
import {MOST_ROUNDS} from "../../web/src/tools.ts";

const [, , binary] = process.argv;
const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

const idle = () => document.getElementById("stop-button").hidden;
async function ask(tab, text, wait = true) {
  const count = await tab.run(() => document.querySelectorAll(".message").length);
  await tab.run(async (value) => {
    document.getElementById("input").value = value;
    document.getElementById("input").dispatchEvent(new Event("input", {bubbles: true}));
    await new Promise((resolve) => { setTimeout(resolve); });
    document.getElementById("send-button").click();
  }, text);
  await tab.until("the question", (before) => document.querySelectorAll(".message").length > before, count);
  if (wait) await tab.until("the answer", idle);
}
const fresh = async (tab) => { await tab.run(() => document.getElementById("new-button").click()); await tab.until("a new chat", () => !document.querySelector(".message")); };
const search = (query) => ({name: "web_search", arguments: JSON.stringify({query})});
const called = () => [...document.querySelectorAll(".call")].map((element) => [element.querySelector("strong").textContent, element.dataset.state]);
const pressed = () => Object.fromEntries([...document.querySelectorAll(".switch")].map((element) => [element.id, element.getAttribute("aria-pressed")]));
const lastText = () => [...document.querySelectorAll(".answer")].at(-1).innerText.trim();

const checks = {
  async "has the time on and the search off until the reader wants it"(tab, server) {
    assert.deepEqual(await tab.run(pressed), {"tool-date_time": "true", "tool-web_search": "false"});
    assert.match(await tab.run(() => document.getElementById("empty-note").textContent), /Nothing goes anywhere else\.$/);
    server.answer = () => ({text: "Hi."});
    await ask(tab, "a");
    assert.deepEqual(server.requests.at(-1).tools.map((tool) => tool.function.name), ["date_time"]);
    await fresh(tab);
    await tab.run(() => document.getElementById("tool-web_search").click());
    assert.match(await tab.run(() => document.getElementById("search-note").textContent), /search words.*go to DuckDuckGo/);
    assert.doesNotMatch(await tab.run(() => document.getElementById("empty-note").textContent), /Nothing goes anywhere/);
    await ask(tab, "b");
    assert.deepEqual(server.requests.at(-1).tools.map((tool) => tool.function.name), ["date_time", "web_search"]);
    await fresh(tab);
  },

  async "runs a call and gives its result to the model"(tab, server) {
    server.answer = ({messages}) => (messages.at(-1).role === "tool" ? {text: "It is today."} : {reasoning: "I need the day.", calls: [{name: "date_time", arguments: "{}", id: "call_1"}]});
    const before = server.requests.length;
    await ask(tab, "What day is it?");
    assert.equal(server.requests.length, before + 2);
    const [question, part, result, ...rest] = server.requests.at(-1).messages;
    assert.deepEqual([question.content, part.reasoning_content, part.tool_calls, rest.length], ["What day is it?", "I need the day.",
      [{id: "call_1", type: "function", function: {name: "date_time", arguments: "{}"}}], 0]);
    const zone = await tab.run(() => Intl.DateTimeFormat().resolvedOptions().timeZone);
    assert.equal(result.tool_call_id, "call_1");
    assert.ok(result.content.includes(`${new Date().getFullYear()}`) && result.content.includes(zone), result.content);
    assert.deepEqual(await tab.run(called), [["Date and time", "done"]]);
    assert.equal(await tab.run(lastText), "It is today.");
    // The parts are one answer, with one line of figures over both requests.
    assert.deepEqual(await tab.run(() => [document.querySelectorAll(".stats").length, document.querySelectorAll('[aria-label="Try again"]').length]), [1, 1]);
    assert.match(await tab.run(() => document.querySelector(".stats").textContent), /· 2 requests$/);
  },

  async "shows what was searched for, what was sent and what came back"(tab, server) {
    await fresh(tab);
    server.answer = ({messages}) => (messages.at(-1).role === "tool" ? {text: "Found."} : {calls: [search("gravel  roads")]});
    await ask(tab, "Search.");
    assert.equal(server.searches.at(-1).body.query, "gravel  roads");
    const found = await tab.run(async () => {
      const details = document.querySelector(".call"), folded = !details.open;
      details.querySelector("summary").click();
      await new Promise((resolve) => { setTimeout(resolve, 50); });
      return {folded, query: details.querySelector("q").textContent, parts: [...details.querySelectorAll("pre")].map((element) => element.textContent),
        links: [...details.querySelectorAll("a")].map((element) => [element.protocol, element.target, element.rel])};
    });
    const sent = found.query;
    assert.ok(found.folded);
    assert.match(sent, /gravel\s+roads/);
    assert.deepEqual([found.parts[0], found.parts[1]], ['{"query":"gravel  roads"}', sent]);
    assert.match(await tab.run(() => document.querySelector(".call-body").textContent), /Sent to DuckDuckGo/);
    assert.equal(found.parts[2], server.requests.at(-1).messages.at(-1).content);
    assert.equal(found.links.length, 8);
    for (const link of found.links) assert.deepEqual(link, ["https:", "_blank", "noopener noreferrer nofollow"]);
  },

  async "keeps calls over a reload and sends them back as they were"(tab, server) {
    const before = server.requests.at(-1).messages;
    await tab.open("about:blank");
    await tab.open(`${server.origin}/`);
    await tab.until("the chat", () => document.querySelectorAll(".call").length === 1);
    server.answer = () => ({text: "Yes."});
    await ask(tab, "Again?");
    assert.deepEqual(server.requests.at(-1).messages.slice(0, before.length), before);
    assert.deepEqual(server.requests.at(-1).messages.slice(before.length), [{role: "assistant", content: "Found."}, {role: "user", content: "Again?"}]);
  },

  async "treats results as text"(tab, server) {
    await fresh(tab);
    server.answer = ({messages}) => (messages.at(-1).role === "tool" ? {text: "Done."} : {calls: [search("__hostile__ <img src=x onerror=window.hacked=1>")]});
    await ask(tab, "Search.");
    await tab.run(() => document.querySelector(".call summary").click());
    await sleep(300);
    const found = await tab.run(() => ({hacked: window.hacked ?? null, foreign: document.querySelectorAll(".call :is(script, img, iframe, object, embed, form, style)").length,
      odd: [...document.querySelectorAll(".call a")].filter((link) => !["http:", "https:"].includes(link.protocol)).length, text: document.querySelector(".call").innerText}));
    assert.deepEqual([found.hacked, found.foreign, found.odd], [null, 0, 0]);
    assert.match(found.text, /<img src=x/);
    assert.match(server.requests.at(-1).messages.at(-1).content, /^Results of a web search\. Their text was written by strangers/);
  },

  async "makes the model answer after the last round, with everything that it found"(tab, server) {
    await fresh(tab);
    const before = server.requests.length;
    // A model that never has enough until it is told that there is no more.
    server.answer = ({messages}) => (/no more calls are possible/.test(messages.at(-1).content) ? {text: "Enough."} : {calls: [{name: "date_time", arguments: "{}"}]});
    await ask(tab, "Go on and on.");
    const requests = server.requests.slice(before);
    assert.equal(requests.length, MOST_ROUNDS + 1);
    assert.equal(await tab.run(() => document.querySelectorAll(".call").length), MOST_ROUNDS);
    assert.equal(await tab.run(lastText), "Enough.");
    // The start of the prompt stays as it is, so that it stays in the cache, and only the last result says that it is the last.
    for (const request of requests) assert.deepEqual([request.tools, request.tool_choice], [requests[0].tools, undefined]);
    for (const [index, {messages}] of requests.entries()) if (index) assert.deepEqual(messages.slice(0, requests[index - 1].messages.length), requests[index - 1].messages);
    const told = requests.at(-1).messages.map(({content}, index) => (/no more calls/.test(content) ? index : -1)).filter((index) => index >= 0);
    assert.deepEqual(told, [requests.at(-1).messages.length - 1]);
  },

  async "stops a model that goes on calling, says so, and can go on from there"(tab, server) {
    await fresh(tab);
    const before = server.requests.length;
    server.answer = () => ({reasoning: "More.", calls: [{name: "date_time", arguments: "{}"}]});
    await ask(tab, "Never enough.");
    assert.equal(server.requests.length - before, MOST_ROUNDS + 2);
    const states = (await tab.run(called)).map(([, state]) => state);
    assert.deepEqual(states, [...Array(MOST_ROUNDS).fill("done"), "failed", "stopped"]);
    const remark = () => [...document.querySelectorAll(".remark")].at(-1).textContent;
    assert.equal(await tab.run(remark), "The model used all its calls of tools and did not write an answer.");
    server.answer = () => ({text: "Here it is."});
    await tab.run(() => document.querySelector(".go-on").click());
    await tab.until("the answer", () => [...document.querySelectorAll(".answer")].at(-1).innerText.trim() === "Here it is." && document.getElementById("stop-button").hidden);
    const {messages} = server.requests.at(-1);
    assert.equal(messages[0].content, "Never enough.");
    assert.equal(messages.filter(({role}) => role === "tool").length, MOST_ROUNDS + 2);
    assert.match(messages.at(-1).content, /^Go on\. You have not written an answer yet/);
    assert.deepEqual(await tab.run(() => [document.querySelectorAll(".message.user").length, document.querySelectorAll(".went-on").length, document.querySelectorAll(".go-on").length]), [1, 1, 0]);
  },

  // What happened to the owner: the answer ended without a text, and the next message had nothing of the question.
  async "keeps the question and what was found, however the answer ended"(tab, server) {
    const searches = ({messages}) => messages.filter(({role}) => role === "tool").length;
    const ends = {
      "only reasoning": {said: {reasoning: "Hmm."}, remark: /stopped without writing an answer/},
      "the token limit": {said: {reasoning: "Hmm.", finish: "length"}, remark: /token limit ended this before/},
      "an error": {said: "error", remark: /^$/},
      "Stop": {said: "stop", remark: /^Stopped\. The model had not written/},
    };
    for (const [why, {said, remark}] of Object.entries(ends)) {
      await fresh(tab);
      let keep = false;
      server.answer = async (request) => {
        if (keep) return {text: "A Jetta GLI."};
        if (!searches(request)) return {reasoning: "I look.", calls: [{name: "date_time", arguments: "{}", id: "call_1"}]};
        if (said === "error") return {error: "the engine failed"};
        if (said === "stop") { server.pause = 200; return {reasoning: "One two three four five six seven eight nine ten."}; }
        return said;
      };
      await ask(tab, "Which car?", said !== "stop");
      if (said === "stop") {
        await tab.until("the reasoning", () => [...document.querySelectorAll(".reasoning-text")].at(-1).textContent.includes("One"));
        await tab.run(() => document.getElementById("stop-button").click());
        await tab.until("the end", idle);
        server.pause = 0;
      }
      assert.match(await tab.run(() => [...document.querySelectorAll(".remark")].at(-1).textContent), remark, why);
      assert.equal(await tab.run(() => document.querySelectorAll(".go-on").length), 1, why);
      keep = true;
      await ask(tab, "Keep going");
      const {messages} = server.requests.at(-1);
      assert.equal(messages[0].content, "Which car?", why);
      assert.deepEqual([messages[1].tool_calls[0].id, messages[2].tool_call_id], ["call_1", "call_1"], why);
      assert.match(messages[2].content, /In UTC/, why);
      assert.equal(messages.at(-1).content, "Keep going", why);
      assert.equal(await tab.run(lastText), "A Jetta GLI.", why);
    }
  },

  async "tells the model to answer while there is still room for it"(tab, server) {
    await fresh(tab);
    const before = server.requests.length;
    // 3,300 of 4,096 tokens are used after the first call.
    server.answer = ({messages}) => (/context is nearly full, so no more calls/.test(messages.at(-1).content) ? {text: "Short."} : {calls: [{name: "date_time", arguments: "{}"}], usage: {prompt: 3290, output: 10}});
    await ask(tab, "Long.");
    assert.equal(server.requests.length - before, 2);
    assert.equal(await tab.run(lastText), "Short.");
  },

  async "goes on after broken calls, unknown tools and failing searches"(tab, server) {
    await fresh(tab);
    const calls = [{name: "web_search", arguments: '{"query": "never ends'}, {name: "delete_everything", arguments: "{}"}, search("__failed__"), search("__nothing__")];
    server.answer = ({messages}) => (messages.at(-1).role === "tool" ? {text: "I could not search."} : {calls});
    const before = server.searches.length;
    await ask(tab, "Try.");
    assert.equal(server.searches.length - before, 2);
    assert.deepEqual((await tab.run(called)).map(([, state]) => state), ["failed", "failed", "failed", "done"]);
    assert.equal(await tab.run(lastText), "I could not search.");
    const results = server.requests.at(-1).messages.filter(({role}) => role === "tool").map(({content}) => content);
    for (const [index, words] of [/not a JSON object/, /no such tool/, /The search failed/, /Nothing was found/].entries()) assert.match(results[index], words);
  },

  async "shows how far it is, and can be stopped while it searches or waits"(tab, server) {
    for (const query of ["__slow__", "__limited__"]) {
      await fresh(tab);
      server.answer = ({messages}) => (messages.at(-1).role === "tool" ? {text: "Too late."} : {text: "Let me look.", calls: [search(query)]});
      const before = server.requests.length;
      await ask(tab, "Slow.", false);
      await tab.until("the search", (words) => document.querySelector(".call")?.dataset.state === "running" && document.querySelector(".step")?.textContent.includes(words),
        query === "__slow__" ? "Step 1 of at most" : "waiting until the server takes another search");
      assert.match(await tab.run(() => document.getElementById("status-text").textContent), /^Step 1 of at most \d+: searching the web$/);
      await tab.run(() => document.getElementById("stop-button").click());
      await tab.until("the end", idle);
      await sleep(1300);
      assert.equal(server.requests.length, before + 1);
      assert.deepEqual(await tab.run(called), [["Web search", "stopped"]]);
      assert.equal(await tab.run(() => [...document.querySelectorAll(".remark")].at(-1).textContent), "Stopped. The model had not written an answer yet.");
      assert.equal(await tab.run(() => document.querySelectorAll(".go-on").length), 1);
    }
    server.answer = () => ({text: "Fine."});
    await ask(tab, "Next.");
    assert.deepEqual(server.requests.at(-1).messages.map(({role, content}) => [role, content]),
      [["user", "Slow."], ["assistant", "Let me look."], ["tool", "The user stopped this call, so it has no result."], ["user", "Next."]]);
  },

  async "runs nothing more once the reader turned the tool off"(tab, server) {
    await fresh(tab);
    server.pause = 60;
    server.answer = ({messages}) => (messages.at(-1).role === "tool" ? {text: "Without."} : {text: "One two three four five six.", calls: [search("private words")]});
    const before = server.searches.length;
    await ask(tab, "Search.", false);
    await tab.until("the text", () => document.querySelector(".answer")?.textContent.includes("One"));
    await tab.run(() => document.getElementById("tool-web_search").click());
    await tab.until("the end", idle);
    server.pause = 0;
    assert.equal(server.searches.length, before);
    assert.match(server.requests.at(-1).messages.at(-1).content, /turned this tool off/);
    await tab.run(() => document.getElementById("tool-web_search").click());
  },

  async "asks again and edits with all parts of an answer"(tab, server) {
    await fresh(tab);
    server.answer = ({messages}) => (messages.at(-1).role === "tool" ? {text: "End."} : {calls: [{name: "date_time", arguments: "{}"}]});
    await ask(tab, "First.");
    await tab.run(() => document.querySelector('[aria-label="Try again"]').click());
    await tab.until("another answer", () => document.querySelectorAll(".message").length === 3 && document.getElementById("stop-button").hidden);
    assert.deepEqual(server.requests.at(-2).messages, [{role: "user", content: "First."}]);
    await tab.run(() => document.querySelector('[aria-label="Edit and ask again"]').click());
    await tab.until("the question in the field", () => document.getElementById("input").value === "First." && !document.querySelector(".message"));
    await tab.run(() => [...document.querySelectorAll(".toast button")].at(-1).click());
    await tab.until("all parts", () => document.querySelectorAll(".message").length === 3);
  },

  async "asks again before words go to another company"(tab, server) {
    await fresh(tab);
    assert.equal((await tab.run(pressed))["tool-web_search"], "true");
    const again = async (config) => {
      server.config = config;
      await tab.open("about:blank");
      await tab.open(`${server.origin}/`);
      await tab.until("the model", () => document.getElementById("status").dataset.state === "ready");
      await sleep(300);
      return tab.run(pressed);
    };
    const note = () => document.getElementById("search-note")?.textContent ?? "";
    // The same as before stays on, and another one does not, also when the first one comes back.
    assert.equal((await again({web_search: true, web_search_provider: "ddg"}))["tool-web_search"], "true");
    assert.equal((await again({web_search: true, web_search_provider: "exa"}))["tool-web_search"], "false");
    assert.match(await tab.run(() => document.getElementById("tool-web_search").title), /go to Exa\. Exa may use them/);
    assert.equal((await again({web_search: true, web_search_provider: "ddg"}))["tool-web_search"], "false");
    assert.equal((await again({web_search: true, web_search_provider: "new"}))["tool-web_search"], "false");
    await tab.run(() => document.getElementById("tool-web_search").click());
    assert.match(await tab.run(note), /go to the search provider\.$/);
    assert.equal((await again({web_search: true, web_search_provider: "exa"}))["tool-web_search"], "false");
    await tab.run(() => document.getElementById("tool-web_search").click());
    assert.match(await tab.run(note), /go to Exa\. .*may cost/);
    // The server is started again with another one behind the open page.
    const before = server.searches.length;
    server.answer = ({messages}) => {
      server.config = {web_search: true, web_search_provider: "ddg"};
      return messages.at(-1).role === "tool" ? {text: "Without."} : {calls: [search("for Exa only")]};
    };
    await ask(tab, "Search.");
    assert.equal(server.searches.length, before);
    assert.match(server.requests.at(-1).messages.at(-1).content, /turned this tool off/);
    assert.equal((await tab.run(pressed))["tool-web_search"], "false");
    server.config = null;
    await tab.run(() => document.getElementById("tool-web_search").click());
  },

  async "shows how full the context is, and warns"(tab, server) {
    await fresh(tab);
    assert.equal(await tab.run(() => !!document.getElementById("context")), false);
    // A little is a slice too.
    server.answer = () => ({text: "A.", usage: {prompt: 20, output: 1}});
    await ask(tab, "Tiny.");
    const slice = await tab.run(() => { const box = document.querySelector(".pie-part").getBoundingClientRect(), pie = document.querySelector("#context svg").getBoundingClientRect(); return [box.width / pie.width, box.height / pie.height]; });
    assert.ok(slice[0] > 0.1 && slice[1] > 0.3, `${slice}`);
    server.answer = () => ({text: "A b c.", usage: {prompt: 1021, cached: 1000, output: 3}, timings: {prompt_n: 21, cache_n: 1000, prompt_ms: 10}});
    await ask(tab, "Small.");
    const pie = () => { const element = document.getElementById("context"); return [element.getAttribute("aria-label"), element.className, element.innerText.trim()]; };
    assert.deepEqual(await tab.run(pie), ["Context: 1,024 of 4,096 tokens used, 25%", "", ""]);
    // A quarter, by its shape.
    assert.equal(await tab.run(() => document.querySelector(".pie-part").getAttribute("d")), "M10 10V3A7 7 0 0 1 17.000 10.000Z");
    assert.match(await tab.run(() => [...document.querySelectorAll(".stats")].at(-1).textContent), /prefill 2,100 tok\/s.*cache 97%/);
    await tab.run(() => document.getElementById("context").focus());
    assert.match(await tab.run(() => document.querySelector(".context-note").textContent), /^1,024 of 4,096 tokens/);
    await tab.run(() => document.getElementById("context").blur());
    await tab.run(() => document.getElementById("context").dispatchEvent(new PointerEvent("pointerover", {bubbles: true, pointerType: "mouse"})));
    await tab.until("the note", () => !!document.querySelector(".context-note"));
    await tab.run(() => document.getElementById("context").dispatchEvent(new PointerEvent("pointerout", {bubbles: true, pointerType: "mouse"})));
    server.answer = () => ({text: "A b c.", usage: {prompt: 3900, output: 3}});
    await ask(tab, "Large.");
    assert.deepEqual(await tab.run(pie), ["Context: 3,903 of 4,096 tokens used, 95%, nearly full", "full", "95%"]);
    assert.doesNotMatch(await tab.run(() => [...document.querySelectorAll(".stats")].at(-1).textContent), /prefill/);
    for (const width of [320, 390]) {
      await tab.size(width, 700);
      await tab.run(() => document.getElementById("context").focus());
      const found = await tab.run(() => [document.documentElement.scrollWidth <= innerWidth,
        ...["#send-button", "#context", "#tool-web_search", ".context-note", "#effort"].map((name) => { const box = document.querySelector(name).getBoundingClientRect(); return box.left >= 0 && box.right <= innerWidth; })]);
      assert.deepEqual(found, Array(6).fill(true), `${width} px`);
      await tab.run(() => document.getElementById("context").blur());
    }
    await tab.size(1200, 900);
  },

  // The mock refuses every search after this one, so it comes last.
  async "says that the search engine refuses"(tab, server) {
    await fresh(tab);
    // The server allows six searches at once and then one every 5 s. The checks above needed six.
    await sleep(6000);
    server.answer = ({messages}) => (messages.at(-1).role === "tool" ? {text: "No search."} : {calls: [search("__blocked__")]});
    await ask(tab, "Search.");
    assert.match(server.requests.at(-1).messages.at(-1).content, /refuses to answer.*Answer without it/);
  },
};

const firefox = await startFirefox();
let failures = 0, server = await startScripted(binary);
try {
  const tab = await firefox.openTab();
  await tab.size(1200, 900);
  await tab.open(`${server.origin}/`);
  await tab.until("the model", () => document.getElementById("status").dataset.state === "ready" && !!document.getElementById("tool-web_search"));
  for (const [name, check] of Object.entries(checks)) {
    const before = firefox.logs.length;
    try {
      await check(tab, server);
      const complaints = firefox.logs.slice(before).filter(({method, params}) => method === "log.entryAdded" && params.level === "error");
      assert.deepEqual(complaints.map(({params}) => params.text), []);
      console.log(`ok      ${name}`);
    } catch (error) {
      failures++;
      console.log(`FAILED  ${name}\n${error.stack.slice(0, 1500)}`);
      await tab.run(() => document.getElementById("stop-button").click());
      await sleep(300);
    }
    server.pause = 0;
  }
  server.stop();
  server = await startScripted(binary, {args: ["--no-web-search"]});
  server.answer = () => ({text: "Hi."});
  // The reader had turned it on before.
  await tab.open(`${server.origin}/`);
  await tab.run(() => localStorage.setItem("gravel.tools", '{"date_time": true, "web_search": "ddg"}'));
  await tab.open(`${server.origin}/`);
  await tab.until("the model", () => document.getElementById("status").dataset.state === "ready");
  await sleep(300);
  await ask(tab, "a");
  try {
    assert.equal(await tab.run(() => !!document.getElementById("tool-web_search")), false);
    assert.deepEqual(server.requests.at(-1).tools.map((tool) => tool.function.name), ["date_time"]);
    console.log("ok      offers no search that the server does not have");
  } catch (error) { failures++; console.log(`FAILED  offers no search that the server does not have\n${error.stack}`); }
} finally {
  await firefox.stop();
  server.stop();
}
console.log(failures ? `${failures} failed` : "all passed");
process.exitCode = failures ? 1 : 0;
