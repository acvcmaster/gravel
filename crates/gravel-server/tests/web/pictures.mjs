// Pictures of the page with a made-up conversation, for people to look at: `node pictures.mjs PATH_OF_MOCK_SERVER DIRECTORY`.
// The model's answers are in this file and the search results are those of the mock. Nothing of it was generated or measured.

import {mkdir} from "node:fs/promises";
import {join} from "node:path";

import {startFirefox} from "./firefox.mjs";
import {startScripted} from "./scripted.mjs";

const [, , binary, directory] = process.argv;
await mkdir(directory, {recursive: true});

const RUST = `Walk over the string once and keep the longest word that was seen so far:

\`\`\`rust
/// The longest word of a text, or \`None\` without any.
fn longest_word(text: &str) -> Option<&str> {
    text.split_whitespace()
        .max_by_key(|word| word.chars().count())
}

#[test]
fn counts_characters_and_not_bytes() {
    assert_eq!(longest_word("an ünüsual word"), Some("ünüsual"));
    assert_eq!(longest_word(""), None);
}
\`\`\`

Two things to know:

1. **\`chars().count()\`** counts characters. \`len()\` would count bytes, so that \`é\` would weigh as much as two letters.
2. With words of the same length, \`max_by_key\` returns the **last** one.

| Text | Result |
|---|---|
| \`"a bb cc"\` | \`Some("cc")\` |
| \`"one"\` | \`Some("one")\` |
| \`"  "\` | \`None\` |

### How long it takes

Every character is read a constant number of times, so for a text of $n$ bytes it is $O(n)$, and it needs no memory beyond the result:

$$T(n) = c_1 n + c_2 \\sum_{w} |w| \\le (c_1 + c_2)\\, n$$`;

const used = {prompt: 61, cached: 0, output: 412, reasoning: 58};
const ANSWERS = [
  {reasoning: "The user wants a Rust function with a test. Split on white space, compare by the number of characters and not bytes. An empty text gives None.",
    text: RUST, usage: used, timings: {prompt_n: 61, cache_n: 0, prompt_ms: 47}},
  {reasoning: "This depends on a recent release, so I should search.", calls: [{name: "web_search", arguments: "{\"query\": \"Rust latest stable release notes\", \"max_results\": 5}"}],
    usage: {prompt: 498, cached: 466, output: 41, reasoning: 12}, timings: {prompt_n: 32, cache_n: 466, prompt_ms: 21}},
  {text: "The function works with **every stable version since 1.0**: \`split_whitespace\` and \`max_by_key\` have been there for a long time. I looked at the release notes and found "
    + "nothing about them in the latest one.", usage: {prompt: 902, cached: 538, output: 47}, timings: {prompt_n: 364, cache_n: 538, prompt_ms: 139}},
];
const LIST = [["Wie koche ich Risotto?", 0], ["Explain the borrow checker with an example", 0], ["Regex for ISO dates", 1], ["Compare B-trees and LSM trees", 1], ["Plan for a weekend in Lisbon", 3],
  ["Why is the sky blue?", 5], ["Shell script to rename photos by date", 12]];

const server = await startScripted(binary, {env: {GRAVEL_MOCK_LOAD: "2"}});
server.model = {id: "qwen4-35b-a3b", context_length: 32768};
let said = 0;
server.answer = () => ANSWERS[said++ % ANSWERS.length];
const firefox = await startFirefox();
const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });
try {
  const tab = await firefox.openTab();
  await tab.size(1280, 860);
  await tab.open(`${server.origin}/`);
  await tab.until("the model", () => document.getElementById("status").dataset.state === "ready");
  await tab.run(async (list) => {
    const open = indexedDB.open("gravel", 1);
    await new Promise((resolve) => { open.onsuccess = resolve; });
    const chats = open.result.transaction("chats", "readwrite").objectStore("chats");
    for (const [index, [text, days]] of list.entries()) {
      const time = Date.now() - days * 86400000 - index * 60000 - 600000;
      chats.put({id: `c${index}`, title: "", time, messages: [{role: "user", text, time}, {role: "assistant", text: "…", reasoning: "", time}]});
    }
    await new Promise((resolve) => { chats.transaction.oncomplete = resolve; });
  }, LIST);
  const shoot = async (name) => { await sleep(450); await tab.screenshot(join(directory, `${name}.png`)); };
  const both = async (name, sizes = [["desktop", 1280, 860], ["phone", 390, 844]]) => {
    for (const [kind, width, height] of sizes) {
      await tab.size(width, height);
      await shoot(`${name}-${kind}`);
    }
    await tab.size(1280, 860);
  };
  const ask = async (text, done = true) => {
    const parts = await tab.run(() => document.querySelectorAll(".message").length);
    await tab.run(async (value) => {
      document.getElementById("input").value = value;
      document.getElementById("input").dispatchEvent(new Event("input", {bubbles: true}));
      await new Promise((resolve) => { setTimeout(resolve); });
      document.getElementById("send-button").click();
    }, text);
    await tab.until("the question", (before) => document.querySelectorAll(".message").length > before, parts);
    if (done) await tab.until("the end", () => document.getElementById("stop-button").hidden);
  };
  const end = () => { const area = document.getElementById("scroll"); area.scrollTop = area.scrollHeight; };
  const top = () => { document.getElementById("scroll").scrollTop = 0; };
  for (const theme of ["light", "dark"]) {
    said = 0;
    await tab.run((value) => { localStorage.setItem("gravel.theme", JSON.stringify(value)); localStorage.setItem("gravel.tools", "{}"); localStorage.setItem("gravel.chat", '""'); }, theme);
    // Without a search, as a server is by default.
    server.config = {web_search: false};
    await tab.open("about:blank");
    await tab.open(`${server.origin}/`);
    await tab.until("the model", () => document.getElementById("status").dataset.state === "ready");
    await both(`${theme}-empty`);
    server.config = null;
    await tab.open("about:blank");
    await tab.open(`${server.origin}/`);
    await tab.until("the search", () => !!document.getElementById("tool-web_search"));
    server.pause = 12;
    await ask("Write a Rust function that finds the longest word in a text, with a test.", false);
    await tab.until("the reasoning", () => document.querySelector(".reasoning-text").textContent.length > 60);
    await tab.screenshot(join(directory, `${theme}-reasoning-desktop.png`));
    server.pause = 0;
    await tab.until("the end", () => document.getElementById("stop-button").hidden);
    await tab.run(top);
    await both(`${theme}-chat-start`);
    await tab.run(end);
    await both(`${theme}-chat-end`);
    await tab.run(() => document.getElementById("tool-web_search").click());
    await ask("Does it also work with the latest Rust release?");
    await tab.run(() => { document.querySelector(".call summary").click(); document.querySelector(".call").scrollIntoView(); });
    await both(`${theme}-search`);
    await tab.run(() => document.querySelector(".call summary").click());
    await tab.run(end);
    await tab.run(() => document.getElementById("context").focus());
    await both(`${theme}-search-end`);
    await tab.run(() => document.getElementById("context").blur());
    for (const name of ["settings", "about"]) {
      await tab.run((id) => document.getElementById(`${id}-button`).click(), name);
      await both(`${theme}-${name}`);
      await tab.run((id) => document.getElementById(id).close(), name);
    }
    await tab.size(390, 844);
    await tab.run(() => document.getElementById("sidebar-button").click());
    await shoot(`${theme}-chats-phone`);
    await tab.run(() => document.getElementById("scrim").click());
    await tab.size(1280, 860);
    await tab.run(() => { location.hash = "metrics"; });
    await sleep(45000);
    await both(`${theme}-metrics`, [["desktop", 1280, 1500], ["phone", 390, 1500]]);
    await tab.run(() => { location.hash = "chat"; });
  }
} finally {
  await firefox.stop();
  server.stop();
}
