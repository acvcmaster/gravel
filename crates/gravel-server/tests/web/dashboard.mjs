// The metrics view in a real browser against the mock server: `node dashboard.mjs PATH_OF_MOCK_SERVER [DIRECTORY_FOR_PICTURES]`.
//
// The page reaches the server through a proxy in this script, which can lead to another server, change /metrics and its history, and
// slow answers. While /metrics is changed, the history is missing, as from a server without one.

import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {mkdir} from "node:fs/promises";
import {createServer, request} from "node:http";
import {join} from "node:path";

import {lineOf, startFirefox} from "./firefox.mjs";

const [, , binary, pictures] = process.argv;
if (pictures) await mkdir(pictures, {recursive: true});
const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

const servers = [];
async function startServer(variables = {}) {
  const env = {...process.env, ...variables};
  if (!variables.GRAVEL_API_KEY) delete env.GRAVEL_API_KEY;
  const server = spawn(binary, ["0"], {stdio: ["ignore", "pipe", "inherit"], env});
  servers.push(server);
  const [, port] = await lineOf(server.stdout, /listening on .*:(\d+)/);
  return Number(port);
}

const proxy = {port: 0, reads: 0, histories: 0, metrics: null, history: null, slow: false};
const front = createServer((incoming, outgoing) => {
  if (incoming.url === "/metrics") {
    proxy.reads++;
    if (proxy.metrics === "down") { incoming.socket.destroy(); return; }
    if (proxy.metrics) { outgoing.end(proxy.metrics); return; }
  }
  if (incoming.url.startsWith("/metrics/history")) {
    proxy.histories++;
    if (proxy.metrics === "down") { incoming.socket.destroy(); return; }
    if (proxy.history) { outgoing.end(proxy.history); return; }
    if (proxy.metrics) { outgoing.writeHead(404).end(); return; }
  }
  const far = request({port: proxy.port, host: "127.0.0.1", path: incoming.url, method: incoming.method, headers: incoming.headers}, async (response) => {
    outgoing.writeHead(response.statusCode, response.headers);
    for await (const data of response) {
      const slow = proxy.slow && incoming.method === "POST", size = slow ? 1500 : data.length;
      for (let at = 0; at < data.length && !outgoing.destroyed; at += size) {
        outgoing.write(data.subarray(at, at + size));
        if (slow && proxy.slow) await sleep(25);
      }
    }
    outgoing.end();
  });
  far.on("error", () => outgoing.destroy());
  outgoing.on("close", () => far.destroy());
  incoming.pipe(far);
});
await new Promise((resolve) => { front.listen(0, "127.0.0.1", resolve); });
const origin = `http://127.0.0.1:${front.address().port}`;

// What the page shows, by the names that a reader sees.
const tile = (name) => [...document.querySelectorAll(".tile")].find((element) => element.firstChild.textContent.startsWith(name))
  ?.querySelector(".tile-value").textContent;
const chartIndex = (title) => [...document.querySelectorAll(".chart")].findIndex((element) => element.querySelector("strong").textContent === title);
const headings = () => [...document.querySelectorAll(".metrics-section:not([hidden]) h2")].map((element) => element.textContent);
const problem = () => { const element = document.querySelector("#metrics .problem"); return element.hidden ? "" : element.textContent; };
const SSD_TILES = ["Experts in RAM", "Read from the SSD", "Prefetched experts used"];
const SSD_CHARTS = ["Where experts came from", "Experts read from the SSD", "Bytes read from the SSD", "Prefetched experts used"];
const later = async (tab) => { const reads = proxy.reads; while (proxy.reads < reads + 2) await sleep(100); await tab.run(() => new Promise(requestAnimationFrame)); };

const checks = {
  async "shows both cards and figures that move"(tab) {
    await tab.open(`${origin}/#metrics`);
    await tab.until("the cards", () => document.querySelectorAll(".gpu").length === 2);
    assert.deepEqual(await tab.run(() => [...document.querySelectorAll(".gpu .card-title")].map((element) => element.textContent)),
      ["Card 0, main", "Card 1, second"]);
    assert.deepEqual(await tab.run(headings), ["Speed", "Cards", "Experts", "N-gram table", "Drafting", "Memory and requests"]);
    const seen = new Set();
    for (let i = 0; i < 5; i++) { await later(tab); seen.add(await tab.run(tile, "Power")); }
    assert.ok(seen.size >= 3, [...seen].join());
    for (const power of seen) assert.match(power, /^\d+ W$/);
    // The mock makes 100 tokens a second. The machine may be busy.
    const speed = parseFloat(await tab.run(tile, "Generating"));
    assert.ok(speed > 70 && speed < 130, `${speed}`);
    await tab.until("the energy", () => / kWh$/.test([...document.querySelectorAll(".tile-value")][2].textContent));
    assert.equal(await tab.run(tile, "First token"), "–");
    // The mock's main card uses half of its predicted experts, 1 to 3 of 4 in each step.
    await tab.until("the predicted experts", () => /^\d+(?:\.\d)?%$/.test([...document.querySelectorAll(".tile")]
      .find((element) => element.firstChild.textContent === "Predicted experts used")?.querySelector(".tile-value").textContent ?? ""));
    const used = parseFloat(await tab.run(tile, "Predicted experts used"));
    assert.ok(used >= 25 && used <= 75, `${used}`);
    assert.match(await tab.run(() => document.querySelector(".tile[title^='Experts that the main card']").innerText), /\d+ of \d+ predicted, in the time shown/);
    assert.ok(await tab.run(chartIndex, "Predicted experts used") >= 0);
    const index = await tab.run(chartIndex, "Power");
    assert.equal(await tab.run((at) => document.querySelectorAll(".chart")[at].querySelectorAll("path.line").length, index), 2);
    // All experts are in RAM, as by default, so nothing of the SSD is shown.
    for (const name of SSD_TILES) assert.equal(await tab.run(tile, name) ?? null, null, name);
    for (const title of SSD_CHARTS) assert.equal(await tab.run(chartIndex, title), -1, title);
    assert.doesNotMatch(await tab.run(() => document.getElementById("metrics").innerText), /RAM cache|Prefetch|Experts in RAM|came from/);
  },

  async "keeps the charts and the figures of the time shown over a reload"(tab) {
    // What the server kept is there with the first reading, and nothing is drawn twice.
    const figures = () => {
      const lines = [...document.querySelectorAll(".chart")].find((element) => element.querySelector("strong").textContent === "Power")
        .querySelectorAll("path.line");
      const note = (name) => [...document.querySelectorAll(".tile")].find((element) => element.firstChild.textContent.startsWith(name))
        .querySelectorAll(".note")[1].textContent;
      return {points: [...lines].map((line) => line.getAttribute("d").split(/[ML]/).length - 1), energy: note("Energy used"), predicted: note("Predicted experts used"),
        breaks: [...lines].map((line) => line.getAttribute("d").split("M").length - 1)};
    };
    const seconds = (text) => Number(/In (\d+) s of the time shown/.exec(text)?.[1] ?? NaN);
    const copies = (text) => Number(/of (\d+) predicted/.exec(text)?.[1] ?? NaN);
    await sleep(3000);
    const before = await tab.run(figures);
    assert.ok(seconds(before.energy) >= 10, before.energy);
    const histories = proxy.histories;
    await tab.open("about:blank");
    await tab.open(`${origin}/#metrics`);
    await tab.until("the first reading", () => document.querySelectorAll(".gpu").length === 2);
    const after = await tab.run(figures);
    assert.equal(proxy.histories, histories + 1);
    // Still one line for each card, longer than before because time went on, at most with the 2 s that a reading may wait.
    assert.deepEqual(after.breaks, [1, 1]);
    after.points.forEach((count, i) => assert.ok(count >= before.points[i], `${count} points after, ${before.points[i]} before`));
    assert.ok(seconds(after.energy) >= seconds(before.energy), `${after.energy}, before ${before.energy}`);
    assert.ok(copies(after.predicted) >= copies(before.predicted), `${after.predicted}, before ${before.predicted}`);
    // The mock makes 100 tokens a second, in steps of 50 every half second, so only a rate over about a second reads 100: that of the
    // next reading. The page's own test checks the rate of the first one.
    await later(tab);
    const speed = parseFloat(await tab.run(tile, "Generating"));
    assert.ok(speed > 70 && speed < 130, `${speed}`);
  },

  async "reads values by mouse, touch and keyboard"(tab) {
    const index = await tab.run(chartIndex, "Power");
    const readout = (at) => { const element = document.querySelectorAll(".chart")[at].querySelector(".readout"); return element ? element.innerText : ""; };
    const point = (at, type, pointerType) => {
      const plot = document.querySelectorAll(".chart")[at].querySelector(".plot"), box = plot.getBoundingClientRect();
      plot.dispatchEvent(new PointerEvent(type, {clientX: box.right - 14, clientY: box.top + 40, pointerType, bubbles: true}));
    };
    await tab.run(point, index, "pointermove", "mouse");
    assert.match(await tab.run(readout, index), /\d\d:\d\d:\d\d\s+\d+ W\s+Card 0, main\s+\d+ W\s+Card 1, second/);
    await tab.run(point, index, "pointerout", "mouse");
    assert.equal(await tab.run(readout, index), "");
    await tab.run(point, index, "pointerdown", "touch");
    await tab.run(point, index, "pointerout", "touch");
    assert.match(await tab.run(readout, index), /Card 0/);
    await tab.run((at) => { const plot = document.querySelectorAll(".chart")[at].querySelector(".plot"); plot.focus(); plot.blur(); plot.focus(); }, index);
    await tab.press("\uE012");
    const last = await tab.run(readout, index);
    await tab.press("\uE012");
    assert.notEqual(last, "");
    assert.notEqual(await tab.run(readout, index), last);
    await tab.press("\uE00C");
    assert.equal(await tab.run(readout, index), "");
    await tab.run(() => { document.querySelector(".numbers").open = true; });
    await later(tab);
    assert.match(await tab.run(() => document.querySelector(".numbers tbody").innerText), /Power, Card 1, second\s+\d+ W\s+\d+ W\s+\d+ W\s+\d+ W/);
  },

  async "has an address, and an answer goes on behind it"(tab) {
    await tab.run(() => document.getElementById("view-button").click());
    await tab.until("the chat", () => !document.getElementById("chat").hidden && document.getElementById("status").dataset.state === "ready");
    await tab.run(() => document.getElementById("tool-date_time").click());
    const words = Array.from({length: 1500}, (_, i) => `secret${i}`).join(" ");
    proxy.slow = true;
    await tab.run(async (text) => {
      document.getElementById("input").value = `__echo__ ${text}`;
      document.getElementById("input").dispatchEvent(new Event("input", {bubbles: true}));
      await new Promise((resolve) => { setTimeout(resolve); });
      document.getElementById("send-button").click();
    }, words);
    await tab.until("the start", () => document.querySelector(".answer")?.textContent.includes("secret1"));
    const length = () => document.querySelector(".answer").textContent.length;
    const before = await tab.run(length);
    await tab.run(() => document.getElementById("view-button").click());
    await tab.until("the view", () => location.hash === "#metrics" && !document.getElementById("metrics").hidden && document.getElementById("chat").hidden);
    await sleep(1500);
    assert.equal(await tab.run(() => document.getElementById("stop-button").hidden), false, "too fast to see anything");
    assert.ok(await tab.run(length) > before, "the answer stopped");
    assert.doesNotMatch(await tab.run(() => document.getElementById("metrics").innerText), /secret/);
    proxy.slow = false;
    await tab.until("the first token", () => / (?:ms|s|µs)$/.test([...document.querySelectorAll(".tile")]
      .find((element) => element.firstChild.textContent === "First token").querySelector(".tile-value").textContent));
    await tab.run(() => history.back());
    await tab.until("the chat", () => !document.getElementById("chat").hidden && document.getElementById("stop-button").hidden);
    assert.equal((await tab.run(() => document.querySelector(".answer").textContent)).trim(), words);
    const away = () => { const area = document.getElementById("scroll"); return area.scrollHeight - area.scrollTop - area.clientHeight; };
    assert.ok(await tab.run(away) <= 2, "the end is not in view");
    // A reader who scrolled up comes back to the same place.
    await tab.wheel(600, 400, -300);
    await sleep(600);
    const top = await tab.run(() => document.getElementById("scroll").scrollTop);
    assert.ok(await tab.run(away) > 50);
    for (const hash of ["metrics", "chat"]) { await tab.run((next) => { location.hash = next; }, hash); await sleep(400); }
    assert.ok(Math.abs(await tab.run(() => document.getElementById("scroll").scrollTop) - top) < 2);
  },

  async "asks only while it can be seen"(tab) {
    await sleep(300);
    const quiet = async (what) => { const reads = proxy.reads; await sleep(4500); assert.equal(proxy.reads, reads, what); };
    await quiet("with the chat open");
    await tab.run(() => { location.hash = "metrics"; });
    const reads = proxy.reads;
    await sleep(5000);
    // Once a second at first.
    assert.ok(proxy.reads >= reads + 4 && proxy.reads <= reads + 7, `${proxy.reads - reads} reads in 5 s`);
    const hide = (hidden) => { Object.defineProperty(document, "hidden", {value: hidden, configurable: true}); document.dispatchEvent(new Event("visibilitychange")); };
    await tab.run(hide, true);
    await sleep(300);
    await quiet("with the tab hidden");
    await tab.run(hide, false);
    await later(tab);
  },

  async "asks as often as the reader chose, and keeps the choice"(tab) {
    const choose = (seconds) => {
      const select = document.querySelector('#metrics select[aria-label="How often to update"]');
      select.value = String(seconds);
      select.dispatchEvent(new Event("change", {bubbles: true}));
    };
    const chosen = () => document.querySelector('#metrics select[aria-label="How often to update"]')?.value;
    await tab.run(choose, 0.25);
    await sleep(300);
    let reads = proxy.reads;
    await sleep(3000);
    assert.ok(proxy.reads >= reads + 8 && proxy.reads <= reads + 13, `${proxy.reads - reads} reads in 3 s, every 250 ms`);
    await tab.run(choose, 5);
    await tab.open("about:blank");
    await tab.open(`${origin}/#metrics`);
    await tab.until("the kept choice", () => document.querySelector('#metrics select[aria-label="How often to update"]')?.value === "5");
    await sleep(500);
    reads = proxy.reads;
    await sleep(6000);
    assert.ok(proxy.reads >= reads + 1 && proxy.reads <= reads + 2, `${proxy.reads - reads} reads in 6 s, every 5 s`);
    await tab.run(choose, 1);
    assert.equal(await tab.run(chosen), "1");
  },

  async "has no jump over a restart of the server, and says when it is gone"(tab) {
    proxy.metrics = "down";
    await tab.until("the problem", () => !document.querySelector("#metrics .problem").hidden);
    assert.match(await tab.run(problem), /cannot be reached/);
    const port = proxy.port;
    proxy.port = await startServer({GRAVEL_MOCK_LOAD: "1"});
    proxy.metrics = null;
    await later(tab);
    await later(tab);
    assert.equal(await tab.run(problem), "");
    assert.equal(await tab.run(() => document.querySelectorAll(".gpu").length), 1);
    assert.ok(!(await tab.run(headings)).includes("Drafting"), "one card has no drafts in the mock");
    // Nor prediction.
    assert.equal(await tab.run(tile, "Predicted experts used"), "Off");
    assert.equal(await tab.run(chartIndex, "Predicted experts used"), -1);
    const speed = parseFloat(await tab.run(tile, "Generating"));
    assert.ok(speed > 70 && speed < 130, `${speed}`);
    const index = await tab.run(chartIndex, "Generated tokens per second");
    const path = await tab.run((at) => document.querySelectorAll(".chart")[at].querySelector("path.line").getAttribute("d"), index);
    assert.ok(path.split("M").length >= 3, "the line is not broken");
    // The table is closed again after the reload of an earlier check.
    await tab.run(() => { document.querySelector(".numbers").open = true; });
    await tab.until("the table", () => document.querySelectorAll(".numbers tbody tr").length > 0);
    const low = await tab.run(() => [...document.querySelectorAll(".numbers tbody tr")][0].innerText);
    assert.doesNotMatch(low, /-\d/);
    proxy.port = port;
  },

  async "shows the experts on the SSD, also after a reload"(tab) {
    proxy.port = await startServer({GRAVEL_MOCK_LOAD: "1", GRAVEL_MOCK_SSD: "1"});
    await tab.open("about:blank");
    await tab.open(`${origin}/#metrics`);
    // The mock keeps 2,421 of 10,240 experts in RAM, and reads 50 experts of 1.77 MB a second from the SSD.
    await tab.until("the experts in RAM", () => [...document.querySelectorAll(".tile")].some((element) => element.firstChild.textContent === "Experts in RAM"));
    assert.equal(await tab.run(tile, "Experts in RAM"), "24%");
    assert.match(await tab.run(() => document.querySelector(".tile[title^='The RAM keeps']").innerText), /2,421 of 10,240, the rest on the SSD/);
    await tab.until("the reads", () => / MB\/s$/.test([...document.querySelectorAll(".tile")]
      .find((element) => element.firstChild.textContent === "Read from the SSD").querySelector(".tile-value").textContent));
    const speed = parseFloat(await tab.run(tile, "Read from the SSD"));
    assert.ok(speed > 60 && speed < 120, `${speed} MB/s`);
    // Two to four of each four prefetched experts are used.
    await tab.until("the prefetches", () => /^\d+(?:\.\d)?%$/.test([...document.querySelectorAll(".tile")]
      .find((element) => element.firstChild.textContent === "Prefetched experts used")?.querySelector(".tile-value").textContent ?? ""));
    const used = parseFloat(await tab.run(tile, "Prefetched experts used"));
    assert.ok(used >= 60 && used <= 90, `${used}`);
    for (const title of SSD_CHARTS) assert.ok(await tab.run(chartIndex, title) >= 0, title);
    const from = await tab.run(chartIndex, "Where experts came from");
    await tab.until("three lines of where experts came from", (at) => document.querySelectorAll(".chart")[at].querySelectorAll("path.line").length === 3, from);
    assert.match(await tab.run(() => document.getElementById("metrics").innerText), /Found in the RAM cache\s+75%/);
    // The CPU runs 1 of 8 experts, and a quarter of the cache's lookups miss: 3.1% of them come from the SSD.
    await tab.run(() => { document.querySelector(".numbers").open = true; });
    await tab.until("the table", () => /Where experts came from, SSD/.test(document.querySelector(".numbers tbody")?.innerText ?? ""));
    const row = await tab.run(() => [...document.querySelectorAll(".numbers tbody tr")].find((element) => /came from, SSD/.test(element.innerText)).innerText);
    const ssd = Number(/came from, SSD\s+([\d.]+)%/.exec(row)?.[1] ?? NaN);
    assert.ok(ssd >= 2.5 && ssd <= 3.8, row);
    // The server's history has the reads, so that the line is there with the first reading after a reload, before the view has
    // 4 s of its own.
    await sleep(2000);
    await tab.open("about:blank");
    await tab.open(`${origin}/#metrics`);
    await tab.until("the first reading", () => document.querySelectorAll(".chart").length > 0);
    const points = await tab.run((title) => {
      const chart = [...document.querySelectorAll(".chart")].find((element) => element.querySelector("strong").textContent === title);
      return chart?.querySelector("path.line")?.getAttribute("d").split(/[ML]/).length - 1 || 0;
    }, "Experts read from the SSD");
    assert.ok(points >= 2, `${points} points`);
  },

  async "shows what is missing as missing"(tab) {
    const port = proxy.port;
    proxy.metrics = "# TYPE gravel_requests_in_flight gauge\ngravel_requests_in_flight 0\n";
    await tab.open("about:blank");
    await tab.open(`${origin}/#metrics`);
    await later(tab);
    await later(tab);
    assert.deepEqual(await tab.run(() => [...document.querySelectorAll(".tile-value")].map((element) => element.textContent)), ["–", "–", "–", "–", "0", "–"]);
    assert.deepEqual(await tab.run(headings), ["Speed", "Memory and requests"]);
    proxy.metrics = null;
    proxy.port = port;
  },

  async "stays a page with hostile metrics"(tab) {
    const evil = "<img src=x onerror='window.hacked=1'>";
    const lines = [`gravel_gpu_power_watts{gpu="${evil}"} 1e19`, `gravel_gpu_power_limit_watts{gpu="${evil}"} 1e-300`, 'gravel_gpu_power_watts{gpu="1"} -5',
      "gravel_requests_in_flight 1e308", `gravel_gpu_temperature_celsius{gpu="${evil}"} 1e308`, "gravel_slots_total -1", `gravel_tier_allocation_experts{tier="main"} 1e308`, `gravel_expert_hits_total{tier="main"} 1e308`];
    proxy.metrics = `${lines.join("\n")}\n`;
    await later(tab);
    await later(tab);
    const state = () => ({hacked: window.hacked ?? null, images: document.querySelectorAll("#metrics img").length, text: document.getElementById("metrics").innerText});
    const found = await tab.run(state);
    assert.deepEqual([found.hacked, found.images], [null, 0]);
    assert.match(found.text, /Card <img/);
    assert.equal(await tab.run(problem), "");
    proxy.metrics = `gravel_a 1\n${"gravel_b 1\n".repeat(400000)}`;
    await tab.until("the refusal", () => /too long/.test(document.querySelector("#metrics .problem").textContent));
    proxy.metrics = "<html>not Gravel</html>";
    await tab.until("the other refusal", () => /no metrics of Gravel/.test(document.querySelector("#metrics .problem").textContent));
    proxy.metrics = null;
    // A history that is wrong in every way leaves out what it cannot read, and the view goes on with the server.
    const series = [`gravel_gpu_power_watts{gpu="${evil}"}`, "gravel_decode_tokens_total", 5, "<b>", 'gravel_x{a="b"'];
    proxy.history = JSON.stringify({start: 1, now: 1e300, series, counters: ["gravel_decode_tokens_total", {}],
      samples: [[1, 1e19, 1e308, "x"], [0, 1, 1], [2, null, -1], "row", [1e300, 5, 5]]});
    for (const history of [proxy.history, "<html>", "[]", "{\"samples\": 5}"]) {
      proxy.history = history;
      await tab.open("about:blank");
      await tab.open(`${origin}/#metrics`);
      await tab.until("the cards", () => document.querySelectorAll(".gpu").length === 2);
      assert.deepEqual((await tab.run(state)).hacked, null);
      assert.equal(await tab.run(problem), "");
    }
    proxy.history = null;
    await tab.open("about:blank");
    await tab.open(`${origin}/#metrics`);
  },

  async "fits a phone and a narrow window"(tab) {
    await tab.until("the cards", () => document.querySelectorAll(".gpu").length === 2);
    for (const width of [320, 390, 800, 1200]) {
      await tab.size(width, 800);
      await later(tab);
      const found = await tab.run(() => ({
        wide: [document.documentElement, document.getElementById("metrics")].some((element) => element.scrollWidth > innerWidth),
        outside: [...document.querySelectorAll(".card, .plot, #view-button, #about-button")].filter((element) => element.getBoundingClientRect().right > innerWidth).length,
        cut: [...document.querySelectorAll(".plot text")].filter((element) => {
          const box = element.getBoundingClientRect(), plot = element.ownerSVGElement.getBoundingClientRect();
          return box.left < plot.left - 1 || box.right > plot.right + 1;
        }).map((element) => element.textContent),
      }));
      assert.deepEqual(found, {wide: false, outside: 0, cut: []}, `${width} px`);
    }
  },

  async "needs no key"(tab) {
    const port = proxy.port;
    proxy.port = await startServer({GRAVEL_MOCK_LOAD: "1", GRAVEL_API_KEY: "key-for-the-test"});
    await tab.open("about:blank");
    await tab.open(`${origin}/#metrics`);
    await tab.until("the card", () => document.querySelectorAll(".gpu").length === 1);
    assert.equal(await tab.run(() => document.getElementById("key-dialog").open), false);
    await tab.run(() => { location.hash = "chat"; });
    await tab.until("the question for the key", () => document.getElementById("key-dialog").open);
    proxy.port = port;
  },
};

const main = await startServer({GRAVEL_MOCK_LOAD: "2"});
proxy.port = main;
const firefox = await startFirefox();
let failures = 0;
try {
  const tab = await firefox.openTab();
  await tab.size(1200, 900);
  for (const [name, check] of Object.entries(checks)) {
    const before = firefox.logs.length;
    try {
      await check(tab);
      const complaints = firefox.logs.slice(before).filter(({method, params}) => method === "log.entryAdded" && params.level === "error");
      assert.deepEqual(complaints.map(({params}) => params.text), []);
      console.log(`ok      ${name}`);
    } catch (error) {
      failures++;
      console.log(`FAILED  ${name}\n${error.stack.slice(0, 1500)}`);
      if (pictures) await tab.screenshot(join(pictures, `failure-${failures}.png`)).catch(() => {});
    }
    Object.assign(proxy, {metrics: null, history: null, slow: false, port: main});
  }
} finally {
  await firefox.stop();
  front.closeAllConnections();
  front.close();
  for (const server of servers) server.kill();
}
console.log(failures ? `${failures} failed` : "all passed");
process.exitCode = failures ? 1 : 0;
