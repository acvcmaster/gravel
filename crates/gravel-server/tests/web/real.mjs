// The web page with the real engine: `node real.mjs PATH_OF_GRAVEL PACK [DIRECTORY_FOR_PICTURES [GPUS]]`.
//
// GPUS is 0 without it. With 0,1 only the metrics view is looked at, because the chat does not depend on the cards. It uses about 19 GB of RAM.
// Answers are sampled, so it checks structure and figures and no whole texts. The power that the page shows is compared with nvidia-smi.

import assert from "node:assert/strict";
import {execFile, spawn} from "node:child_process";
import {mkdir} from "node:fs/promises";
import {createInterface} from "node:readline";
import {join} from "node:path";

import {startFirefox} from "./firefox.mjs";

const [, , gravel, pack, pictures, gpus = "0"] = process.argv;
if (pictures) await mkdir(pictures, {recursive: true});

const env = {...process.env};
delete env.GRAVEL_API_KEY;
const server = spawn(gravel, ["serve", "--pack", pack, "--gpu", gpus, "--dense", "int8", "--listen", "127.0.0.1:0"], {stdio: ["ignore", "ignore", "pipe"], env});
const ended = new Promise((resolve) => { server.on("exit", resolve); });
let firefox = null;
try {
  const url = await new Promise((resolve, reject) => {
    server.on("exit", (code) => reject(new Error(`gravel ended with ${code}`)));
    createInterface({input: server.stderr}).on("line", (line) => {
      console.log(`  ${line}`);
      const m = /the web page is at (http:\S+)/.exec(line.replace(/\x1b\[\d*m/g, ""));
      if (m) resolve(m[1]);
    });
  });

  firefox = await startFirefox();
  const tab = await firefox.openTab();
  await tab.size(1200, 900);
  await tab.open(url);
  await tab.until("the model", () => document.getElementById("status").dataset.state === "ready");
  const idle = () => document.getElementById("stop-button").hidden;
  const ask = async (text) => {
    await tab.run(async (value) => {
      document.getElementById("input").value = value;
      document.getElementById("input").dispatchEvent(new Event("input", {bubbles: true}));
      await new Promise((resolve) => { setTimeout(resolve); });
      document.getElementById("send-button").click();
    }, text);
  };
  // Waits longer than `until`, for what the engine has to do first.
  const wait = async (what, code) => {
    for (let i = 0; !(await tab.run(code)); i++) {
      assert.ok(i < 1200, `${what}: not within 2 minutes`);
      await new Promise((resolve) => { setTimeout(resolve, 100); });
    }
  };
  const finish = async () => {
    for (let i = 0; !(await tab.run(idle)); i++) {
      assert.ok(i < 1200, "no end within 2 minutes");
      await new Promise((resolve) => { setTimeout(resolve, 100); });
    }
    return tab.run(() => {
      const message = [...document.querySelectorAll(".message.assistant")].at(-1);
      const part = (name) => message.querySelector(name).textContent;
      return {answer: part(".answer"), stats: part(".stats"), problem: part(".problem"), remark: part(".remark"),
        thought: !message.querySelector(".reasoning").hidden};
    });
  };
  const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

  // Generates for some time without the page, as another client would.
  const work = async (seconds) => {
    const until = performance.now() + seconds * 1000;
    while (performance.now() < until) {
      const response = await fetch(new URL("v1/chat/completions", url), {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({model: "gravel",
        messages: [{role: "user", content: `Write a long story about stone number ${Math.round(performance.now())}.`}], stream: true, max_tokens: 900, reasoning_effort: "none"})});
      for await (const part of response.body) { void part; if (performance.now() > until) break; }
    }
  };
  // One reading of nvidia-smi: the time and the power of each card, by its place in the list.
  const smi = () => new Promise((resolve, reject) => {
    execFile("nvidia-smi", ["--query-gpu=power.draw,power.limit,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"], (error, text) => (
      error ? reject(error) : resolve({time: Date.now() / 1000, cards: text.trim().split("\n").map((line) => line.split(",").map(Number))})));
  });
  // Which of them the server's cards are. In a job with one card, the queue says which.
  const places = gpus.split(",").map((gpu) => Number(gpus.includes(",") ? gpu : process.env.GRAVEL_CARD ?? gpu));

  async function metricsView() {
    await tab.run(() => { location.hash = "metrics"; });
    const readings = [], shown = [];
    let on = true;
    const watch = (async () => { while (on) { readings.push(await smi()); await sleep(400); } })();
    const look = (async () => {
      while (on) {
        const text = await (await fetch(new URL("metrics", url))).text();
        const page = await tab.run(() => [...document.querySelectorAll(".gpu .meter-row strong:first-of-type")].map((element) => element.textContent).filter((value) => / W/.test(value)));
        const value = (name, gpu) => Number(new RegExp(`^gravel_gpu_${name}\\{gpu="${gpu}"\\} (\\S+)$`, "m").exec(text)?.[1]);
        shown.push({page, cards: gpus.split(",").map((gpu) => ({read: value("sampled_timestamp_seconds", gpu), watts: value("power_watts", gpu), limit: value("power_limit_watts", gpu)}))});
        await sleep(1000);
      }
    })();
    await sleep(12000);
    await work(60);
    if (pictures) {
      const theme = () => document.documentElement.dataset.theme;
      const load = work(45);
      for (const name of ["light", "dark"]) {
        if (await tab.run(theme) !== name) await tab.run(() => document.getElementById("theme-button").click());
        for (const [kind, width] of [["desktop", 1280], ["phone", 390]]) {
          await tab.size(width, 900);
          await sleep(300);
          await tab.size(width, await tab.run(() => document.querySelector(".metrics-inner").offsetHeight + 70));
          await sleep(2600);
          await tab.screenshot(join(pictures, `${name}-${kind}.png`));
        }
      }
      await tab.size(1280, 900);
      await load;
    }
    await sleep(6000);
    on = false;
    await Promise.all([watch, look]);

    const tiles = await tab.run(() => [...document.querySelectorAll(".tile")].map((element) => [...element.children].map((part) => part.textContent)));
    console.log("tiles:", tiles);
    assert.equal(await tab.run(() => document.querySelectorAll(".gpu").length), places.length);
    console.log("cards:", await tab.run(() => [...document.querySelectorAll(".gpu")].map((element) => element.innerText.replaceAll("\n", " | "))));
    for (const [index, place] of places.entries()) {
      // Each reading of the server once, beside that of nvidia-smi at the nearest time.
      const server = [...new Map(shown.map(({cards}) => [cards[index].read, cards[index]])).values()].filter(({read}) => read > readings[0].time && read < readings.at(-1).time);
      const pairs = server.map(({read, watts}) => {
        const near = readings.reduce((best, next) => (Math.abs(next.time - read) < Math.abs(best.time - read) ? next : best));
        return [watts, near.cards[place][0]];
      });
      const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
      const [ours, theirs] = [mean(pairs.map(([watts]) => watts)), mean(pairs.map(([, watts]) => watts))];
      console.log(`power of card ${gpus.split(",")[index]}, server and nvidia-smi within half a second, in W:`, pairs.map((pair) => pair.map((watts) => watts.toFixed(0)).join("/")).join(" "));
      console.log(`  average ${ours.toFixed(1)} W and ${theirs.toFixed(1)} W, limit ${server[0].limit} W and ${readings[0].cards[place][1]} W`);
      assert.ok(pairs.length >= 10, `${pairs.length} readings`);
      assert.ok(Math.abs(ours - theirs) < 0.15 * theirs, "the power is another one");
      assert.equal(server[0].limit, readings[0].cards[place][1]);
      // What the page shows is near the readings of the server around that time. It reads every 250 ms, more often than this script looks.
      const seen = shown.slice(5, -3).map(({page}, at) => {
        const around = shown.slice(at + 4, at + 7).map(({cards}) => cards[index].watts), watts = parseFloat(page[index]);
        return {text: page[index], near: watts >= 0.85 * Math.min(...around) - 3 && watts <= 1.15 * Math.max(...around) + 3, around};
      });
      assert.ok(seen.filter(({near}) => near).length > 0.9 * seen.length, JSON.stringify(seen.filter(({near}) => !near)));
      assert.ok(seen.every(({text}) => text.endsWith(` W of ${server[0].limit} W`)), seen.map(({text}) => text).join());
    }
    const energy = places.reduce((sum, place) => sum + readings.slice(1).reduce((joules, {time, cards}, index) => joules + cards[place][0] * (time - readings[index].time), 0), 0);
    console.log(`energy by nvidia-smi in the ${(readings.at(-1).time - readings[0].time).toFixed(0)} s of this check: ${(energy / 3600).toFixed(2)} Wh`);
    const times = [];
    let size = 0;
    for (let i = 0; i < 20; i++) { const began = performance.now(); size = (await (await fetch(new URL("metrics", url))).text()).length; times.push(performance.now() - began); }
    console.log(`/metrics has ${size} bytes and took ${times.sort((a, b) => a - b)[10].toFixed(1)} ms (the middle of 20)`);
    await tab.run(() => { location.hash = "chat"; });
  }
  if (gpus.includes(",")) {
    await metricsView();
    console.log("all passed");
    process.exitCode = 0;
  } else await chat();

  async function chat() {
    const effort = (value) => tab.run((next) => {
      document.getElementById("effort").value = next;
      document.getElementById("effort").dispatchEvent(new Event("change", {bubbles: true}));
    }, value);
    // With little effort, the reasoning can be over before this script looks.
    await effort("high");

    await ask("Write a Rust function that adds two numbers, then give the quadratic formula in LaTeX. Be brief.");
    await wait("the reasoning", () => {
      const reasoning = [...document.querySelectorAll(".reasoning")].at(-1);
      return reasoning && !reasoning.hidden && reasoning.open && reasoning.querySelector(".reasoning-text").textContent.length > 20;
    });
    if (pictures) await tab.screenshot(join(pictures, "real-reasoning.png"));
    const first = await finish();
    assert.ok(first.thought);
    console.log("first:", first);
    assert.equal(first.problem, "");
    assert.match(first.answer, /fn /);
    assert.ok(await tab.run(() => document.querySelectorAll(".answer .code").length > 0));
    assert.match(first.stats, /tok\/s · first token .* · \d+ output/);

    await ask("What was the name of that function? One word.");
    const second = await finish();
    console.log("second:", second);
    assert.equal(second.problem, "");
    const [, prompt, cached] = /([\d,]+) prompt \(([\d,]+) cached\)/.exec(second.stats);
    const run = Number(prompt.replaceAll(",", "")) - Number(cached.replaceAll(",", ""));
    console.log(`the second prompt ran ${run} tokens`);
    // The question and the marks of the turns. The answer before it must not run again.
    assert.ok(run < 40, `${run} tokens ran, so the first answer did not go back as it was`);
    // Not before, because the effort is at the start of the prompt, so that nothing of it would be in the cache.
    await effort("low");
    if (pictures) {
      await tab.run(() => new Promise((resolve) => { setTimeout(resolve, 300); }));
      for (const theme of ["light", "dark"]) {
        if (await tab.run(() => document.documentElement.dataset.theme) !== theme) await tab.run(() => document.getElementById("theme-button").click());
        await tab.screenshot(join(pictures, `real-${theme}.png`));
      }
      await tab.size(390, 800);
      await tab.run(() => new Promise((resolve) => { setTimeout(resolve, 300); }));
      await tab.screenshot(join(pictures, "real-phone.png"));
      await tab.size(1200, 900);
    }

    await ask("Count from one to one thousand in words.");
    await tab.until("some output", () => /[1-9]\d* output/.test([...document.querySelectorAll(".stats")].at(-1).textContent));
    await tab.run(() => document.getElementById("stop-button").click());
    const stopped = await finish();
    console.log("stopped:", stopped.remark);
    assert.match(stopped.remark, /^Stopped\./);
    let metrics;
    for (let i = 0; i < 50 && !/gravel_requests_in_flight 0\n/.test(metrics); i++) {
      await new Promise((resolve) => { setTimeout(resolve, 100); });
      metrics = await (await fetch(new URL("metrics", url))).text();
    }
    assert.match(metrics, /gravel_requests_in_flight 0\n/, "the engine still works after Stop");

    const [{context_length: context}] = (await (await fetch(new URL("v1/models", url))).json()).data;
    await ask("word ".repeat(context + 1000));
    const refused = await finish();
    console.log("too long:", refused.problem, "|", refused.remark);
    assert.match(refused.problem, /context|tokens/);
    if (pictures) await tab.screenshot(join(pictures, "real-too-long.png"));
    await ask("Say only the word done.");
    const after = await finish();
    console.log("after it:", after);
    assert.equal(after.problem, "");
    assert.match(after.answer, /done/i);

    await ask("Which weekday is it today? Look it up.");
    const weekday = await finish();
    const calls = await tab.run(() => [...document.querySelectorAll(".call")].map((element) => [element.querySelector("strong").textContent, element.dataset.state]));
    console.log("weekday:", weekday, calls);
    assert.deepEqual(calls.at(-1), ["Date and time", "done"]);
    assert.ok(weekday.answer.includes(new Date().toLocaleDateString("en", {weekday: "long"})), weekday.answer);
    assert.match(weekday.stats, /prefill [\d,]+ tok\/s.* · 2 requests$/);
    const pie = await tab.run(() => document.getElementById("context").getAttribute("aria-label"));
    console.log("context:", pie);
    assert.match(pie, /^Context: [\d,]+ of [\d,]+ tokens used, \d+%$/);
    // The server was started without a search, as it is by default.
    assert.equal(await tab.run(() => !!document.getElementById("tool-web_search")), false);
    if (pictures) {
      await tab.run(() => document.querySelector(".call:last-of-type summary").click());
      await sleep(300);
      await tab.screenshot(join(pictures, "chat-tool.png"));
    }
    await metricsView();
    console.log("all passed");
  }
} finally {
  await firefox?.stop();
  server.kill("SIGTERM");
  await ended;
}
