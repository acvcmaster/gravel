// The web page with the real engine, one short conversation: `node real.mjs PATH_OF_GRAVEL PACK [DIRECTORY_FOR_PICTURES]`.
//
// It uses the first card and about 19 GB of RAM. Answers are sampled, so it checks structure and figures and no whole texts.

import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {mkdir} from "node:fs/promises";
import {createInterface} from "node:readline";
import {join} from "node:path";

import {startFirefox} from "./firefox.mjs";

const [, , gravel, pack, pictures] = process.argv;
if (pictures) await mkdir(pictures, {recursive: true});

const env = {...process.env};
delete env.GRAVEL_API_KEY;
const server = spawn(gravel, ["serve", "--pack", pack, "--gpu", "0", "--dense", "int8", "--listen", "127.0.0.1:0"], {stdio: ["ignore", "ignore", "pipe"], env});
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
  await tab.run(() => {
    document.getElementById("effort").value = "low";
    document.getElementById("effort").dispatchEvent(new Event("change", {bubbles: true}));
  });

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
  console.log("all passed");
} finally {
  await firefox?.stop();
  server.kill("SIGTERM");
  await ended;
}
