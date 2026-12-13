// Images with the real engine: `node real-images.mjs PATH_OF_GRAVEL PACK [DIRECTORY_FOR_PICTURES]`. It uses the first card and about 19 GB of RAM.
//
// All pictures are drawn here. Answers are sampled and the model can be wrong, so what it says is printed for people, and the checks are about the page: what was
// sent, how many tokens it took, and what came from the cache.

import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {mkdir, mkdtemp, rm, writeFile} from "node:fs/promises";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {createInterface} from "node:readline";

import {startFirefox} from "./firefox.mjs";
import {tokensOf} from "../../web/src/images.ts";

const [, , gravel, pack, pictures] = process.argv;
if (pictures) await mkdir(pictures, {recursive: true});
const directory = await mkdtemp(join(tmpdir(), "gravel-images-")), sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });
const env = {...process.env};
delete env.GRAVEL_API_KEY;
const server = spawn(gravel, ["serve", "--pack", pack, "--gpu", "0", "--dense", "int8", "--listen", "127.0.0.1:0"], {stdio: ["ignore", "ignore", "pipe"], env});
const ended = new Promise((resolve) => { server.on("exit", resolve); });

const draw = {
  // A house, a tree and the sun, on grass under the sky.
  scene(context, w, h) {
    const box = (colour, x, y, a, b) => { context.fillStyle = colour; context.fillRect(x * w, y * h, a * w, b * h); };
    const round = (colour, x, y, r) => { context.fillStyle = colour; context.beginPath(); context.arc(x * w, y * h, r * w, 0, 7); context.fill(); };
    const sky = context.createLinearGradient(0, 0, 0, h);
    sky.addColorStop(0, "#4a90d9");
    sky.addColorStop(1, "#cfe6f7");
    context.fillStyle = sky;
    context.fillRect(0, 0, w, h);
    box("#4c9a3c", 0, 0.68, 1, 0.32);
    round("#ffd93b", 0.82, 0.18, 0.07);
    box("#f1e4c6", 0.18, 0.42, 0.32, 0.32);
    context.fillStyle = "#b03a2e";
    context.beginPath();
    for (const [x, y] of [[0.14, 0.42], [0.34, 0.2], [0.54, 0.42]]) context.lineTo(x * w, y * h);
    context.fill();
    box("#6b4226", 0.31, 0.56, 0.07, 0.18);
    box("#8fc7e8", 0.21, 0.5, 0.07, 0.08);
    box("#8fc7e8", 0.41, 0.5, 0.07, 0.08);
    box("#7a4f2a", 0.71, 0.5, 0.035, 0.24);
    round("#2f7d32", 0.727, 0.43, 0.085);
  },
  // A page of a shop with small text.
  order(context, w, h) {
    context.fillStyle = "#ffffff";
    context.fillRect(0, 0, w, h);
    context.fillStyle = "#e8edf0";
    context.fillRect(0, 0, w, 64);
    context.fillStyle = "#18232a";
    context.font = "bold 24px sans-serif";
    context.fillText("Pebble & Sons, garden supplies", 40, 42);
    context.font = "14px sans-serif";
    const lines = ["Order number: GR-48213", "Placed on 3 March 2026, to be delivered on 9 March 2026", "", "1 x Bag of river gravel, 25 kg, 8-16 mm        12.40", "4 x Granite setts, grey, 10 x 10 cm             7.80",
      "2 x Rake with 14 teeth                         31.50", "", "Subtotal 51.70, delivery 6.90, total 58.60", "", "Questions? Write to the address on the last page and name the order number."];
    lines.forEach((line, index) => context.fillText(line, 40, 120 + 26 * index));
    context.fillStyle = "#51616a";
    context.font = "11px sans-serif";
    for (let i = 0; i < 24; i++) context.fillText(`Note ${i + 1}: Colours of natural stone differ from one delivery to the next.`, 40 + 620 * (i % 2), 430 + 22 * Math.floor(i / 2));
  },
  circle(context, w, h) { context.fillStyle = "#ffffff"; context.fillRect(0, 0, w, h); context.fillStyle = "#c62828"; context.beginPath(); context.arc(w / 2, h / 2, w / 3, 0, 7); context.fill(); },
  square(context, w, h) { context.fillStyle = "#ffffff"; context.fillRect(0, 0, w, h); context.fillStyle = "#1f4fbf"; context.fillRect(w / 5, h / 5, 0.6 * w, 0.6 * h); },
};

// Puts what a phone writes into a JPEG: turn it a quarter to the right. And where it was.
function withExif(jpeg) {
  const tiff = Buffer.alloc(80), length = Buffer.alloc(2);
  tiff.write("II*\0", 0, "latin1");
  tiff.writeUInt32LE(8, 4);
  tiff.writeUInt16LE(1, 8);
  tiff.writeUInt16LE(0x0112, 10);
  tiff.writeUInt16LE(3, 12);
  tiff.writeUInt32LE(1, 14);
  tiff.writeUInt32LE(6, 18);
  tiff.write("SECRET-PLACE", 40, "latin1");
  const data = Buffer.concat([Buffer.from("Exif\0\0", "latin1"), tiff]);
  length.writeUInt16BE(data.length + 2);
  return Buffer.concat([jpeg.subarray(0, 2), Buffer.from([0xff, 0xe1]), length, data, jpeg.subarray(2)]);
}

let firefox = null;
try {
  const url = await new Promise((resolve, reject) => {
    server.on("exit", (code) => reject(new Error(`gravel ended with ${code}`)));
    createInterface({input: server.stderr}).on("line", (line) => {
      const plain = line.replace(/\x1b\[\d*m/g, "");
      console.log(`  ${plain}`);
      const m = /the web page is at (http:\S+)/.exec(plain);
      if (m) resolve(m[1]);
    });
  });
  firefox = await startFirefox();
  const tab = await firefox.openTab();
  await tab.size(1200, 900);
  await tab.open(url);
  await tab.until("the model", () => document.getElementById("status").dataset.state === "ready");
  // Turned by a quarter to the left for a photo that its EXIF data turns back.
  const make = async (name, width, height, type = "image/png", turned = false) => {
    const data = await tab.run(`async (w, h, kind, left) => {
      const canvas = document.createElement("canvas"), context = canvas.getContext("2d");
      Object.assign(canvas, left ? {width: h, height: w} : {width: w, height: h});
      if (left) { context.translate(0, w); context.rotate(-Math.PI / 2); }
      (${draw[name].toString().replace(/^\w+/, "function")})(context, w, h);
      const blob = await new Promise((resolve) => { canvas.toBlob(resolve, kind, 0.9); }), reader = new FileReader();
      await new Promise((resolve) => { reader.onload = resolve; reader.readAsDataURL(blob); });
      return reader.result.split(",")[1];
    }`, width, height, type, turned);
    return Buffer.from(data, "base64");
  };
  const file = async (name, data) => { const path = join(directory, name); await writeFile(path, data); return path; };

  // What the page says about tokens is what the engine counts.
  const count = async (content) => (await (await fetch(new URL("v1/messages/count_tokens", url), {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({model: "gravel", messages: [{role: "user", content}]})})).json()).input_tokens;
  const text = {type: "text", text: "a"}, alone = await count([text]);
  let around = null;
  for (const [width, height] of [[400, 400], [10, 10], [64, 48], [1440, 1056], [1920, 1080], [333, 1777], [2400, 1600], [4096, 4096]]) {
    const data = (await make("square", width, height)).toString("base64");
    const tokens = await count([{type: "image", source: {type: "base64", media_type: "image/png", data}}, text]) - alone, said = tokensOf({width, height});
    around ??= tokens - said;
    console.log(`${width} x ${height}: the page says ${said}, the engine counts ${tokens}, of which ${around} are the marks around it`);
    assert.equal(tokens, said + around);
    assert.ok(around > 0 && around < 5);
  }

  const idle = () => document.getElementById("stop-button").hidden;
  const attach = async (...files) => {
    await tab.choose("#files", ...files);
    await tab.until("the images", (want) => document.querySelectorAll('.attachment[aria-busy="false"]').length === want, files.length);
    return tab.run(() => [...document.querySelectorAll(".attachment")].map((element) => element.innerText.replace(/\s+/g, " ").trim()));
  };
  const ask = async (value) => {
    const before = await tab.run(() => document.querySelectorAll(".message").length);
    await tab.run(async (words) => {
      const input = document.getElementById("input");
      input.value = words;
      input.dispatchEvent(new Event("input", {bubbles: true}));
      await new Promise((resolve) => { setTimeout(resolve); });
      document.getElementById("send-button").click();
    }, value);
    await tab.until("the question", (was) => document.querySelectorAll(".message").length >= was + 2, before);
    for (let i = 0; !(await tab.run(idle)); i++) { assert.ok(i < 1800, "no end within 3 minutes"); await sleep(100); }
    const found = await tab.run(() => { const last = [...document.querySelectorAll(".message.assistant")].at(-1), part = (name) => last.querySelector(name)?.textContent ?? ""; return {answer: part(".answer"), stats: part(".stats"), problem: part(".problem"), remark: part(".remark")}; });
    console.log(`Q: ${value || "(no text)"}\nA: ${found.answer}\n   ${found.stats}`);
    assert.deepEqual([found.problem, found.remark, found.answer.length > 0], ["", "", true]);
    const [, prompt, cached = "0"] = /([\d,]+) prompt(?: \(([\d,]+) cached\))?/.exec(found.stats);
    return {...found, prompt: Number(prompt.replaceAll(",", "")), cached: Number(cached.replaceAll(",", ""))};
  };
  const shoot = async (name) => { if (pictures) await tab.screenshot(join(pictures, `${name}.png`)); };
  const fresh = async () => { await tab.run(() => document.getElementById("new-button").click()); await tab.until("a new chat", () => !document.querySelector(".message")); };
  await tab.run(() => { const effort = document.getElementById("effort"); effort.value = "low"; effort.dispatchEvent(new Event("change", {bubbles: true})); });

  console.log("== a photo, turned, with its place in it");
  const photo = withExif(await make("scene", 4000, 3000, "image/jpeg", true));
  console.log(await attach(await file("photo.jpg", photo)));
  await shoot("attached");
  const first = await ask("What is in this picture? Answer in one sentence.");
  await shoot("photo");
  const next = await ask("And what is to the right of the house?");
  console.log(`the second question ran ${next.prompt - next.cached} of ${next.prompt} tokens`);
  assert.ok(next.prompt > first.prompt && next.prompt - next.cached < 60, "the image ran again");

  console.log("== an image without a word");
  await fresh();
  await attach(await file("circle.png", await make("circle", 400, 400)));
  await ask("");

  console.log("== small text");
  await fresh();
  console.log(await attach(await file("order.png", await make("order", 1280, 720))));
  await ask("What is the order number, and how much is the total?");
  await shoot("small-text");

  console.log("== two images, and a question about the first");
  await fresh();
  await attach(await file("circle.png", await make("circle", 400, 400)), await file("square.png", await make("square", 500, 400)));
  await ask("Describe each of the two pictures in a few words, in their order.");
  const about = await ask("What shape was in the first one? One word.");
  assert.ok(about.prompt - about.cached < 60, "the images ran again");
  await shoot("two");

  console.log("== after a reload");
  await tab.open("about:blank");
  await tab.open(url);
  await tab.until("the images", () => document.getElementById("status").dataset.state === "ready" && document.querySelectorAll(".picture").length === 2 && [...document.querySelectorAll(".picture")].every((image) => image.naturalWidth > 0));
  const again = await ask("And in the second one? One word.");
  console.log(`after the reload ran ${again.prompt - again.cached} of ${again.prompt} tokens`);
  // The same pixels, or the engine would have had to look at them again.
  assert.ok(again.prompt - again.cached < 60, "the images are others after the reload");
  if (pictures) {
    await tab.run(() => document.getElementById("theme-button").click());
    await shoot("two-other-theme");
    await tab.size(390, 844);
    await shoot("two-phone");
  }
  console.log("all passed");
} finally {
  await firefox?.stop();
  server.kill("SIGTERM");
  await ended;
  await rm(directory, {recursive: true, force: true});
}
