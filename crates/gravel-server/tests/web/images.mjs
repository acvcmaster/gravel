// Images in a real browser: `node images.mjs PATH_OF_MOCK_SERVER [DIRECTORY_FOR_PICTURES]`. All images are made here. A script is the model.

import assert from "node:assert/strict";
import {mkdir, mkdtemp, rm, writeFile} from "node:fs/promises";
import {tmpdir} from "node:os";
import {join} from "node:path";

import {startFirefox} from "./firefox.mjs";
import {startScripted} from "./scripted.mjs";

const [, , binary, pictures] = process.argv;
if (pictures) await mkdir(pictures, {recursive: true});
const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });
const directory = await mkdtemp(join(tmpdir(), "gravel-images-"));

// Draws an image in the page: red on the left and blue on the right, with a green corner at the top left.
const drawn = (tab, width, height, type) => tab.run(async (w, h, kind) => {
  const canvas = document.createElement("canvas"), context = canvas.getContext("2d");
  Object.assign(canvas, {width: w, height: h});
  for (const [colour, ...box] of [["#d02020", 0, 0, w / 2, h], ["#2040d0", w / 2, 0, w / 2, h], ["#20a040", 0, 0, w / 5, h / 5]]) { context.fillStyle = colour; context.fillRect(...box); }
  const blob = await new Promise((resolve) => { canvas.toBlob(resolve, kind, 0.9); });
  if (blob.type !== kind) return null;
  const reader = new FileReader();
  await new Promise((resolve) => { reader.onload = resolve; reader.readAsDataURL(blob); });
  return reader.result.split(",")[1];
}, width, height, type).then((data) => (data === null ? null : Buffer.from(data, "base64")));

// What a phone writes into a photo: that it has to be turned a quarter to the right, and where it was taken.
function withExif(jpeg) {
  const tiff = Buffer.alloc(120), entry = (at, tag, type, count, value) => { tiff.writeUInt16LE(tag, at); tiff.writeUInt16LE(type, at + 2); tiff.writeUInt32LE(count, at + 4); tiff.writeUInt32LE(value, at + 8); };
  tiff.write("II*\0", 0, "latin1");
  tiff.writeUInt32LE(8, 4);
  tiff.writeUInt16LE(2, 8);
  entry(10, 0x0112, 3, 1, 6);
  entry(22, 0x8825, 4, 1, 40);
  tiff.writeUInt16LE(1, 40);
  entry(42, 0x0000, 2, 4, 0);
  tiff.write("SECRET-PLACE-52.5200N", 70, "latin1");
  const data = Buffer.concat([Buffer.from("Exif\0\0", "latin1"), tiff]), length = Buffer.alloc(2);
  length.writeUInt16BE(data.length + 2);
  return Buffer.concat([jpeg.subarray(0, 2), Buffer.from([0xff, 0xe1]), length, data, jpeg.subarray(2)]);
}

// A GIF of two pictures in one colour each, red and then blue.
function animated(width, height) {
  const frame = (colour) => {
    // Codes of 3 bits. Clearing before every pixel keeps them at 3.
    const bits = Array.from({length: width * height}, () => [4, colour]).flat().concat(5).flatMap((code) => [code & 1, (code >> 1) & 1, code >> 2]);
    const data = Buffer.from(Array.from({length: Math.ceil(bits.length / 8)}, (_, i) => bits.slice(8 * i, 8 * i + 8).reduce((sum, bit, at) => sum | (bit << at), 0)));
    const blocks = Array.from({length: Math.ceil(data.length / 255)}, (_, i) => { const part = data.subarray(255 * i, 255 * i + 255); return Buffer.concat([Buffer.from([part.length]), part]); });
    return Buffer.concat([Buffer.from([0x21, 0xf9, 4, 0, 10, 0, 0, 0, 0x2c, 0, 0, 0, 0, width, 0, height, 0, 0, 2]), ...blocks, Buffer.from([0])]);
  };
  return Buffer.concat([Buffer.from("GIF89a"), Buffer.from([width, 0, height, 0, 0xf1, 0, 0, 255, 0, 0, 0, 0, 255, 0, 255, 0, 255, 255, 255]), frame(0), frame(1), Buffer.from([0x3b])]);
}

const file = async (name, data) => { const path = join(directory, name); await writeFile(path, data); return path; };
const attached = () => [...document.querySelectorAll(".attachment")].map((element) => element.innerText.replace(/\s+/g, " ").trim());
const ready = (tab, count) => tab.until(`${count} images`, (want) => document.querySelectorAll('.attachment[aria-busy="false"]').length === want && document.querySelectorAll(".attachment").length === want, count);
const problem = () => document.getElementById("attach-problem")?.textContent ?? "";
const idle = () => document.getElementById("stop-button").hidden;
const type = (tab, text) => tab.run(async (value) => {
  document.getElementById("input").value = value;
  document.getElementById("input").dispatchEvent(new Event("input", {bubbles: true}));
  await new Promise((resolve) => { setTimeout(resolve); });
}, text);
async function send(tab, text) {
  const count = await tab.run(() => document.querySelectorAll(".message").length);
  if (text) await type(tab, text);
  await tab.run(() => document.getElementById("send-button").click());
  await tab.until("the question", (before) => document.querySelectorAll(".message").length >= before + 2, count);
  await tab.until("the answer", idle);
}
const fresh = async (tab) => { await tab.run(() => document.getElementById("new-button").click()); await tab.until("a new chat", () => !document.querySelector(".message")); };
// The images of the last request, and what is in one.
const sent = (server) => server.requests.at(-1).messages.flatMap(({content}) => (Array.isArray(content) ? content : [])).filter((part) => part.type === "image_url").map((part) => part.image_url.url);
const look = (tab, url) => tab.run(async (address) => {
  const bytes = Uint8Array.from(atob(address.split(",")[1]), (c) => c.charCodeAt(0)), bitmap = await createImageBitmap(new Blob([bytes], {type: address.slice(5).split(";")[0]}), {imageOrientation: "none"});
  const canvas = document.createElement("canvas"), context = canvas.getContext("2d"), {width, height} = bitmap;
  Object.assign(canvas, {width, height});
  context.drawImage(bitmap, 0, 0);
  const colour = (x, y) => { const [r, g, b] = context.getImageData(Math.floor(x * width), Math.floor(y * height), 1, 1).data; return r > 130 && g < 90 && b < 90 ? "red" : b > 130 && r < 90 ? "blue" : g > 100 && r < 90 ? "green" : `${r} ${g} ${b}`; };
  return {width, height, corner: colour(0.05, 0.05), topRight: colour(0.95, 0.05), bottomLeft: colour(0.05, 0.95), bottomRight: colour(0.95, 0.95)};
}, url);
const stored = () => new Promise((resolve) => {
  const open = indexedDB.open("gravel-images");
  open.onsuccess = () => {
    const request = open.result.transaction("images").objectStore("images").getAll();
    request.onsuccess = () => { resolve(request.result.map(({blob}) => [blob instanceof Blob, blob.type, blob.size])); open.result.close(); };
  };
});

const checks = {
  async "sends a photo upright, smaller and without its place"(tab, server) {
    const photo = withExif(await drawn(tab, 4000, 3000, "image/jpeg"));
    assert.ok(photo.includes("SECRET-PLACE"));
    await tab.choose("#files", await file("photo.jpg", photo));
    await ready(tab, 1);
    const [facts] = await tab.run(attached);
    assert.match(facts, /^[\d,]+ × [\d,]+ shrunk from 3,000 × 4,000 1,\d\d\d tokens Original size$/);
    assert.match(await tab.run(() => document.getElementById("context").getAttribute("aria-label")), /^Context: 1,\d\d\d of 4,096/);
    if (pictures) await tab.screenshot(join(pictures, "attached.png"));
    // No text is needed.
    await send(tab, "");
    const [content] = server.requests.at(-1).messages.map((message) => message.content), [url] = sent(server);
    assert.deepEqual(content, [{type: "image_url", image_url: {url}}]);
    assert.match(url, /^data:image\/jpeg;base64,/);
    const data = Buffer.from(url.split(",")[1], "base64");
    for (const words of ["SECRET-PLACE", "Exif", "II*"]) assert.ok(!data.includes(words), words);
    const seen = await look(tab, url);
    assert.ok(seen.height > seen.width && seen.width * seen.height <= 1536 * 1024, JSON.stringify(seen));
    // Turned a quarter to the right: what was on the left is on top.
    assert.deepEqual([seen.corner, seen.topRight, seen.bottomLeft, seen.bottomRight], ["red", "green", "blue", "blue"]);
    assert.deepEqual(await tab.run(() => document.querySelectorAll(".attachment").length), 0);
  },

  async "keeps the original size on request, also without its place"(tab, server) {
    await fresh(tab);
    await tab.choose("#files", await file("photo.jpg", withExif(await drawn(tab, 2400, 1600, "image/jpeg"))));
    await ready(tab, 1);
    await tab.run(() => document.querySelector(".attachment .check input").click());
    await tab.until("the original", () => /^1,600 × 2,400/.test(document.querySelector(".attachment").innerText) && document.querySelector(".attachment").ariaBusy === "false");
    assert.match((await tab.run(attached))[0], /3,750 tokens Original size$/);
    await send(tab, "Read this.");
    const [url] = sent(server), {width, height} = await look(tab, url);
    assert.deepEqual([width, height], [1600, 2400]);
    assert.ok(!Buffer.from(url.split(",")[1], "base64").includes("SECRET"));
    assert.equal(server.requests.at(-1).messages[0].content[1].text, "Read this.");
  },

  async "goes by the content of a file and not by its name"(tab, server) {
    await fresh(tab);
    const png = await drawn(tab, 320, 200, "image/png"), webp = await drawn(tab, 320, 200, "image/webp");
    await tab.choose("#files", await file("wrong.jpg", png), await file("moving.gif", animated(64, 48)), ...(webp ? [await file("picture", webp)] : []));
    await ready(tab, webp ? 3 : 2);
    assert.match((await tab.run(attached))[1], /^64 × 48 first picture of the GIF 70 tokens$/);
    await send(tab, "Which?");
    const urls = sent(server);
    for (const url of urls) assert.match(url, /^data:image\/png;base64,/);
    assert.deepEqual([(await look(tab, urls[0])).corner, (await look(tab, urls[1])).bottomRight], ["green", "red"]);
    console.log(`        WebP: ${webp ? "checked" : "this Firefox cannot write one, not checked"}`);
  },

  async "refuses everything else and loses nothing"(tab, server) {
    await fresh(tab);
    await type(tab, "What I typed");
    await tab.choose("#files", await file("good.png", await drawn(tab, 100, 100, "image/png")));
    await ready(tab, 1);
    const svg = "<svg xmlns='http://www.w3.org/2000/svg' width='99' height='99' onload='window.hacked=1'><script>window.hacked=2</script><image href='https://evil.example/leak'/></svg>";
    const png = await drawn(tab, 100, 100, "image/png"), bomb = Buffer.from(png);
    bomb.writeUInt32BE(60000, 16);
    bomb.writeUInt32BE(60000, 20);
    const heic = Buffer.concat([Buffer.from([0, 0, 0, 24]), Buffer.from("ftypheic"), Buffer.alloc(40)]);
    for (const [name, data, words] of [["drawing.png", svg, /SVG/], ["bomb.png", bomb, /too large: 60000 x 60000/], ["phone.jpg", heic, /HEIC/], ["page.png", "<html>hello there, this is text</html>", /no PNG/],
      ["cut.png", png.subarray(0, 60), /damaged/], ["cut.jpg", (await drawn(tab, 900, 900, "image/jpeg")).subarray(0, 4000), /its end is missing/], ["noise.png", Buffer.concat([png.subarray(0, 40), Buffer.alloc(60, 7), Buffer.from("IEND1234")]), /damaged/], ["empty.png", "", /no PNG/]]) {
      await tab.choose("#files", await file(name, data));
      await tab.until(name, (source) => new RegExp(source).test(document.getElementById("attach-problem")?.textContent ?? ""), words.source);
      assert.deepEqual(await tab.run(() => [document.querySelectorAll(".attachment").length, document.getElementById("input").value, window.hacked ?? null]), [1, "What I typed", null], name);
    }
    // Too many at once.
    const many = await Promise.all(Array.from({length: 9}, async (_, i) => file(`${i}.png`, png)));
    await tab.choose("#files", ...many);
    await ready(tab, 8);
    assert.match(await tab.run(problem), /At most 8 images/);
    for (let i = 0; i < 7; i++) await tab.run(() => document.querySelector('.attachment [aria-label="Remove the image"]').click());
    assert.equal(await tab.run(problem), "");
    await send(tab, "");
    assert.equal(sent(server).length, 1);
  },

  async "takes pasted and dropped images, and never leaves the page for a file"(tab) {
    await fresh(tab);
    const base = (await drawn(tab, 60, 40, "image/png")).toString("base64");
    const give = (data, how, withText) => tab.run(async (text, kind, words) => {
      const transfer = new DataTransfer();
      transfer.items.add(new File([Uint8Array.from(atob(text), (c) => c.charCodeAt(0))], "a.png", {type: "image/png"}));
      if (words) transfer.setData("text/plain", "words");
      const target = kind === "paste" ? document.getElementById("input") : document.querySelector(".conversation");
      const event = kind === "paste" ? new ClipboardEvent("paste", {bubbles: true, cancelable: true}) : new DragEvent(kind, {dataTransfer: transfer, bubbles: true, cancelable: true});
      // Firefox gives a made-up paste a transfer of its own, without files.
      if (kind === "paste") Object.defineProperty(event, "clipboardData", {value: transfer});
      target.dispatchEvent(event);
      await new Promise((resolve) => { setTimeout(resolve, 50); });
      return event.defaultPrevented;
    }, data, how, withText);
    assert.equal(await give(base, "paste", false), true);
    await ready(tab, 1);
    // A text with a picture of itself is a text.
    assert.equal(await give(base, "paste", true), false);
    assert.equal(await give(base, "dragover", false), true);
    assert.equal(await tab.run(() => !!document.querySelector(".drop")), true);
    if (pictures) await tab.screenshot(join(pictures, "drop.png"));
    assert.equal(await give(base, "drop", false), true);
    await ready(tab, 2);
    assert.equal(await tab.run(() => !!document.querySelector(".drop")), false);
    await tab.run(() => { location.hash = "metrics"; });
    assert.equal(await give(base, "drop", false), true);
    await tab.run(() => { location.hash = "chat"; });
    await ready(tab, 2);
    await tab.run(() => { for (const button of document.querySelectorAll('.attachment [aria-label="Remove the image"]')) button.click(); });
  },

  async "sends earlier images again byte for byte, also after a reload"(tab, server) {
    await fresh(tab);
    await tab.choose("#files", await file("a.jpg", await drawn(tab, 900, 600, "image/jpeg")), await file("b.png", await drawn(tab, 300, 300, "image/png")));
    await ready(tab, 2);
    await send(tab, "Compare them.");
    const first = server.requests.at(-1).messages;
    await send(tab, "And the first?");
    assert.deepEqual(server.requests.at(-1).messages.slice(0, 1), first);
    await tab.open("about:blank");
    await tab.open(`${server.origin}/`);
    await tab.until("the images", () => document.querySelectorAll(".picture").length === 2 && [...document.querySelectorAll(".picture")].every((image) => image.complete && image.naturalWidth > 0));
    assert.deepEqual(await tab.run(() => [...document.querySelectorAll(".picture")].map((image) => [image.naturalWidth, image.naturalHeight, new URL(image.src).protocol])), [[900, 600, "blob:"], [300, 300, "blob:"]]);
    await send(tab, "Again?");
    assert.deepEqual(server.requests.at(-1).messages.slice(0, 1), first);
    // They are files in the store and no text in the chat.
    const kept = await tab.run(stored);
    assert.ok(kept.length >= 2 && kept.every(([isBlob, kind, size]) => isBlob && /^image\/(?:png|jpeg)$/.test(kind) && size > 0));
    const chats = await tab.run(() => new Promise((resolve) => { const open = indexedDB.open("gravel"); open.onsuccess = () => { const all = open.result.transaction("chats").objectStore("chats").getAll(); all.onsuccess = () => { resolve(JSON.stringify(all.result)); open.result.close(); }; }; }));
    assert.ok(!/data:image|base64/.test(chats));
  },

  async "shows an image larger"(tab) {
    await tab.run(() => document.querySelector(".pictures button").click());
    await tab.until("the image", () => document.getElementById("viewer").open && document.querySelector(".large")?.naturalWidth === 900);
    const box = await tab.run(() => { const {left, right, top, bottom} = document.querySelector(".large").getBoundingClientRect(); return [left >= 0, right <= innerWidth, top >= 0, bottom <= innerHeight, right - left > 400]; });
    assert.deepEqual(box, Array(5).fill(true));
    assert.match(await tab.run(() => document.querySelector("#viewer .note").textContent), /^900 × 600 pixels, \d+ kB, \d+ tokens$/);
    if (pictures) await tab.screenshot(join(pictures, "viewer.png"));
    await tab.press("");
    await tab.until("the end", () => !document.getElementById("viewer").open);
  },

  async "keeps the images when an answer is stopped, continued, asked for again or edited"(tab, server) {
    await fresh(tab);
    await tab.choose("#files", await file("a.png", await drawn(tab, 200, 100, "image/png")));
    await ready(tab, 1);
    server.pause = 200;
    server.answer = () => ({reasoning: "One two three four five six seven eight nine ten."});
    await type(tab, "Look.");
    await tab.run(() => document.getElementById("send-button").click());
    await tab.until("the reasoning", () => document.querySelector(".reasoning-text")?.textContent.includes("One"));
    const [url] = sent(server);
    await tab.run(() => document.getElementById("stop-button").click());
    await tab.until("the end", idle);
    server.pause = 0;
    server.answer = () => ({text: "Seen."});
    const next = async (what, action) => { const before = server.requests.length; await tab.run(action); await tab.until(what, idle); while (server.requests.length === before) await sleep(50); await tab.until(what, idle); assert.deepEqual(sent(server), [url], what); };
    await next("Continue", () => document.querySelector(".go-on").click());
    await next("Try again", () => [...document.querySelectorAll('[aria-label="Try again"]')].at(-1).click());
    await type(tab, "half a thought");
    await tab.run(() => document.querySelector('[aria-label="Edit and ask again"]').click());
    await ready(tab, 1);
    assert.equal(await tab.run(() => document.getElementById("input").value), "Look.");
    // Undo brings back what was being typed as well.
    await tab.run(() => [...document.querySelectorAll(".toast button")].at(-1).click());
    await tab.until("the question", () => document.querySelectorAll(".pictures").length === 1 && document.querySelectorAll(".attachment").length === 0);
    assert.equal(await tab.run(() => document.getElementById("input").value), "half a thought");
    await tab.run(() => document.querySelector('[aria-label="Edit and ask again"]').click());
    await ready(tab, 1);
    await send(tab, "Look again.");
    assert.deepEqual([sent(server), server.requests.at(-1).messages.length], [[url], 1]);
  },

  async "shows what the server refuses and gives everything back"(tab, server) {
    await fresh(tab);
    await tab.choose("#files", await file("a.png", await drawn(tab, 200, 100, "image/png")));
    await ready(tab, 1);
    server.refuse = [503, "overloaded", "the images of all requests are too large: try again later"];
    await send(tab, "Busy?");
    assert.match(await tab.run(() => [...document.querySelectorAll(".problem")].at(-1).textContent), /try again later/);
    server.refuse = null;
    // Nothing is wrong with the question, so it stays in the conversation.
    await send(tab, "Now?");
    assert.deepEqual([sent(server).length, server.requests.at(-1).messages.length], [1, 2]);
    await fresh(tab);
    await tab.choose("#files", await file("a.png", await drawn(tab, 200, 100, "image/png")));
    await ready(tab, 1);
    server.refuse = [400, "invalid", "image 1 cannot be decoded"];
    await send(tab, "Broken?");
    assert.match(await tab.run(() => [...document.querySelectorAll(".remark")].at(-1).textContent), /did not take this question/);
    server.refuse = null;
    await tab.run(() => document.querySelector('[aria-label="Edit and ask again"]').click());
    await ready(tab, 1);
    assert.equal(await tab.run(() => document.getElementById("input").value), "Broken?");
    await send(tab, "Without it.");
    assert.equal(server.requests.at(-1).messages.length, 1);
  },

  async "deletes the images with their chat, and Undo brings them back"(tab) {
    const before = (await tab.run(stored)).length;
    assert.ok(before > 3);
    const remove = () => document.querySelector('.chat.open [aria-label="Delete"]').click();
    await tab.run(remove);
    await tab.run(() => [...document.querySelectorAll(".toast button")].at(-1).click());
    await sleep(7500);
    assert.equal((await tab.run(stored)).length, before);
    await tab.run(() => document.querySelector(".chat-title").click());
    await tab.until("the image", () => document.querySelector(".picture")?.naturalWidth > 0);
    await tab.run(remove);
    await sleep(7500);
    assert.equal((await tab.run(stored)).length, before - 1);
    // All of them, with those that edited and repeated questions left behind.
    while (await tab.run(() => { const button = document.querySelector('.chat [aria-label="Delete"]'); button?.click(); return !!button; })) await sleep(50);
    await sleep(7500);
    assert.deepEqual(await tab.run(stored), []);
  },

  async "keeps the conversation if the browser keeps no images, or others than its own"(tab, server) {
    await fresh(tab);
    server.answer = () => ({text: "Seen."});
    // A full store, for images only.
    await tab.run(() => { window.put = IDBObjectStore.prototype.put; IDBObjectStore.prototype.put = function put(value) { if (value.blob) { this.transaction.abort(); throw new DOMException("full", "QuotaExceededError"); } return window.put.call(this, value); }; });
    await tab.choose("#files", await file("a.png", await drawn(tab, 200, 100, "image/png")));
    await ready(tab, 1);
    await send(tab, "Look.");
    const [url] = sent(server);
    await send(tab, "Again.");
    assert.deepEqual(sent(server), [url]);
    assert.match(await tab.run(() => document.getElementById("toasts").textContent), /image/);
    await tab.open("about:blank");
    await tab.open(`${server.origin}/`);
    await tab.until("the chat", () => document.querySelectorAll(".message").length === 4 && !!document.querySelector(".gone"));
    await send(tab, "And now?");
    assert.deepEqual(server.requests.at(-1).messages[0].content, [{type: "text", text: "[An image was here that is not available any more.]"}, {type: "text", text: "Look."}]);
    // Something else under the id of an image.
    await tab.run(async () => {
      const chats = await new Promise((resolve) => { const open = indexedDB.open("gravel"); open.onsuccess = () => { const all = open.result.transaction("chats").objectStore("chats").getAll(); all.onsuccess = () => resolve(all.result); }; });
      const {id} = chats.flatMap(({messages}) => messages).find(({images}) => images).images[0], open = indexedDB.open("gravel-images");
      await new Promise((resolve) => { open.onsuccess = resolve; });
      const images = open.result.transaction("images", "readwrite").objectStore("images");
      images.put({id, blob: new Blob(["<svg xmlns='http://www.w3.org/2000/svg' onload='window.hacked=1'/>"], {type: "image/svg+xml"})});
      await new Promise((resolve) => { images.transaction.oncomplete = resolve; });
      open.result.close();
    });
    await tab.open("about:blank");
    await tab.open(`${server.origin}/`);
    await tab.until("the chat", () => !!document.querySelector(".gone"));
    assert.deepEqual(await tab.run(() => [window.hacked ?? null, document.querySelectorAll(".pictures img").length]), [null, 0]);
  },

  async "never loads an image that the model writes"(tab, server, firefox) {
    await fresh(tab);
    server.answer = () => ({text: "![a](https://evil.example/leak.png) ![b](data:image/png;base64,AAAA) ![c](blob:null/1) <img src='https://evil.example/2'>"});
    await send(tab, "Show me.");
    await sleep(300);
    assert.equal(await tab.run(() => document.querySelectorAll(".answer img").length), 0);
    const urls = firefox.logs.filter((event) => event.method === "network.beforeRequestSent").map((event) => event.params.request.url);
    assert.deepEqual(urls.filter((url) => /evil/.test(url)), []);
    // Also a script of the page could not.
    const loads = await tab.run(() => Promise.all(["https://evil.example/x.png", "data:image/gif;base64,R0lGODlhAQABAAAAACw="].map((src) => new Promise((resolve) => { const image = new Image(); image.onload = () => resolve("loaded"); image.onerror = () => resolve("stopped"); image.src = src; }))));
    assert.deepEqual(loads, ["stopped", "stopped"]);
    // The browser complains a little later.
    await sleep(300);
  },

  async "fits a phone"(tab) {
    await fresh(tab);
    await tab.choose("#files", await file("a.jpg", await drawn(tab, 4000, 3000, "image/jpeg")), await file("b.png", await drawn(tab, 300, 900, "image/png")));
    await ready(tab, 2);
    for (const width of [320, 390]) {
      await tab.size(width, 780);
      const found = await tab.run(() => [document.documentElement.scrollWidth <= innerWidth, ...["#send-button", "#attach-button", "#context", "#tool-date_time", "#tool-web_search", "#effort"].map((name) => {
        const box = document.querySelector(name).getBoundingClientRect();
        const around = document.getElementById("composer").getBoundingClientRect();
        return box.left >= around.left && box.right <= around.right && box.width >= 30;
      })]);
      assert.deepEqual(found, Array(7).fill(true), `${width} px`);
      if (pictures) await tab.screenshot(join(pictures, `attached-${width}.png`));
    }
    await send(tab, "Two of them.");
    assert.equal(await tab.run(() => document.documentElement.scrollWidth <= innerWidth), true);
    const away = await tab.run(() => { const area = document.getElementById("scroll"); return area.scrollHeight - area.scrollTop - area.clientHeight; });
    assert.ok(Math.abs(away) <= 2, `${away} px from the end`);
    await tab.size(1200, 900);
  },
};

const firefox = await startFirefox(), server = await startScripted(binary);
server.answer = () => ({text: "I see."});
let failures = 0;
try {
  const tab = await firefox.openTab();
  await tab.size(1200, 900);
  await tab.open(`${server.origin}/`);
  await tab.until("the model", () => document.getElementById("status").dataset.state === "ready" && !!document.getElementById("tool-web_search"));
  for (const [name, check] of Object.entries(checks).filter(([name]) => name.includes(process.env.ONLY ?? ""))) {
    const before = firefox.logs.length;
    try {
      await check(tab, server, firefox);
      const complaints = firefox.logs.slice(before).filter(({method, params}) => method === "log.entryAdded" && params.level === "error").map(({params}) => params.text);
      // Only the check that breaks the rules on purpose may make the browser complain.
      if (!name.startsWith("never loads")) assert.deepEqual(complaints, []);
      console.log(`ok      ${name}`);
    } catch (error) {
      failures++;
      console.log(`FAILED  ${name}\n${error.stack.slice(0, 1800)}`);
      if (pictures) await tab.screenshot(join(pictures, `failure-${failures}.png`)).catch(() => {});
      await tab.run(() => { document.getElementById("stop-button").click(); for (const button of document.querySelectorAll('.attachment [aria-label="Remove the image"]')) button.click(); });
      await sleep(300);
    }
    Object.assign(server, {pause: 0, refuse: null});
  }
} finally {
  await firefox.stop();
  server.stop();
  await rm(directory, {recursive: true, force: true});
}
console.log(failures ? `${failures} failed` : "all passed");
process.exitCode = failures ? 1 : 0;
