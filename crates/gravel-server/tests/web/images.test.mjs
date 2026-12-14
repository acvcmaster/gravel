// Images without decoding them, and the conversation with them: `node --test images.test.mjs`.

import assert from "node:assert/strict";
import {describe, it} from "node:test";

import {chatTitle, imagesOf, readChat, requestMessages} from "../../web/src/history.ts";
import {ImageProblem, MOST_PIXELS, isWhole, readHeader, sentSize, tokensOf} from "../../web/src/images.ts";

const bytes = (...parts) => new Uint8Array(Buffer.concat(parts.map((part) => (typeof part === "string" ? Buffer.from(part, "latin1") : Buffer.from(part)))));
const be = (value, size = 2) => Array.from({length: size}, (_, i) => (value >>> (8 * (size - 1 - i))) & 255), le = (value, size = 2) => be(value, size).reverse();
const png = (w, h) => bytes("\x89PNG\r\n\x1a\n", be(13, 4), "IHDR", be(w, 4), be(h, 4), [8, 6, 0, 0, 0]);
const gif = (w, h) => bytes("GIF89a", le(w), le(h), [0, 0, 0]);
const jpeg = (w, h, before = []) => bytes([0xff, 0xd8], ...before, [0xff, 0xc2], be(17), [8], be(h), be(w), [3], Array(9).fill(0));
const segment = (marker, data) => bytes([0xff, marker], be(data.length + 2), data);
const webp = {
  lossy: (w, h) => bytes("RIFF", le(99, 4), "WEBPVP8 ", le(50, 4), [0, 0, 0, 0x9d, 1, 0x2a], le(w), le(h), Array(20).fill(0)),
  lossless: (w, h) => bytes("RIFF", le(99, 4), "WEBPVP8L", le(50, 4), [0x2f], le((w - 1) | ((h - 1) << 14), 4), Array(20).fill(0)),
  extended: (w, h) => bytes("RIFF", le(99, 4), "WEBPVP8X", le(10, 4), [0, 0, 0, 0], le(w - 1, 3), le(h - 1, 3), Array(20).fill(0)),
};

describe("readHeader", () => {
  it("knows the kinds by their content, with their sizes", () => {
    assert.deepEqual(readHeader(png(300, 200)), {type: "image/png", width: 300, height: 200});
    assert.deepEqual(readHeader(gif(300, 200)), {type: "image/gif", width: 300, height: 200});
    for (const make of Object.values(webp)) assert.deepEqual(readHeader(make(300, 200)), {type: "image/webp", width: 300, height: 200});
    // Behind a preview and tables, as cameras write them. A table has a number between those of the frame headers.
    const before = [segment(0xe1, bytes("Exif\0\0", [0xff, 0xc0], be(17), [8], be(9), be(9))), segment(0xc4, Array(40).fill(1)), [0xff]];
    assert.deepEqual(readHeader(jpeg(300, 200, before)), {type: "image/jpeg", width: 300, height: 200});
  });
  it("refuses everything else, and says what it is", () => {
    const refuses = (data, words) => assert.throws(() => readHeader(data), (error) => error instanceof ImageProblem && words.test(error.message));
    for (const svg of ["<svg xmlns='http://www.w3.org/2000/svg'/>", "<?xml version='1.0'?>\n<!-- x --><SVG\n>", "\xef\xbb\xbf<svg>"]) refuses(bytes(svg, Array(40).fill(32)), /SVG/);
    for (const brand of ["heic", "heix", "mif1"]) refuses(bytes(be(24, 4), "ftyp", brand, Array(20).fill(0)), /HEIC/);
    for (const data of [bytes(), bytes("a"), bytes("%PDF-1.7", Array(40).fill(0)), bytes("BM", Array(40).fill(0)), bytes("<html><img src=x>", Array(30).fill(0)), bytes(be(24, 4), "ftypavif", Array(20).fill(0))]) refuses(data, /no PNG, JPEG, WebP or GIF/);
    refuses(bytes([0xff, 0xd8], segment(0xe0, "JFIF"), Array(20).fill(0)), /damaged/);
    refuses(png(0, 5), /damaged/);
    refuses(bytes("RIFF", le(9, 4), "WEBP", "ODD ", Array(30).fill(0)), /damaged/);
  });
  it("refuses what is too large before anything is decoded", () => {
    for (const [w, h] of [[50000, 50000], [20001, 10], [4294967295, 4294967295], [10000, 5001]]) assert.throws(() => readHeader(png(w, h)), /too large/);
    assert.equal(readHeader(png(10000, MOST_PIXELS / 10000)).width, 10000);
    assert.throws(() => readHeader(png(10000, 40)), /too narrow/);
  });
  it("takes no time to speak of for a file made to take long", () => {
    for (const data of [bytes([0xff, 0xd8], new Uint8Array(2e6).fill(0xff)), bytes([0xff, 0xd8], Uint8Array.from({length: 800000}, (_, i) => [0xff, 0xe0, 0, 2][i % 4])), bytes([0xff, 0xd8], [0xff, 0xe0, 0, 0], new Uint8Array(1e6))]) {
      const start = performance.now();
      assert.throws(() => readHeader(data), /damaged/);
      assert.ok(performance.now() - start < 500);
    }
  });
});

describe("isWhole", () => {
  const whole = (type, data, kept = data.length, tail = 64) => { const file = data.subarray(0, kept); return isWhole(`image/${type}`, {head: file, tail: file.subarray(Math.max(0, kept - tail)), size: kept}); };
  it("finds the end of each kind, also with something behind it", () => {
    const files = {
      png: bytes(png(9, 9), Array(100).fill(1), "IEND", [1, 2, 3, 4]),
      jpeg: bytes(jpeg(9, 9, [segment(0xe1, bytes("preview", [0xff, 0xd8, 0xff, 0xd9], Array(30).fill(0)))]), segment(0xda, [1, 2]), Array(100).fill(7), [0xff, 0xd9]),
      gif: bytes(gif(9, 9), Array(100).fill(1), [0x3b]),
    };
    for (const [type, data] of Object.entries(files)) {
      assert.equal(whole(type, data), true, type);
      assert.equal(whole(type, data, data.length - 20), false, `${type}, cut off`);
      // The preview in front of the picture has an end of its own.
      assert.equal(whole(type, data, 80, 80), false, `${type}, cut off early`);
      assert.equal(whole(type, bytes(data, Array(30).fill(0))), true, `${type}, with more behind it`);
    }
    const data = bytes("RIFF", le(92, 4), "WEBPVP8X", Array(84).fill(0));
    assert.deepEqual([whole("webp", data), whole("webp", data, 90)], [true, false]);
  });
});

describe("sizes", () => {
  it("take as many tokens as the engine says", () => {
    // From docs/spec/vision.md: 64 to 16,384 tokens of 32x32 pixels, rounded to even from the middle.
    for (const [w, h, tokens] of [[400, 400, 144], [10, 10, 64], [1920, 1080, 60 * 34], [4096, 4096, 16384], [48, 4096, 2 * 128], [16000, 2000, 16290]]) assert.equal(tokensOf({width: w, height: h}), tokens, `${w}x${h}`);
    assert.ok(tokensOf({width: 10000, height: 5000}) <= 16384);
  });
  it("are kept if they are small, and otherwise shrunk to what the engine works with", () => {
    for (const size of [{width: 10, height: 10}, {width: 1280, height: 720}, {width: 1200, height: 1250}]) assert.deepEqual(sentSize(size, false), size);
    for (const size of [{width: 4032, height: 3024}, {width: 3024, height: 4032}, {width: 1920, height: 1080}, {width: 8000, height: 400}]) {
      const sent = sentSize(size, false);
      assert.ok(tokensOf(sent) <= 1536 && tokensOf(sent) > 1250, `${JSON.stringify(sent)} ${tokensOf(sent)}`);
      assert.deepEqual([sent.width % 32, sent.height % 32], [0, 0]);
      assert.ok(Math.abs(sent.width / sent.height / (size.width / size.height) - 1) < 0.1);
    }
  });
  it("are kept on request, as far as the engine takes them", () => {
    assert.deepEqual(sentSize({width: 3840, height: 2160}, true), {width: 3840, height: 2160});
    const sent = sentSize({width: 8000, height: 6000}, true);
    assert.ok(sent.width * sent.height <= 16777216 && sent.width > 4000);
  });
});

describe("a conversation with images", () => {
  const image = (id, rest = {}) => ({id, type: "image/jpeg", width: 100, height: 50, bytes: 1000, tokens: 64, ...rest});
  const url = ({id}) => (id === "gone" ? null : `data:image/jpeg;base64,${id}`);
  const part = (id) => ({type: "image_url", image_url: {url: `data:image/jpeg;base64,${id}`}});
  it("sends them before the text, and questions without any as before", () => {
    const messages = [{role: "user", text: "a", images: [image("1"), image("2")]}, {role: "assistant", text: "b", reasoning: ""}, {role: "user", text: "", images: [image("3")]}, {role: "assistant", text: "c", reasoning: ""}, {role: "user", text: "d"}];
    assert.deepEqual(requestMessages(messages, url).filter(({role}) => role === "user").map(({content}) => content), [[part("1"), part("2"), {type: "text", text: "a"}], [part("3")], "d"]);
  });
  it("says so if one is gone, so that the others keep their places", () => {
    const [{content}] = requestMessages([{role: "user", text: "a", images: [image("gone"), image("2")]}], url);
    assert.deepEqual(content, [{type: "text", text: "[An image was here that is not available any more.]"}, part("2"), {type: "text", text: "a"}]);
  });
  it("leaves the images of a refused question out, and keeps them after everything else", () => {
    const asked = {role: "user", text: "a", images: [image("1")]}, ended = (rest) => ({role: "assistant", text: "", reasoning: "", ...rest});
    assert.deepEqual(imagesOf([asked, ended({refused: true, error: "x"}), {role: "user", text: "b"}]), []);
    for (const rest of [{stopped: true}, {error: "503"}, {reasoning: "r"}]) assert.deepEqual(requestMessages([asked, ended(rest), {role: "user", text: "b"}], url)[0].content[0], part("1"));
  });
  it("is read from the store, with the broken images left out", () => {
    const good = image("1", {from: [4000, 3000], firstFrame: true}), read = (images, role = "user") => readChat({id: "a", messages: [{role, text: "", images}]}).messages[0].images;
    assert.deepEqual(read([good]), [good]);
    const broken = [null, 5, "x", image(5), image("1", {type: "image/svg+xml"}), image("1", {type: "text/html"}), image("1", {width: 0}), image("1", {width: 1.5}), image("1", {height: 1e9}), image("1", {width: "9"}), image("1", {tokens: NaN}), image("1", {bytes: -1})];
    assert.deepEqual(read([...broken, good]), [good]);
    for (const images of [broken, "x", {}, null]) assert.equal(read(images), undefined);
    assert.equal(read([good], "assistant"), undefined);
    const {evil, from} = read([{...good, evil: "<img>", from: ["<b>", 5]}])[0];
    assert.deepEqual([evil, from], [undefined, undefined]);
  });
  it("has a title without a text", () => {
    assert.equal(chatTitle({id: "a", title: "", messages: [{role: "user", text: "", images: [image("1")]}]}), "Image");
  });
});
