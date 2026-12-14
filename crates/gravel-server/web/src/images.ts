// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// What is known about images without decoding them: what kind of file it is, how large, how many tokens it takes and how far it is
// shrunk. The rules for sizes are the engine's, in docs/spec/vision.md.

/** The kinds of file that are taken, by their content. An SVG is a document with scripts and never among them. */
export const IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp", "image/gif"] as const;
export type ImageType = (typeof IMAGE_TYPES)[number];

/** How many images one question can have, and how many a request. */
export const MOST_IMAGES = 8, MOST_IMAGES_SENT = 100;
/** The limits of a file before it is decoded: the bytes, and the sides and pixels that its header names. The last two are the engine's. */
export const MOST_FILE = 64 * 1024 * 1024, MOST_SIDE = 20000, MOST_PIXELS = 50_000_000;
/** The most bytes of images in a request. The server takes 64 MiB in all, and base64 makes 4 bytes of 3. */
export const MOST_SENT = 45 * 1024 * 1024;
/** How much of a file is read for its header. A photo can have a large preview and colour profile in front of its size. */
export const HEADER_BYTES = 2 * 1024 * 1024;

/** A token is 32x32 pixels. The engine takes from 64 to 16,384 tokens for an image and resizes everything else. */
const CELL = 32, LEAST = 65536, MOST = 16777216;
/** How large a photo is after shrinking: 1,536 tokens. The largest image takes the engine about 25 s, in which nobody else gets a token,
    and the time grows with the square of the pixels. */
const SHRUNK = 1536 * CELL * CELL;

export interface Size {
  width: number;
  height: number;
}
export interface Header extends Size {
  type: ImageType;
}

/** A file that cannot be attached. The message is for the reader. */
export class ImageProblem extends Error {}

const ascii = (bytes: Uint8Array, at: number, length: number) => String.fromCharCode(...bytes.subarray(at, at + length));

// The size in a JPEG is in the first frame header, behind any number of other segments.
function jpegSize(bytes: Uint8Array, view: DataView): Size | null {
  for (let at = 2; at + 9 < bytes.length;) {
    if (bytes[at] !== 0xff) return null;
    const marker = bytes[at + 1];
    if (marker === 0xff) { at++; continue; }
    // All frame headers, without the tables that have numbers between them.
    if (marker >= 0xc0 && marker <= 0xcf && ![0xc4, 0xc8, 0xcc].includes(marker)) return {height: view.getUint16(at + 5), width: view.getUint16(at + 7)};
    if (marker === 0xd9 || marker === 0xda) return null;
    const length = view.getUint16(at + 2);
    if (length < 2) return null;
    at += 2 + length;
  }
  return null;
}

function webpSize(bytes: Uint8Array, view: DataView): Size | null {
  if (bytes.length < 30) return null;
  const kind = ascii(bytes, 12, 4), three = (at: number) => bytes[at] | (bytes[at + 1] << 8) | (bytes[at + 2] << 16);
  if (kind === "VP8X") return {width: three(24) + 1, height: three(27) + 1};
  if (kind === "VP8L") { const bits = view.getUint32(21, true); return {width: (bits & 0x3fff) + 1, height: ((bits >> 14) & 0x3fff) + 1}; }
  if (kind === "VP8 ") return {width: view.getUint16(26, true) & 0x3fff, height: view.getUint16(28, true) & 0x3fff};
  return null;
}

/** Reads what kind of image a file is, and its size, from its first bytes. Its name and the type that the system gives it do not matter. */
export function readHeader(bytes: Uint8Array): Header {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let type: ImageType | null = null, size: Size | null = null;
  if (bytes.length > 24 && view.getUint32(0) === 0x89504e47 && ascii(bytes, 12, 4) === "IHDR") { type = "image/png"; size = {width: view.getUint32(16), height: view.getUint32(20)}; }
  if (bytes.length > 10 && view.getUint32(0) >>> 8 === 0xffd8ff) { type = "image/jpeg"; size = jpegSize(bytes, view); }
  if (bytes.length > 10 && /^GIF8[79]a$/.test(ascii(bytes, 0, 6))) { type = "image/gif"; size = {width: view.getUint16(6, true), height: view.getUint16(8, true)}; }
  if (ascii(bytes, 0, 4) === "RIFF" && ascii(bytes, 8, 4) === "WEBP") { type = "image/webp"; size = webpSize(bytes, view); }
  if (!type) {
    if (ascii(bytes, 4, 4) === "ftyp" && /^(?:hei|hev|mif|msf)/.test(ascii(bytes, 8, 4))) {
      throw new ImageProblem("This is a HEIC photo, as iPhones make them. Export it as a JPEG first, or choose it with the button in Safari, which does that.");
    }
    if (/<svg[\s>]/i.test(ascii(bytes, 0, 1000))) throw new ImageProblem("SVG drawings are not taken. Make a PNG of it first.");
    throw new ImageProblem("This is no PNG, JPEG, WebP or GIF image.");
  }
  if (!size?.width || !size.height) throw new ImageProblem("This image is damaged: it has no size.");
  const {width, height} = size;
  if (width > MOST_SIDE || height > MOST_SIDE || width * height > MOST_PIXELS) {
    throw new ImageProblem(`This image is too large: ${width} x ${height} pixels. At most ${MOST_PIXELS / 1e6} million are taken, and ${MOST_SIDE.toLocaleString("en")} on a side.`);
  }
  if (Math.max(width, height) > 200 * Math.min(width, height)) throw new ImageProblem("This image is too narrow: one side is more than 200 times the other.");
  return {type, width, height};
}

/** How much of the end of a file is read, to see whether it is all there. */
export const TAIL_BYTES = 1024 * 1024;

// Where the picture of a JPEG starts, behind the previews that cameras put in front of it.
function scanStart(bytes: Uint8Array, view: DataView): number {
  for (let at = 2; at + 4 < bytes.length && bytes[at] === 0xff;) {
    if (bytes[at + 1] === 0xff) { at++; continue; }
    if (bytes[at + 1] === 0xda) return at;
    at += 2 + Math.max(2, view.getUint16(at + 2));
  }
  return Infinity;
}

/** Whether a file ends where it should. Browsers draw what there is of a file that was cut off, and the engine would not know either, because it gets a new one. */
export function isWhole(type: ImageType, {head, tail, size}: {head: Uint8Array; tail: Uint8Array; size: number}): boolean {
  const view = new DataView(head.buffer, head.byteOffset, head.byteLength), start = size - tail.length;
  if (type === "image/webp") return view.getUint32(4, true) + 8 <= size;
  let end = tail.length - 1;
  if (type === "image/gif") {
    while (end > 0 && tail[end] === 0) end--;
    return tail[end] === 0x3b;
  }
  const [a, b] = type === "image/png" ? [0x49, 0x45] : [0xff, 0xd9], from = type === "image/png" ? 0 : scanStart(head, view);
  // Some cameras write more behind the end.
  for (let at = tail.length - 2; at >= 0 && start + at > from; at--) if (tail[at] === a && tail[at + 1] === b && (b === 0xd9 || (tail[at + 2] === 0x4e && tail[at + 3] === 0x44))) return true;
  return false;
}

// To the next whole number, and to an even one from the middle, as in Python.
const round = (value: number) => (value % 1 === 0.5 ? 2 * Math.round(value / 2) : Math.round(value));

// The size that the engine works with, if it took at most so many pixels.
function worked({width, height}: Size, most: number): Size {
  const pixels = width * height, to = (side: number, how: (value: number) => number, by = 1) => how(side / by / CELL) * CELL;
  const [w, h] = [to(width, round), to(height, round)];
  if (w * h > most) { const by = Math.sqrt(pixels / most); return {width: Math.max(CELL, to(width, Math.floor, by)), height: Math.max(CELL, to(height, Math.floor, by))}; }
  if (w * h < LEAST) { const by = Math.sqrt(LEAST / pixels); return {width: Math.ceil(width * by / CELL) * CELL, height: Math.ceil(height * by / CELL) * CELL}; }
  return {width: w, height: h};
}

/** How many tokens of the context an image of this size takes. */
export function tokensOf(size: Size): number {
  const {width, height} = worked(size, MOST);
  return (width * height) / (CELL * CELL);
}

/** The size in which an image is sent. A larger one gets the size that the engine would work with, so that it is resized only once. */
export function sentSize(size: Size, original: boolean): Size {
  const most = original ? MOST : SHRUNK;
  return tokensOf(size) * CELL * CELL <= most && size.width * size.height <= most * 1.05 ? size : worked(size, most);
}
