// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// Makes the image that is sent of the one that the reader chose. It is always drawn and written anew, also in its original size. So it is upright, a GIF has one
// picture, and nothing is left of what cameras write into files, such as the place where a photo was taken.

import {HEADER_BYTES, ImageProblem, MOST_FILE, TAIL_BYTES, isWhole, readHeader, sentSize, tokensOf} from "./images.ts";
import type {Size} from "./images.ts";
import type {ImageInfo} from "./types.ts";

// Drawings and text stay exact as a PNG, if that is not larger than this.
const MOST_PNG = 4 * 1024 * 1024;
const QUALITY = 0.92;

function canvasOf({width, height}: Size): CanvasRenderingContext2D {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context) throw new ImageProblem("This browser has no memory for an image of this size.");
  context.imageSmoothingQuality = "high";
  return context;
}

// Some browsers give pages noise instead of what they drew, against tracking. The model would see that noise.
function checkCanvas() {
  const context = canvasOf({width: 8, height: 8});
  context.fillStyle = "#4080c0";
  context.fillRect(0, 0, 8, 8);
  const {data} = context.getImageData(0, 0, 8, 8);
  if (data.some((value, index) => Math.abs(value - [0x40, 0x80, 0xc0, 0xff][index % 4]) > 4)) {
    throw new ImageProblem("This browser changes images that a page works with, to protect you from tracking. Allow this page to use them (\"canvas\") and try again.");
  }
}

const encode = (canvas: HTMLCanvasElement, type: string) => new Promise<Blob>((resolve, reject) => {
  canvas.toBlob((blob) => (blob?.type === type ? resolve(blob) : reject(new ImageProblem("This browser could not write the image."))), type, QUALITY);
});

export interface Prepared {
  blob: Blob;
  image: Omit<ImageInfo, "id">;
}

/** Makes the image to send. Fails with an `ImageProblem` for everything that is the file's fault. */
export async function prepare(file: Blob, original: boolean): Promise<Prepared> {
  if (file.size > MOST_FILE) throw new ImageProblem(`This file is too large: at most ${MOST_FILE / 1024 / 1024} MiB are taken.`);
  const read = async (part: Blob) => new Uint8Array(await part.arrayBuffer());
  const head = await read(file.slice(0, HEADER_BYTES)), {type} = readHeader(head);
  if (!isWhole(type, {head, tail: await read(file.slice(Math.max(0, file.size - TAIL_BYTES))), size: file.size})) throw new ImageProblem("This image is damaged: its end is missing.");
  checkCanvas();
  // The decoder gets the type that the content has. It turns photos upright.
  const picture = await createImageBitmap(file.slice(0, file.size, type)).catch(() => { throw new ImageProblem("This image is damaged, or this browser cannot read it."); });
  const from: Size = {width: picture.width, height: picture.height}, to = sentSize(from, original);
  let drawn: CanvasImageSource = picture, size = from, context = null as CanvasRenderingContext2D | null;
  const step = (next: Size) => {
    const target = canvasOf(next);
    target.drawImage(drawn, 0, 0, next.width, next.height);
    if (context) context.canvas.width = 0; else picture.close();
    context = target;
    drawn = target.canvas;
    size = next;
  };
  // By halves, because a browser looks at few pixels when it makes an image much smaller.
  while (size.width >= 2 * to.width && size.height >= 2 * to.height) step({width: Math.ceil(size.width / 2), height: Math.ceil(size.height / 2)});
  if (!context || size.width !== to.width || size.height !== to.height) step(to);
  const {canvas} = context!;
  let blob = type === "image/jpeg" ? null : await encode(canvas, "image/png");
  if (!blob || blob.size > MOST_PNG) {
    // A JPEG has no transparency. The engine puts it onto white as well.
    context!.globalCompositeOperation = "destination-over";
    context!.fillStyle = "#ffffff";
    context!.fillRect(0, 0, to.width, to.height);
    blob = await encode(canvas, "image/jpeg");
  }
  canvas.width = 0;
  const isShrunk = to.width * to.height < from.width * from.height;
  return {blob, image: {type: blob.type, width: to.width, height: to.height, bytes: blob.size, tokens: tokensOf(to), ...(isShrunk ? {from: [from.width, from.height]} : {}),
    ...(type === "image/gif" ? {firstFrame: true} : {})}};
}

/** The image as it goes to the server. The same image always gives the same text. */
export const dataUrl = (blob: Blob) => new Promise<string>((resolve, reject) => {
  const reader = new FileReader();
  reader.onload = () => resolve(reader.result as string);
  reader.onerror = () => reject(reader.error);
  reader.readAsDataURL(blob);
});
