// Builds the scripts of the page: `npm run build` in this directory does it from the lockfile, with a check of the types.
// The results in `dist` are committed, so that `cargo build` needs neither Node nor a network. `src/web.rs` embeds them.

import {readFile, readdir} from "node:fs/promises";

import {build} from "esbuild";

process.chdir(import.meta.dirname);

// What the scripts were made of. A test in `src/web.rs` computes the same, so that a change without a build is noticed.
async function sourceHash() {
  const names = [...(await readdir("src")).map((name) => `src/${name}`), "build.mjs", "package-lock.json"].sort();
  let hash = 0xcbf29ce484222325n;
  for (const name of names) {
    for (const byte of [...Buffer.from(`${name}\n`), ...await readFile(name)]) hash = ((hash ^ BigInt(byte)) * 0x100000001b3n) & 0xffffffffffffffffn;
  }
  return hash.toString(16).padStart(16, "0");
}

const NOTICE = `/*! The web page of Gravel. MIT licence. Built from crates/gravel-server/web/src, sources ${await sourceHash()}
 * Copyright (c) 2026 The Gravel Engine contributors
 * Copyright (c) 2026 Niko1221 and the Strata contributors (parts of the page, see licenses/strata.txt)
 * Copyright (c) Meta Platforms, Inc. and affiliates (React, see licenses/react.txt)
 */`;

const common = {
  bundle: true,
  minify: true,
  charset: "utf8",
  target: ["es2022"],
  legalComments: "none",
  define: {"process.env.NODE_ENV": "\"production\""},
  logLevel: "info",
};
await build({...common, entryPoints: ["src/main.tsx"], outfile: "dist/app.js", format: "esm", jsx: "automatic", banner: {js: NOTICE}});
await build({...common, entryPoints: ["src/theme.ts"], outfile: "dist/theme.js", format: "iife"});
