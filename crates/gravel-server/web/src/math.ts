// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// Formulas in answers, after `terminal/serve/web/math.js` and `math-adapter.js` of Strata (https://github.com/Niko1221/Strata,
// commit 7db50583), where they came from pull requests #2972 and #2974 by CC-David-CC. Changed for Gravel: the formulas go
// through the Markdown tree instead of HTML text, the search is bounded, and KaTeX makes MathML only, which browsers draw
// themselves. So none of KaTeX's fonts and style sheets are needed.
//
// The text of a message stays as the model wrote it. A formula that cannot be drawn is shown as its source.

import type {MathNode, Node} from "./markdown.ts";

/** A formula and the text that it came from. */
export interface Formula {
  source: string;
  display: boolean;
  raw: string;
}
type Part = {raw: string; source?: undefined} | Formula;

const KATEX = {output: "mathml", trust: false, throwOnError: true, strict: "ignore", maxExpand: 1000, maxSize: 20};

// Longer ones are not drawn.
const MAX_SOURCE = 16384;

// A formula's place in the text: its number between two characters of the private use area.
const OPEN = "", CLOSE = "";

// Splits a text into {raw} and {source, display, raw}. \( \) and $x$ are formulas in a line, \[ \] and $$ $$ are on their own.
// Code, the addresses of links and prices ($5 and $10) are not formulas, and neither is one without an end.
export function split(text: string): Part[] {
  const parts: Part[] = [], missing = new Set<string | number>();
  let start = 0, i = 0;
  while (i < text.length) {
    const c = text[i];
    if ((c === "`" || c === "~" || c === " ") && (i === 0 || text[i - 1] === "\n")) {
      const fence = /^ *(`{3,}|~{3,})[^`\n]*(?:\n|$)/.exec(text.slice(i, i + 300));
      if (fence) {
        const end = new RegExp(`^ *${fence[1][0]}{${fence[1].length},}[ \\t]*$`, "m");
        const body = text.slice(i + fence[0].length);
        const m = end.exec(body);
        i = m ? i + fence[0].length + m.index + m[0].length : text.length;
        continue;
      }
    }
    if (c === "`") {
      let n = 1;
      while (text[i + n] === "`") n++;
      i = missing.has(n) ? i + n : skipSpan(text, i, n, missing);
      continue;
    }
    if (c === "]" && text.startsWith("](", i)) {
      const end = text.indexOf(")", i);
      i = end < 0 || end > i + 2000 ? i + 2 : end + 1;
      continue;
    }
    const found = c === "\\" || c === "$" ? formula(text, i, missing) : null;
    if (!found) { i += c === "\\" ? 2 : 1; continue; }
    if (start < i) parts.push({raw: text.slice(start, i)});
    parts.push(found.part);
    start = i = found.end;
  }
  if (start < text.length) parts.push({raw: text.slice(start)});
  return parts;
}

// Where a code span ends, or the place after its opening if it does not.
function skipSpan(text: string, i: number, n: number, missing: Set<string | number>) {
  const ticks = "`".repeat(n);
  let end = text.indexOf(ticks, i + n);
  while (end >= 0 && text[end + n] === "`") {
    while (text[end] === "`") end++;
    end = text.indexOf(ticks, end);
  }
  if (end < 0) { missing.add(n); return i + n; }
  return end + n;
}

function escaped(text: string, i: number) {
  let n = 0;
  while (i > 0 && text[--i] === "\\" && n < 100) n++;
  return n % 2 === 1;
}

// The formula that starts here, if one does.
function formula(text: string, i: number, missing: Set<string | number>): {part: Formula; end: number} | null {
  const two = text.slice(i, i + 2);
  const close = ({"\\(": "\\)", "\\[": "\\]", "$$": "$$"} as Record<string, string>)[two];
  if (close) {
    if (missing.has(close)) return null;
    let end = text.indexOf(close, i + 2);
    while (end >= 0 && escaped(text, end)) end = text.indexOf(close, end + 1);
    if (end < 0) { missing.add(close); return null; }
    const source = text.slice(i + 2, end);
    if (!source.trim()) return null;
    return {part: {source, display: two !== "\\(", raw: text.slice(i, end + 2)}, end: end + 2};
  }
  if (text[i] !== "$" || /\s/.test(text[i + 1] || " ")) return null;
  // Within a line and without a dollar sign inside, so the first one that is not escaped decides.
  const ahead = text.slice(i + 1, i + 2000).split("\n", 1)[0];
  const m = /^((?:[^$\\]|\\.)+)\$(?![\d$])/.exec(ahead);
  if (!m || /\s$/.test(m[1]) || /^\d[\d,.]*(?:\s*[A-Za-z]|\s*$)/.test(m[1])) return null;
  return {part: {source: m[1], display: false, raw: `$${m[1]}$`}, end: i + m[1].length + 2};
}

// Puts marks in place of the formulas, which Markdown then leaves alone.
export function mark(text: string): {marked: string; formulas: Formula[]} {
  const formulas: Formula[] = [];
  const marked = split(text.replace(/[]/g, "�")).map((part) => {
    if (part.source === undefined) return part.raw;
    formulas.push(part);
    return `${OPEN}${formulas.length - 1}${CLOSE}`;
  });
  return {marked: marked.join(""), formulas};
}

const MARK = /(\d+)/g;

// The text as it was before `mark`.
export function restore(text: string, formulas: Formula[]) {
  return text.replace(MARK, (_, number: string) => formulas[+number].raw);
}

// Splits a marked text into strings and nodes of formulas.
export function splitMarked(text: string, formulas: Formula[]): Node[] {
  return text.split(MARK).map((part, index) => (index % 2 ? {tag: "math", ...formulas[+part], children: []} as MathNode : part))
    .filter((part) => part !== "");
}

interface Engine {
  render(source: string, into: Element, options: object): void;
}
let katex: Promise<Engine> | null = null;
const drawn = new Map<string, Element>();

// Draws a formula into an element that holds its source. KaTeX is loaded with the first one.
export function draw(element: Element, {source, display}: {source: string; display: boolean}) {
  if (source.length > MAX_SOURCE) return;
  const key = `${display ? "d" : "i"}${source}`;
  const known = drawn.get(key);
  if (known) { element.replaceChildren(known.cloneNode(true)); return; }
  // It is made for a script element. As a module, it finds `self` and puts itself there.
  // The path is a variable, so that nobody looks for types there.
  const path = "./vendor/katex-0.19.0.min.js";
  katex ||= import(path).then(() => (globalThis as unknown as {katex: Engine}).katex);
  katex.then((engine) => {
    const box = document.createElement("span");
    engine.render(source, box, {...KATEX, displayMode: display, macros: {}});
    const result = box.querySelector("math")!;
    if (drawn.size >= 256) drawn.delete(drawn.keys().next().value!);
    drawn.set(key, result);
    element.replaceChildren(result.cloneNode(true));
  }).catch(() => { element.classList.add("math-source"); });
}
