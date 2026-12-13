// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// Markdown, after the parser in `terminal/serve/web/app.js` of Strata (https://github.com/Niko1221/Strata, commit 7db50583).
// Changed for Gravel: that one makes HTML text. This one makes a tree of plain objects, and `build` makes elements of it, so
// that nothing the model writes is ever read as HTML. Lists and quotes can hold other blocks.
//
// A node is a string or {tag, children, ...}. Three tags are not elements: "code" (a block with `text` and `lang`), "math"
// (a formula with `source`, `display` and `raw`) and "a", whose `href` was checked.

import {mark, restore, splitMarked} from "./math.js";

// How deep lists, quotes and emphasis may go. The rest is shown as it was written.
const MAX_DEPTH = 12;

// The elements that the parser makes. `build` refuses all others.
const ELEMENTS = new Set(["p", "br", "hr", "h3", "h4", "h5", "ul", "ol", "li", "blockquote", "table", "thead", "tbody", "tr",
  "th", "td", "strong", "em", "del", "codespan"]);

// No pattern may try two ways to share the same characters: a long line would then take the square of its length.
const FENCE = /^ {0,3}(`{3,}(?!`)|~{3,}(?!~))([^`\n]*)$/;
const HEADING = /^ {0,3}(#{1,6})[ \t]+([^\n]*)$/;
const RULE = /^ {0,3}([-*_])[ \t]*(?:\1[ \t]*){2,}$/;
const ITEM = /^( *)([-*+]|\d{1,9}[.)])( +)(?=\S)/;
const EMPTY_ITEM = /^( *)([-*+]|\d{1,9}[.)]) *$/;
const ROW = /^ {0,3}\|.*\| *$/;
const DIVIDER_CELL = /^ *:?-+:? *$/;

// The address of a link, or null if the page must not link to it.
export function safeUrl(text) {
  let url;
  try { url = new URL(text); } catch { return null; }
  return ["http:", "https:", "mailto:"].includes(url.protocol) ? url.href : null;
}

// Parses the text of an answer.
export function parse(text) {
  const {marked, formulas} = mark(text.replace(/\r\n?/g, "\n"));
  return blocks(marked.split("\n"), {formulas, depth: 0});
}

const indentOf = (line) => line.length - line.trimStart().length;
const expand = (line) => line.replace(/^[ \t]+/, (space) => space.replaceAll("\t", "    "));

const count = (text, c) => text.split(c).length - 1;

// Whether a line is the one between the head and the body of a table.
function isDivider(line) {
  return indentOf(line) <= 3 && line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").every((cell) => DIVIDER_CELL.test(cell));
}

// The text of a heading without the marks that may end it.
function headingText(text) {
  const whole = text.trimEnd();
  let end = whole.length;
  while (whole[end - 1] === "#") end--;
  return end > 0 && end < whole.length && /[ \t]/.test(whole[end - 1]) ? whole.slice(0, end).trimEnd() : whole;
}

function startsBlock(line) {
  return FENCE.test(line) || HEADING.test(line) || RULE.test(line) || ITEM.test(line) || /^ {0,3}>/.test(line);
}

function blocks(lines, context) {
  const out = [];
  if (context.depth > MAX_DEPTH) return [{tag: "p", children: [restore(lines.join("\n"), context.formulas)]}];
  let paragraph = [];
  const flush = () => {
    if (paragraph.length) out.push({tag: "p", children: inline(paragraph.join("\n"), context)});
    paragraph = [];
  };
  for (let i = 0; i < lines.length;) {
    const line = expand(lines[i]);
    let m;
    if (!line.trim()) { flush(); i++; continue; }
    if ((m = FENCE.exec(line))) {
      flush();
      i = fence(lines, i + 1, {marker: m[1], lang: m[2].trim(), indent: indentOf(line), out, context});
      continue;
    }
    if ((m = HEADING.exec(line))) {
      flush();
      const level = m[1].length;
      const children = inline(headingText(m[2]), context);
      out.push({tag: level < 3 ? "h3" : level === 3 ? "h4" : "h5", children});
      i++;
      continue;
    }
    if (RULE.test(line)) { flush(); out.push({tag: "hr", children: []}); i++; continue; }
    if (/^ {0,3}>/.test(line)) {
      flush();
      const quoted = [];
      while (i < lines.length && /^ {0,3}>/.test(lines[i])) quoted.push(lines[i++].replace(/^ {0,3}> ?/, ""));
      out.push({tag: "blockquote", children: blocks(quoted, {...context, depth: context.depth + 1})});
      continue;
    }
    if (ROW.test(line) && i + 1 < lines.length && isDivider(lines[i + 1])) {
      flush();
      i = table(lines, i, {out, context});
      continue;
    }
    if (ITEM.test(line) || (!paragraph.length && EMPTY_ITEM.test(line))) {
      flush();
      i = list(lines, i, {out, context});
      continue;
    }
    paragraph.push(line.trimStart());
    i++;
  }
  flush();
  return out;
}

// Reads a code block from its first line on. Returns the line after it.
function fence(lines, start, {marker, lang, indent, out, context}) {
  const text = [];
  const strip = new RegExp(`^ {0,${indent}}`);
  let i = start, closed = false;
  while (i < lines.length && !closed) {
    const line = lines[i++];
    const trimmed = line.trim();
    closed = trimmed.length >= marker.length && trimmed === marker[0].repeat(trimmed.length) && indentOf(line) <= indent + 3;
    if (!closed) text.push(line.replace(strip, ""));
  }
  out.push({tag: "code", lang, text: restore(text.join("\n"), context.formulas), children: []});
  return i;
}

function cells(row, context) {
  const inner = row.trim().replace(/^\|/, "").replace(/\|$/, "");
  return inner.split(/(?<!\\)\|/).map((cell) => inline(cell.trim().replaceAll("\\|", "|"), context));
}

function table(lines, start, {out, context}) {
  const row = (line, tag) => ({tag: "tr", children: cells(line, context).map((children) => ({tag, children}))});
  const head = {tag: "thead", children: [row(lines[start], "th")]};
  const body = {tag: "tbody", children: []};
  let i = start + 2;
  while (i < lines.length && ROW.test(lines[i])) body.children.push(row(lines[i++], "td"));
  out.push({tag: "table", children: [head, body]});
  return i;
}

// Reads a list. The lines of an item are those indented under it, and the lines of its paragraph.
function list(lines, start, {out, context}) {
  const first = ITEM.exec(expand(lines[start])) || EMPTY_ITEM.exec(expand(lines[start]));
  const ordered = /\d/.test(first[2]), base = first[1].length;
  const items = [];
  let i = start, loose = false;
  while (i < lines.length) {
    const line = expand(lines[i]);
    const m = ITEM.exec(line) || EMPTY_ITEM.exec(line);
    if (!m || RULE.test(line) || /\d/.test(m[2]) !== ordered || m[1].length > base + 3 || m[1].length < base) break;
    const own = [line.slice(m[0].length)];
    const inner = m[1].length + 2;
    let blank = false;
    for (i++; i < lines.length; i++) {
      const next = expand(lines[i]);
      if (!next.trim()) { blank = true; own.push(""); continue; }
      const indent = indentOf(next);
      if (indent < inner && (blank || startsBlock(next))) break;
      if (blank && indent >= inner) loose ||= !ITEM.test(next);
      // As it was written where that is possible, because tabs matter in code.
      const cut = Math.min(indent, m[0].length);
      own.push((lines[i].startsWith(" ".repeat(cut)) ? lines[i] : next).slice(cut));
      blank = false;
    }
    items.push(blocks(own, {...context, depth: context.depth + 1}));
    const following = blank && i < lines.length ? ITEM.exec(expand(lines[i])) : null;
    if (following && /\d/.test(following[2]) === ordered) loose = true;
  }
  const tight = (nodes) => nodes.flatMap((node) => (node.tag === "p" ? node.children : [node]));
  const children = items.map((nodes) => ({tag: "li", children: loose ? nodes : tight(nodes)}));
  out.push(ordered ? {tag: "ol", start: parseInt(first[2], 10), children} : {tag: "ul", children});
  return i;
}

const word = (c) => c !== undefined && /[\p{L}\p{N}_]/u.test(c);
const space = (c) => c === undefined || /\s/.test(c);

// Parses the text of one block. It looks at every character once, apart from bounded searches ahead.
function inline(text, context) {
  const frames = [{marker: "", children: []}];
  let plain = "", lost = new Set();
  const top = () => frames[frames.length - 1];
  const flush = () => {
    if (plain) top().children.push(plain);
    plain = "";
  };
  const add = (node) => { flush(); top().children.push(node); };
  // An opening without an end is only text.
  const collapse = () => { const {marker, children} = frames.pop(); top().children.push(marker, ...children); };
  const close = (marker) => {
    flush();
    while (top().marker !== marker) collapse();
    const {children} = frames.pop();
    top().children.push({tag: marker === "~~" ? "del" : marker.length === 2 ? "strong" : "em", children});
  };
  for (let i = 0; i < text.length;) {
    const c = text[i];
    if (c === "\n") { plain = plain.trimEnd(); add({tag: "br", children: []}); i++; continue; }
    if (c === "\\" && /[!-/:-@[-`{-~]/.test(text[i + 1] || "")) { plain += text[i + 1]; i += 2; continue; }
    if (c === "`") {
      const ticks = /^`+/.exec(text.slice(i, i + 100))[0];
      const end = lost.has(ticks) ? -1 : closingTicks(text, i + ticks.length, ticks);
      if (end < 0) { lost.add(ticks); plain += ticks; i += ticks.length; continue; }
      let code = text.slice(i + ticks.length, end).replaceAll("\n", " ");
      if (code.startsWith(" ") && code.endsWith(" ") && code.trim()) code = code.slice(1, -1);
      add({tag: "codespan", children: [restore(code, context.formulas)]});
      i = end + ticks.length;
      continue;
    }
    if (c === "[" || (c === "!" && text[i + 1] === "[")) {
      const link = context.inLink ? null : readLink(text, c === "!" ? i + 1 : i, context);
      if (link) { add(link.node); i = link.end; continue; }
    }
    if (c === "<") {
      const m = /^<(?:(br) ?\/?|(https?:[^\s<>]{1,2000}))>/i.exec(text.slice(i, i + 2010));
      const href = m && m[2] && !context.inLink ? safeUrl(m[2]) : null;
      if (m && m[1]) { add({tag: "br", children: []}); i += m[0].length; continue; }
      if (href) { add({tag: "a", href, children: [m[2]]}); i += m[0].length; continue; }
    }
    if (c === "h" && !context.inLink && !word(text[i - 1])) {
      const m = /^https?:\/\/[^\s<>"`]{1,2000}/.exec(text.slice(i, i + 2010));
      const shown = m && bareUrl(m[0]);
      const href = shown && safeUrl(shown);
      if (href) { add({tag: "a", href, children: [shown]}); i += shown.length; continue; }
    }
    if (c === "*" || c === "_" || (c === "~" && text[i + 1] === "~")) {
      const double = text[i + 1] === c;
      const open = top().marker;
      let marker = double ? c + c : c;
      // "***" closes the innermost first.
      if (open && text.startsWith(open, i) && open.length < marker.length && text[i + 2] === c) marker = open;
      const before = text[i - 1], after = text[i + marker.length];
      const joined = c === "_" || marker === "*";
      const mayClose = !space(before) && !(joined && word(after)) && frames.some((frame) => frame.marker === marker);
      const mayOpen = !space(after) && !(joined && word(before)) && frames.length <= MAX_DEPTH;
      i += marker.length;
      if (mayClose) { close(marker); continue; }
      if (mayOpen) { flush(); frames.push({marker, children: []}); continue; }
      plain += marker;
      continue;
    }
    plain += c;
    i++;
  }
  flush();
  while (frames.length > 1) collapse();
  return formulasIn(frames[0].children, context.formulas);
}

function closingTicks(text, from, ticks) {
  let end = text.indexOf(ticks, from);
  while (end >= 0 && text[end + ticks.length] === "`") {
    while (text[end] === "`") end++;
    end = text.indexOf(ticks, end);
  }
  return end;
}

// Reads [text](address) or an image, which only becomes a link: loading it would tell its server about the reader.
function readLink(text, open, context) {
  const ahead = text.slice(open, open + 4000);
  const m = /^\[((?:[^[\]\\\n]|\\.|\[[^[\]\n]{0,200}\]){0,1000})\]\(\s{0,9}<?([^\s<>]{1,2000}?)>?(?:\s{1,9}["'(][^\n]{0,300}?["')])?\s{0,9}\)/.exec(ahead);
  if (!m) return null;
  // An address may hold pairs of parentheses, as those of Wikipedia do.
  let address = m[2], length = m[0].length;
  let unclosed = count(address, "(") - count(address, ")");
  while (unclosed > 0 && /^[^\s()]{0,200}\)/.test(ahead.slice(length))) {
    const more = ahead.slice(length).indexOf(")") + 1;
    address += `)${ahead.slice(length, length + more - 1)}`;
    length += more;
    unclosed--;
  }
  const href = safeUrl(address);
  if (!href) return null;
  return {node: {tag: "a", href, children: inline(m[1] || address, {...context, inLink: true})}, end: open + length};
}

// An address in running text ends before the punctuation of the sentence.
function bareUrl(url) {
  let end = url.length, unopened = count(url, ")") - count(url, "(");
  for (;;) {
    const c = url[end - 1];
    const unpaired = c === ")" && unopened > 0;
    if (!unpaired && !/[.,;:!?'*_~\]]/.test(c)) return url.slice(0, end);
    if (unpaired) unopened--;
    end--;
  }
}

function formulasIn(nodes, formulas) {
  return nodes.flatMap((node) => (typeof node === "string" ? splitMarked(node, formulas)
    : node.tag === "codespan" ? [node] : [{...node, children: formulasIn(node.children, formulas)}]));
}

// Makes an element of a node. `special` makes those of "code" and "math".
export function build(node, special) {
  if (typeof node === "string") return document.createTextNode(node);
  if (special[node.tag]) return special[node.tag](node);
  let element;
  if (node.tag === "a") {
    const href = safeUrl(node.href);
    if (!href) return document.createTextNode(node.href);
    element = document.createElement("a");
    element.href = href;
    element.title = href;
    element.target = "_blank";
    element.rel = "noopener noreferrer nofollow";
  } else {
    if (!ELEMENTS.has(node.tag)) throw new Error(`unexpected element ${node.tag}`);
    element = document.createElement(node.tag === "codespan" ? "code" : node.tag);
    if (node.start > 1) element.start = node.start;
  }
  element.append(...node.children.map((child) => build(child, special)));
  return element;
}

// Shows an answer in an element. Blocks that are as before stay, so that a selection in them survives while more arrives.
export function show(container, text, special) {
  const nodes = parse(text);
  const keys = nodes.map((node) => JSON.stringify(node));
  const before = container.shownKeys || [];
  let same = 0;
  while (same < keys.length && keys[same] === before[same]) same++;
  while (container.childNodes.length > same) container.lastChild.remove();
  container.append(...nodes.slice(same).map((node) => build(node, special)));
  container.shownKeys = keys;
}
