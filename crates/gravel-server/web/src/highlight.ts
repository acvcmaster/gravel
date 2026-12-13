// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// Colours for code: comments, strings, numbers and words that are keywords in some language. It does not know the language's
// grammar, and it does not have to: it only looks at each character once, whatever the text is.

export type Kind = "comment" | "string" | "number" | "word";
export type Piece = string | {kind: Kind; text: string};

// Longer code stays as it is: every piece is an element.
const MOST = 12000;

const KEYWORDS = new Set(("abstract as async await bool boolean break case catch char class const constexpr continue crate def default del do double dyn "
  + "elif else enum except export extends extern false final finally float fn for from func function go if impl implements import in int interface is "
  + "lambda let long loop match mod module move mut namespace new nil none None null nullptr of or and not override package pass private protected pub public "
  + "raise ref return select self Self static struct super switch template this throw throws trait true True False try type typedef typename typeof undefined "
  + "union unsafe unsigned use using var virtual void volatile where while with yield then fi done esac echo local "
  + "SELECT FROM WHERE INSERT INTO VALUES UPDATE SET DELETE CREATE TABLE JOIN LEFT INNER ON GROUP ORDER BY LIMIT AND OR NOT NULL AS").split(" "));

// Languages in which # starts a comment, and those in which -- does.
const HASH = /^(?:py|python|sh|bash|zsh|shell|console|rb|ruby|toml|yaml|yml|make|makefile|dockerfile|r|perl|pl|conf|ini|cmake|nix)$/i;
const DASHES = /^(?:sql|lua|haskell|hs|ada|elm)$/i;
const PLAIN = /^(?:|text|txt|plain|plaintext|markdown|md|diff|log|output|csv)$/i;

/** The pieces of some code, in order. Together they are the code. */
export function highlight(code: string, lang: string): Piece[] {
  if (code.length > MOST || PLAIN.test(lang)) return [code];
  const line = HASH.test(lang) ? "#[^\\n]*" : DASHES.test(lang) ? "--[^\\n]*" : "\\/\\/[^\\n]*|\\/\\*(?:[^*]|\\*(?!\\/))*(?:\\*\\/)?";
  // In Rust, a quote also starts a lifetime.
  const quoted = /^(?:rs|rust)$/i.test(lang) ? "'(?:[^'\\\\\\n]|\\\\[^\\n]{1,9})'" : "'(?:[^'\\\\\\n]|\\\\.){0,200}'";
  // Every alternative starts with another character, and none can end in two ways.
  const token = new RegExp(`(${line})|("(?:[^"\\\\\\n]|\\\\.)*"?|${quoted}|\`(?:[^\`\\\\]|\\\\[^])*\`?)|(\\b\\d[\\w.]*)|([A-Za-z_$][\\w$]*)`, "g");
  const out: Piece[] = [];
  let plain = 0;
  for (const match of code.matchAll(token)) {
    const [text, comment, string, number, word] = match;
    const kind: Kind | null = comment ? "comment" : string ? "string" : number ? "number" : KEYWORDS.has(word) ? "word" : null;
    if (!kind) continue;
    if (match.index > plain) out.push(code.slice(plain, match.index));
    out.push({kind, text});
    plain = match.index + text.length;
  }
  if (plain < code.length) out.push(code.slice(plain));
  return out;
}
