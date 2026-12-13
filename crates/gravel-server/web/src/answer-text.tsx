// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// Makes elements of the tree that the Markdown parser makes of an answer. Text is only ever a child, so that it stays text.

import {createElement, memo, useLayoutEffect, useMemo, useRef} from "react";
import type {ReactNode} from "react";

import {highlight} from "./highlight.ts";
import {ELEMENTS, parse, safeUrl} from "./markdown.ts";
import type {ElementNode, MathNode, Node} from "./markdown.ts";
import {draw} from "./math.ts";
import {CopyButton} from "./parts.tsx";

function CodeBlock({lang = "", text = ""}: ElementNode) {
  const name = lang.split(/\s/)[0];
  return (
    <div className="code">
      <div className="code-head"><span>{name || "text"}</span><CopyButton title="Copy the code" text={text}/></div>
      <pre tabIndex={0}><code>{highlight(text, name).map((piece, index) => (
        typeof piece === "string" ? piece : <span key={index} className={`code-${piece.kind}`}>{piece.text}</span>))}</code></pre>
    </div>
  );
}

// KaTeX fills the element, so React puts nothing into it.
function Formula({raw, source, display}: MathNode) {
  const place = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const element = place.current!;
    element.textContent = raw;
    draw(element, {source, display});
  }, [raw, source, display]);
  return <span className={display ? "math-display" : "math"} ref={place}/>;
}

function build(node: Node): ReactNode {
  if (typeof node === "string") return node;
  if (node.tag === "math") return <Formula key={(node as MathNode).raw} {...node as MathNode}/>;
  const element = node as ElementNode;
  if (element.tag === "code") return <CodeBlock {...element}/>;
  const children = element.children.map(build);
  if (element.tag === "a") {
    const href = safeUrl(element.href ?? "");
    if (!href) return element.href;
    return createElement("a", {href, title: href, target: "_blank", rel: "noopener noreferrer nofollow"}, ...children);
  }
  if (!ELEMENTS.has(element.tag)) throw new Error(`unexpected element ${element.tag}`);
  const start = element.start !== undefined && element.start > 1 ? {start: element.start} : null;
  // A wide table scrolls by itself.
  if (element.tag === "table") return <div className="table-frame" tabIndex={0}><table>{...children}</table></div>;
  return createElement(element.tag === "codespan" ? "code" : element.tag, start, ...children);
}

// A block is only made again if it changed. While an answer is written, that is the last one, so that a selection in the others
// survives and a long answer costs no more than a short one.
const Block = memo(({node}: {node: Node; shape: string}) => build(node), (before, after) => before.shape === after.shape);

export const AnswerText = memo(({text}: {text: string}) => {
  const nodes = useMemo(() => parse(text), [text]);
  return nodes.map((node, index) => <Block key={index} node={node} shape={JSON.stringify(node)}/>);
});
