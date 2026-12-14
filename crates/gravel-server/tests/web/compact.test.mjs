// Compaction without a page: what is sent before and after it, the count of the context, and chats from before it: `node --test compact.test.mjs`.

import assert from "node:assert/strict";
import {describe, it} from "node:test";

import {
  SUMMARIZE, SUMMARY_INTRO, cannotCompact, contextUse, continued, earlierCount, imagesOf, readChat, requestBody, requestMessages, retry, sentMessages, summaryBody,
} from "../../web/src/history.ts";

const user = (text, rest = {}) => ({role: "user", text, ...rest});
const answer = (text, rest = {}) => ({role: "assistant", text, reasoning: "", ...rest});
const figures = (context, contextLength = 4096) => ({requests: 1, prompt: context - 10, cached: 0, output: 10, reasoning: 0, context, contextLength, timed: 0, seconds: 0, wait: 0, ran: 0, ranMs: 0});
const image = (id) => ({id, type: "image/png", width: 32, height: 32, bytes: 100, tokens: 4});
const settings = {effort: "high", temperature: 0.5, top_p: null, top_k: null, max_tokens: null, show_reasoning: true};
const summary = (text, counts = {before: 3000, after: 120, whole: 4096}) => user(text, {summary: counts});

// Two turns, the first with an image, then a compaction and a turn after it.
const earlier = [user("What is a crate?", {images: [image("a")]}), answer("A package.", {figures: figures(1500)}), user("And a module?"), answer("A part of one.", {figures: figures(3000)})];
const compacted = [...earlier, summary("We talked about crates and modules."), user("And a workspace?", {images: [image("b")]}), answer("Several crates.", {figures: figures(400)})];

describe("chats from before compaction", () => {
  it("send everything, as before", () => {
    assert.deepEqual(sentMessages(earlier), earlier);
    assert.equal(earlierCount(earlier), 0);
    assert.deepEqual(requestMessages(earlier).map(({role, content}) => [role, content]), [
      ["user", [{type: "text", text: "[An image was here that is not available any more.]"}, {type: "text", text: "What is a crate?"}]],
      ["assistant", "A package."], ["user", "And a module?"], ["assistant", "A part of one."],
    ]);
    assert.deepEqual(imagesOf(earlier).map(({id}) => id), ["a"]);
  });
  it("are read as they were written, without a summary", () => {
    const chat = {id: "c1", title: "", time: 5, messages: earlier.map((message) => (message.role === "user" ? {reasoning: "", ...message} : message))};
    const read = readChat(structuredClone(chat));
    assert.deepEqual(read, chat);
    assert.ok(read.messages.every((message) => !("summary" in message)));
    assert.deepEqual(contextUse(read.messages), {used: 3000, whole: 4096});
  });
});

describe("a compacted chat", () => {
  it("sends the summary first, said to be one, then only what came after it", () => {
    const sent = requestMessages(compacted, ({id}) => `data:${id}`);
    assert.deepEqual(sent, [
      {role: "user", content: `${SUMMARY_INTRO}\n\nWe talked about crates and modules.`},
      {role: "user", content: [{type: "image_url", image_url: {url: "data:b"}}, {type: "text", text: "And a workspace?"}]},
      {role: "assistant", content: "Several crates."},
    ]);
    assert.equal(earlierCount(compacted), 4);
    assert.deepEqual(requestBody(compacted, {model: "m", settings}).messages, requestMessages(compacted));
  });
  it("sends no image of the turns before the summary", () => {
    assert.deepEqual(imagesOf(compacted).map(({id}) => id), ["b"]);
  });
  it("goes from the last summary, if there were several", () => {
    const again = [...compacted, summary("All about Cargo."), user("Thanks.")];
    assert.deepEqual(requestMessages(again), [{role: "user", content: `${SUMMARY_INTRO}\n\nAll about Cargo.`}, {role: "user", content: "Thanks."}]);
    assert.equal(earlierCount(again), compacted.length);
  });
  it("is cut back to before the summary by asking an earlier question again", () => {
    assert.deepEqual(retry(compacted, 1), earlier.slice(0, 1));
    assert.deepEqual(sentMessages(retry(compacted, 1)), earlier.slice(0, 1));
    // The first answer after the summary goes back to its own question, not to the summary.
    assert.deepEqual(retry(compacted, 6), compacted.slice(0, 6));
    // A summary is no answer to go on from.
    assert.equal(continued(compacted.slice(0, 5)), null);
  });
  it("is kept with its counts, and what is not a count is dropped", () => {
    const chat = {id: "c1", title: "", time: 5, messages: compacted};
    assert.deepEqual(readChat(structuredClone(chat)).messages[4], {reasoning: "", ...compacted[4]});
    const odd = readChat({id: "c1", messages: [user("s", {summary: {before: -1, after: 2.5, whole: 4096, other: 1}}), answer("a", {summary: {before: 1}})]});
    assert.deepEqual(odd.messages[0].summary, {whole: 4096});
    assert.ok(!("summary" in odd.messages[1]));
    assert.ok(!("summary" in readChat({id: "c1", messages: [user("s", {summary: "x"})]}).messages[0]));
  });
});

describe("the count of the context", () => {
  it("is the summary's right after the compaction", () => {
    assert.deepEqual(contextUse(compacted.slice(0, 5)), {used: 120, whole: 4096});
    assert.deepEqual(contextUse([...compacted.slice(0, 5), user("And a workspace?")]), {used: 120, whole: 4096});
  });
  it("is that of the last answer after it, once there is one", () => {
    assert.deepEqual(contextUse(compacted), {used: 400, whole: 4096});
  });
  it("never counts the answers before the summary", () => {
    assert.equal(contextUse([...earlier, summary("s", {before: 3000})]), null);
    assert.equal(contextUse([...earlier, summary("s", {before: 3000, after: 0, whole: 4096})]).used, 0);
  });
});

describe("when a chat can be compacted", () => {
  it("needs two turns", () => {
    assert.match(cannotCompact([]), /two turns/);
    assert.match(cannotCompact(earlier.slice(0, 2)), /two turns/);
    assert.equal(cannotCompact(earlier), "");
  });
  it("does not count what the page wrote for Continue", () => {
    assert.match(cannotCompact([user("a"), answer(""), user("Go on.", {auto: true}), answer("b")]), /two turns/);
  });
  it("counts a summary as a turn", () => {
    assert.match(cannotCompact(compacted.slice(0, 5)), /two turns/);
    assert.equal(cannotCompact(compacted), "");
  });
});

describe("the request for a summary", () => {
  it("is the chat and the instruction, without reasoning, tools or images", () => {
    const body = summaryBody(earlier, {model: "m", settings});
    assert.equal(body.reasoning_effort, "none");
    assert.equal(body.stream, true);
    assert.equal(body.temperature, 0.5);
    assert.ok(!("tools" in body));
    assert.deepEqual(body.messages, [
      {role: "user", content: "[An image was here. It is not part of this request.]\n\nWhat is a crate?"},
      {role: "assistant", content: "A package."}, {role: "user", content: "And a module?"}, {role: "assistant", content: "A part of one."},
      {role: "user", content: SUMMARIZE},
    ]);
    assert.match(SUMMARIZE, /facts.*decisions.*open questions.*code, names/);
  });
  it("starts from an earlier summary, and says how many images were left out", () => {
    const body = summaryBody([...compacted, user("", {images: [image("c"), image("d")]}), answer("Two.")], {model: "m", settings});
    assert.deepEqual(body.messages.map(({content}) => content), [
      `${SUMMARY_INTRO}\n\nWe talked about crates and modules.`, "[An image was here. It is not part of this request.]\n\nAnd a workspace?", "Several crates.",
      "[2 images were here. They are not part of this request.]", "Two.", SUMMARIZE,
    ]);
  });
  it("leaves out a question that the server refused, as every request does", () => {
    const body = summaryBody([...earlier, user("Too long."), answer("", {refused: true, error: "too long"})], {model: "m", settings});
    assert.deepEqual(body.messages.at(-2), {role: "assistant", content: "A part of one."});
  });
  it("does not change the chat", () => {
    const before = structuredClone(compacted);
    summaryBody(compacted, {model: "m", settings});
    assert.deepEqual(compacted, before);
  });
});
