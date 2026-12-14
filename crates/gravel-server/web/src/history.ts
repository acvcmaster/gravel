// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// What can be done with the messages of a chat, without a page or a store, after `terminal/serve/web/history.js` and
// `apiMessages` in `app.js` of Strata (https://github.com/Niko1221/Strata, commit 7db50583), where parts came from pull requests
// #1787 by Scotty-Hudson and #2615 by uppet. Changed for Gravel: earlier answers go back whole, with their reasoning.
//
// With tools, an answer is several messages in a row: each but the last ends with calls.

import {MOST_PIXELS, MOST_SIDE} from "./images.ts";
import {definitions, readArguments} from "./tools.ts";
import type {Answer, Chat, Compaction, Figures, ImageInfo, Message, Question, Settings, Timings, Tools, Usage} from "./types.ts";

const TITLE_LENGTH = 60;
const DAY = 86400000;

export function newChat(now = Date.now(), random = Math.random()): Chat {
  return {id: `c${now.toString(36)}${Math.floor(random * 1e6).toString(36)}`, title: "", time: now, messages: []};
}

// A chat as the browser kept it, or null if it is not one. Whatever else used this address before could have left anything
// there, and one bad record must not keep the page from starting.
const FIGURES: (keyof Figures)[] = ["requests", "prompt", "cached", "output", "reasoning", "context", "contextLength", "timed", "seconds", "wait", "ran", "ranMs"];
type Unknown = Record<string, unknown>;
export function readChat(stored: unknown): Chat | null {
  const value = stored as Unknown | null;
  const isMessage = (message: Unknown | null) => ["user", "assistant"].includes(message?.role as string) && typeof message?.text === "string";
  if (typeof value?.id !== "string" || !Array.isArray(value.messages) || !value.messages.every(isMessage)) return null;
  const pick = (from: Unknown, type: string, names: string[]) => (
    Object.fromEntries(names.filter((name) => typeof from[name] === type).map((name) => [name, from[name]])));
  const list = (items: unknown) => (Array.isArray(items) ? items : []).filter((item): item is Unknown => typeof item === "object" && item !== null);
  const readCalls = (calls: unknown) => list(calls).filter((call) => ["id", "name", "arguments"].every((name) => typeof call[name] === "string")).map((call) => ({
    ...pick(call, "string", ["id", "name", "arguments", "result", "sent", "provider"]),
    // A call that was running when the page closed never ended.
    state: ["done", "failed"].includes(call.state as string) && typeof call.result === "string" ? call.state : "stopped",
    ...(Array.isArray(call.sources) ? {sources: list(call.sources).map((source) => ({title: "", url: "", ...pick(source, "string", ["title", "url"])}))} : {}),
  }));
  const isWhole = (number: unknown, most: number) => Number.isInteger(number) && (number as number) > 0 && (number as number) <= most;
  const isSize = (width: unknown, height: unknown) => isWhole(width, MOST_SIDE) && isWhole(height, MOST_SIDE) && (width as number) * (height as number) <= MOST_PIXELS;
  // An image whose description is broken is left out. Whether the file is still there shows when it is needed.
  const readImages = (images: unknown) => list(images).filter(({id, type, width, height, bytes, tokens}) => (
    typeof id === "string" && ["image/png", "image/jpeg"].includes(type as string) && isSize(width, height) && isWhole(bytes, 2 ** 30) && isWhole(tokens, 16384)))
    .map((image) => ({...pick(image, "string", ["id", "type"]), ...pick(image, "number", ["width", "height", "bytes", "tokens"]), ...pick(image, "boolean", ["firstFrame"]),
      ...(Array.isArray(image.from) && image.from.length === 2 && isSize(image.from[0], image.from[1]) ? {from: image.from} : {})}));
  const isCount = (number: unknown) => Number.isInteger(number) && (number as number) >= 0;
  const readSummary = (summary: object) => Object.fromEntries(Object.entries(summary).filter(([name, number]) => ["before", "after", "whole"].includes(name) && isCount(number)));
  const messages = value.messages.map((message: Unknown) => {
    const images = message.role === "user" ? readImages(message.images) : [];
    const summary = message.role === "user" && typeof message.summary === "object" && message.summary !== null ? readSummary(message.summary) : null;
    const calls = readCalls(message.calls), figures = pick((message.figures ?? {}) as Unknown, "number", FIGURES);
    return {
      reasoning: "",
      ...pick(message, "string", ["role", "text", "reasoning", "error", "stats"]),
      ...pick(message, "number", ["time", "seconds"]),
      ...pick(message, "boolean", ["stopped", "limited", "refused", "auto"]),
      ...(["rounds", "room"].includes(message.noCalls as string) ? {noCalls: message.noCalls} : {}),
      ...(images.length ? {images} : {}),
      ...(calls.length ? {calls} : {}),
      ...(summary ? {summary} : {}),
      // Some of them without the others would show nonsense.
      ...(FIGURES.every((name) => Number.isFinite(figures[name])) ? {figures} : {}),
    };
  });
  return {title: "", time: 0, ...pick(value, "string", ["id", "title"]), ...pick(value, "number", ["time"]), messages} as Chat;
}

// What the list calls a chat: the name that it was given, or the first line of the first question.
export function chatTitle(chat: Chat): string {
  if (chat.title) return chat.title;
  const first = chat.messages.find((message) => message.role === "user");
  return first?.text.trim().split("\n")[0].slice(0, TITLE_LENGTH) || (first?.images?.length ? "Image" : "New chat");
}

export function groupName(time: number, now = Date.now()): string {
  const midnight = new Date(now).setHours(0, 0, 0, 0);
  if (time >= midnight) return "Today";
  if (time >= midnight - DAY) return "Yesterday";
  if (time >= midnight - 7 * DAY) return "Previous 7 days";
  if (time >= midnight - 30 * DAY) return "Previous 30 days";
  return "Older";
}

// The chats whose title or text has the words, the latest first.
export function filterChats(chats: Chat[], query: string): Chat[] {
  const words = query.trim().toLowerCase();
  const has = (text: string) => text.toLowerCase().includes(words);
  return chats.filter((chat) => !words || has(chatTitle(chat)) || chat.messages.some((message) => has(message.text)))
    .sort((a, b) => b.time - a.time);
}

// The messages up to the question that the answer at `index` belongs to, to ask it again. Null if there is none.
export function retry(messages: Message[], index: number): Message[] | null {
  let at = index;
  for (let message; at >= 0 && ((message = messages[at])?.role !== "user" || message.auto); at--);
  return at < 0 ? null : messages.slice(0, at + 1);
}

// Whether there is nothing at all of an answer.
export const isEmpty = (answer: Answer) => !answer.text && !answer.reasoning && !answer.calls?.length;

// Whether an answer has its text. What the model says before it calls a tool is not the answer.
const isWritten = (answer: Answer) => answer.text !== "" && !answer.calls?.length;

// The conversation for the server. Nothing that the reader asked and nothing that was found is ever left out, however an answer
// ended. The model's format allows that: turns do not have to alternate, and an answer can be reasoning without a text, which is what the
// model wrote in that case. Every answer goes back exactly as it came, with its reasoning and its calls, so that the engine continues from
// the tokens that it still has (docs/spec/prefix-reuse.md).
//
// The one exception is a question that the server refused before anything was generated, such as one that is too long. With it, the
// server would refuse everything that comes after it too.
type RequestPart = {type: "text"; text: string} | {type: "image_url"; image_url: {url: string}};
interface RequestMessage {
  role: string;
  content: string | RequestPart[] | null;
  reasoning_content?: string;
  tool_calls?: object[];
  tool_call_id?: string;
}

function answerParts(answer: Answer): RequestMessage[] {
  if (isEmpty(answer)) return [];
  const {calls = []} = answer, message: RequestMessage = {role: "assistant", content: answer.text || (calls.length ? null : "")};
  if (answer.reasoning) message.reasoning_content = answer.reasoning;
  if (!calls.length) return [message];
  // The server would refuse the whole conversation for arguments that are no object.
  message.tool_calls = calls.map((call) => (
    {id: call.id, type: "function", function: {name: call.name, arguments: readArguments(call.arguments) ? call.arguments : "{}"}}));
  return [message, ...calls.map((call) => ({role: "tool", tool_call_id: call.id, content: call.result ?? "The user stopped this call, so it has no result."}))];
}

// A compaction puts the model's summary of the conversation into the chat, as a question of the reader. From then on, what came before the
// summary stays in the chat and is shown, but only the summary and what came after it go to the server.
//
// The summary is a question, and neither a system message nor an answer. The page has no system prompt to add it to, and a system message
// that only says what was said would be an instruction that is none. An answer at the start would be words that the model is meant to have
// said without having been asked. A question that says what it is, is what a reader would write to give a model an earlier conversation.
// Older pages read it as a question with a long text, and send everything.

/** The messages that go to the server: those from the last summary on, or all of them. */
export function sentMessages(messages: Message[]): Message[] {
  const at = messages.findLastIndex((message) => message.role === "user" && !!message.summary);
  return at < 0 ? messages : messages.slice(at);
}

/** How many messages at the start are no longer sent, because a later summary stands for them. */
export const earlierCount = (messages: Message[]) => messages.length - sentMessages(messages).length;

/** What comes before the summary in what is sent. */
export const SUMMARY_INTRO = "This is a summary of our earlier conversation, which was shortened to save room in the context. Continue from it.";

/** What the page asks for when the reader compacts a chat. */
export const SUMMARIZE = "Write a concise summary of our conversation so far. It will replace the conversation: we will continue from your summary alone, so "
  + "keep everything that is needed to continue. That is the facts, the decisions and their reasons, the open questions, and the code, names, numbers "
  + "and wording that I care about, exactly as they were. Leave out what no longer matters. Write only the summary, with no introduction.";

/** Why the chat cannot be compacted, or "" if it can. A summary counts as a turn. */
export function cannotCompact(messages: Message[]): string {
  const turns = sentMessages(messages).filter((message) => message.role === "user" && !message.auto).length;
  return turns < 2 ? "There is not enough to compact yet: that needs at least two turns." : "";
}

// The images stay out of a summary request. Another reasoning effort changes the start of the prompt, so that nothing of it is cached and the
// engine would read every image once more, which can take seconds for each, for a summary that is mostly about the text.
function withoutImages(message: Message): Message {
  if (message.role !== "user" || !message.images?.length) return message;
  const {images, ...rest} = message, count = images.length;
  const note = count === 1 ? "[An image was here. It is not part of this request.]" : `[${count} images were here. They are not part of this request.]`;
  return {...rest, text: rest.text ? `${note}\n\n${rest.text}` : note};
}

/** The request for the summary of a chat: what it sends now, without images, and the instruction, without reasoning and tools. */
export function summaryBody(messages: Message[], {model, settings}: {model: string; settings: Settings}) {
  const asked: Question = {role: "user", text: SUMMARIZE};
  return requestBody([...sentMessages(messages).map(withoutImages), asked], {model, settings: {...settings, effort: "none"}});
}

/** The images of some messages that go to the server. */
export const imagesOf = (messages: Message[]): ImageInfo[] => sentMessages(messages).flatMap((message, index, sent) => (
  message.role === "user" && !isRefused(sent, index) ? message.images ?? [] : []));

// Finds the address of an image. Null if its file is gone.
export type ImageUrl = (image: ImageInfo) => string | null;

// A question without images stays a plain text. Images come before the text, as in `gravel chat`.
function questionContent({text, images = []}: Question, url: ImageUrl): string | RequestPart[] {
  if (!images.length) return text;
  const parts = images.map((image): RequestPart => {
    const address = url(image);
    return address ? {type: "image_url", image_url: {url: address}} : {type: "text", text: "[An image was here that is not available any more.]"};
  });
  return text ? [...parts, {type: "text", text}] : parts;
}

// Whether the server refused a question before anything was generated.
function isRefused(messages: Message[], index: number): boolean {
  const next = messages[index + 1];
  return next?.role === "assistant" && !!next.refused && isEmpty(next);
}

export function requestMessages(messages: Message[], url: ImageUrl = () => null): RequestMessage[] {
  const sent = sentMessages(messages);
  return sent.flatMap((message, index): RequestMessage[] => {
    if (message.role === "assistant") return answerParts(message);
    if (message.summary) return [{role: "user", content: `${SUMMARY_INTRO}\n\n${message.text}`}];
    return isRefused(sent, index) ? [] : [{role: "user", content: questionContent(message, url)}];
  });
}

// What the page writes for a reader who presses Continue after an answer without a text.
export const GO_ON = "Go on. You have not written an answer yet: write it with what you have, or look for what is still missing.";

// The messages to go on from after an answer without a text. Null if there is no such answer.
export function continued(messages: Message[]): Message[] | null {
  const last = messages.at(-1);
  if (last?.role !== "assistant" || isWritten(last) || last.refused) return null;
  // Nothing came: the same is asked again.
  if (isEmpty(last)) return messages.slice(0, -1);
  // Calls that were stopped have their place in the conversation, and the model goes on after them by itself.
  if (last.calls?.length && !last.noCalls) return messages;
  return [...messages, {role: "user", text: GO_ON, auto: true, time: Date.now()}];
}

// Whether the context is full, so that the model cannot go on.
const isFull = ({figures}: Answer) => !!figures?.contextLength && figures.context >= figures.contextLength;

// How an answer ended, if there is something to say about it. `searched` is whether it had searches.
export function ending(answer: Answer, searched: boolean): string {
  const {stopped, limited, refused, noCalls, error} = answer, text = isWritten(answer);
  if (refused) return "The server did not take this question, so the model will not see it. Change it and send it again.";
  if (stopped) return text ? "Stopped." : "Stopped. The model had not written an answer yet.";
  if (limited && isFull(answer)) return `The context is full, so this answer ${text ? "is not complete" : "was not written"}. Start a new chat to go on.`;
  if (limited) return text ? "The token limit ended this answer." : "The token limit ended this before the model wrote an answer.";
  if (text || error) return "";
  if (noCalls === "rounds") return `The model used all its ${searched ? "searches" : "calls of tools"} and did not write an answer.`;
  if (noCalls === "room") return "There was no more room for results, and the model did not write an answer.";
  return "The model stopped without writing an answer.";
}

interface RequestOptions {
  model: string;
  settings: Settings;
  tools?: Tools;
  imageUrl?: ImageUrl;
}
export function requestBody(messages: Message[], {model, settings, tools, imageUrl}: RequestOptions) {
  const body: Record<string, unknown> = {
    model,
    messages: requestMessages(messages, imageUrl),
    stream: true,
    stream_options: {include_usage: true, continuous_usage_stats: true},
  };
  if (settings.effort) body.reasoning_effort = settings.effort;
  for (const name of ["temperature", "top_p", "top_k", "max_tokens"] as const) {
    if (typeof settings[name] === "number") body[name] = settings[name];
  }
  const offered = tools ? definitions(tools) : [];
  if (offered.length) body.tools = offered;
  return body;
}

const count = (number: number) => number.toLocaleString("en");

// What one request measured. The times to the first token and between tokens are this page's, so they include the network. Those
// of the prompt are the engine's.
export interface Timing {
  usage: Usage | null;
  timings?: Timings | null;
  startedAt: number;
  firstAt: number;
  countedAt: number;
  /** Whether the connection was lost meanwhile. Many tokens come at once then, so that there is no speed to tell. */
  resumed: boolean;
}

/** The figures of one request, added to those of the requests before it. Null without any count. */
export function figuresOf({usage, timings, startedAt, firstAt, countedAt, resumed}: Timing, contextLength = 0, before: Figures | null = null): Figures | null {
  if (!usage) return before;
  const tokens = usage.completion_tokens, seconds = (countedAt - firstAt) / 1000, isTimed = !resumed && firstAt > 0;
  const hasSpeed = isTimed && tokens > 1 && seconds > 0, hasPrompt = !!timings?.prompt_n && !!timings.prompt_ms;
  const own: Figures = {
    requests: 1,
    prompt: usage.prompt_tokens,
    cached: usage.prompt_tokens_details?.cached_tokens ?? timings?.cache_n ?? 0,
    output: tokens,
    reasoning: usage.completion_tokens_details?.reasoning_tokens ?? 0,
    context: usage.prompt_tokens + tokens,
    contextLength,
    timed: hasSpeed ? tokens - 1 : 0,
    seconds: hasSpeed ? seconds : 0,
    wait: isTimed ? firstAt - startedAt : 0,
    ran: hasPrompt ? timings!.prompt_n! : 0,
    ranMs: hasPrompt ? timings!.prompt_ms! : 0,
  };
  if (!before) return own;
  const sum = (name: keyof Figures) => before[name] + own[name];
  return {...own, requests: sum("requests"), prompt: sum("prompt"), cached: sum("cached"), output: sum("output"), reasoning: sum("reasoning"), timed: sum("timed"),
    seconds: sum("seconds"), wait: before.wait, ran: sum("ran"), ranMs: sum("ranMs")};
}

export interface Figure {
  name: "speed" | "prefill" | "wait" | "cache" | "output" | "prompt" | "context" | "requests";
  text: string;
  /** What it means, for those who want to know. */
  title: string;
  /** For the cache: the share in percent. */
  share?: number;
}

/** The line under an answer. What was not measured is not in it. */
export function figureList(figures: Figures): Figure[] {
  const {requests, prompt, cached, output, reasoning, context, contextLength, timed, seconds, wait, ran, ranMs} = figures;
  const parts: Figure[] = [], all = requests > 1 ? ` Over all ${requests} requests of this answer.` : "";
  if (seconds >= 0.2) parts.push({name: "speed", text: `${(timed / seconds).toFixed(1)} tok/s`, title: `How fast the answer was generated, as this page saw it.${all}`});
  if (ranMs > 0) {
    parts.push({name: "prefill", text: `prefill ${count(Math.round(ran / (ranMs / 1000)))} tok/s`,
      title: `How fast the engine read the part of the prompt that was not cached: ${count(ran)} tokens.${all}`});
  }
  if (wait > 0) {
    parts.push({name: "wait", text: `first token ${wait < 1000 ? `${Math.round(wait)} ms` : `${(wait / 1000).toFixed(1)} s`}`,
      title: `The time until the answer began${requests > 1 ? ", for the first request" : ""}.`});
  }
  // The usage ahead of the output has no cached tokens yet. Rounded down, so that 100% would mean all of it.
  if (prompt > 0 && (cached > 0 || output > 0)) {
    const share = Math.min(100, Math.floor((cached * 100) / prompt));
    parts.push({name: "cache", text: `cache ${share}%`, share, title: `${count(cached)} of ${count(prompt)} prompt tokens were still there from before and did not have to run again.${all}`});
  }
  parts.push({name: "output", text: `${count(output)} output${reasoning ? ` (${count(reasoning)} reasoning)` : ""}`, title: `Tokens that were generated.${all}`});
  parts.push({name: "prompt", text: `${count(prompt)} prompt${cached ? ` (${count(cached)} cached)` : ""}`, title: `Tokens of the conversation that was sent.${all}`});
  if (contextLength) parts.push({name: "context", text: `context ${count(context)} of ${count(contextLength)}`, title: "Prompt and answer together, and the most that the model takes."});
  if (requests > 1) parts.push({name: "requests", text: `${requests} requests`, title: "The model called tools. Each time, the conversation went to it again with the results."});
  return parts;
}

/** The line as one text. */
export const statsLine = (timing: Timing, contextLength?: number) => {
  const figures = figuresOf(timing, contextLength);
  return figures ? figureList(figures).map(({text}) => text).join(" · ") : "";
};

/** How full the context is with what the chat sends now. Null as long as nothing was counted. Right after a compaction, that is the tokens of
 * the summary, without the few of the sentence before it, until an answer is counted. */
export function contextUse(messages: Message[]): {used: number; whole: number} | null {
  const sent = sentMessages(messages);
  const last = sent.findLast((message): message is Answer => message.role === "assistant" && !!message.figures?.contextLength);
  if (last?.figures) return {used: last.figures.context, whole: last.figures.contextLength};
  const summary: Compaction | undefined = sent[0]?.role === "user" ? sent[0].summary : undefined;
  return summary?.after !== undefined && summary.whole ? {used: summary.after, whole: summary.whole} : null;
}
