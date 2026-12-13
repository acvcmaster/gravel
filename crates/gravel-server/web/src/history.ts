// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// What can be done with the messages of a chat, without a page or a store, after `terminal/serve/web/history.js` and
// `apiMessages` in `app.js` of Strata (https://github.com/Niko1221/Strata, commit 7db50583), where parts came from pull requests
// #1787 by Scotty-Hudson and #2615 by uppet. Changed for Gravel: earlier answers go back whole, with their reasoning.
//
// A message is {role, text, time}. An answer also has `reasoning`, and what is shown under it.

import type {Answer, Chat, Message, Settings, Usage} from "./types.ts";

const TITLE_LENGTH = 60;
const DAY = 86400000;

export function newChat(now = Date.now(), random = Math.random()): Chat {
  return {id: `c${now.toString(36)}${Math.floor(random * 1e6).toString(36)}`, title: "", time: now, messages: []};
}

// A chat as the browser kept it, or null if it is not one. Whatever else used this address before could have left anything
// there, and one bad record must not keep the page from starting.
type Unknown = Record<string, unknown>;
export function readChat(stored: unknown): Chat | null {
  const value = stored as Unknown | null;
  const isMessage = (message: Unknown | null) => ["user", "assistant"].includes(message?.role as string) && typeof message?.text === "string";
  if (typeof value?.id !== "string" || !Array.isArray(value.messages) || !value.messages.every(isMessage)) return null;
  const pick = (from: Unknown, type: string, names: string[]) => (
    Object.fromEntries(names.filter((name) => typeof from[name] === type).map((name) => [name, from[name]])));
  const messages = value.messages.map((message: Unknown) => ({
    reasoning: "",
    ...pick(message, "string", ["role", "text", "reasoning", "error", "stats"]),
    ...pick(message, "number", ["time", "seconds"]),
    ...pick(message, "boolean", ["stopped", "limited"]),
  }));
  return {title: "", time: 0, ...pick(value, "string", ["id", "title"]), ...pick(value, "number", ["time"]), messages} as Chat;
}

// What the list calls a chat: the name that it was given, or the first line of the first question.
export function chatTitle(chat: Chat): string {
  if (chat.title) return chat.title;
  const first = chat.messages.find((message) => message.role === "user")?.text || "";
  return first.trim().split("\n")[0].slice(0, TITLE_LENGTH) || "New chat";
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
  while (at >= 0 && messages[at]?.role !== "user") at--;
  return at < 0 ? null : messages.slice(0, at + 1);
}

// Whether an answer is part of what the model sees next. One without any text is left out, together with its question, so
// that the turns keep alternating. `gravel chat` does the same.
export const isKept = (answer: Answer) => answer.text !== "";

// The conversation for the server. Every answer goes back exactly as it came, reasoning included: the engine continues from
// the tokens that it still has, as far as they are the same (docs/spec/prefix-reuse.md).
interface RequestMessage {
  role: string;
  content: string;
  reasoning_content?: string;
}
export function requestMessages(messages: Message[]): RequestMessage[] {
  const out: RequestMessage[] = [];
  for (const message of messages) {
    if (message.role === "user") { out.push({role: "user", content: message.text}); continue; }
    if (!isKept(message)) { out.pop(); continue; }
    const answer: RequestMessage = {role: "assistant", content: message.text};
    if (message.reasoning) answer.reasoning_content = message.reasoning;
    out.push(answer);
  }
  return out;
}

// The request for the next answer. What is not set is the server's default.
export function requestBody(messages: Message[], {model, settings}: {model: string; settings: Settings}) {
  const body: Record<string, unknown> = {
    model,
    messages: requestMessages(messages),
    stream: true,
    stream_options: {include_usage: true, continuous_usage_stats: true},
  };
  if (settings.effort) body.reasoning_effort = settings.effort;
  for (const name of ["temperature", "top_p", "top_k", "max_tokens"] as const) {
    if (typeof settings[name] === "number") body[name] = settings[name];
  }
  return body;
}

const count = (number: number) => number.toLocaleString("en");

// The line under an answer: speed, time to the first token, the share of the prompt that did not have to run, and the token
// counts. The times are this page's, so they include the network.
export interface Timing {
  usage: Usage | null;
  startedAt: number;
  firstAt: number;
  countedAt: number;
  /** Whether the connection was lost meanwhile. */
  resumed: boolean;
}
export function statsLine({usage, startedAt, firstAt, countedAt, resumed}: Timing, contextLength?: number): string {
  if (!usage) return "";
  const parts = [];
  const tokens = usage.completion_tokens, prompt = usage.prompt_tokens;
  const seconds = (countedAt - firstAt) / 1000;
  // A connection that broke delivers many tokens at once, so that there is no speed to tell.
  if (!resumed && firstAt && tokens > 1 && seconds >= 0.2) parts.push(`${((tokens - 1) / seconds).toFixed(1)} tok/s`);
  if (!resumed && firstAt) {
    const wait = firstAt - startedAt;
    parts.push(`first token ${wait < 1000 ? `${Math.round(wait)} ms` : `${(wait / 1000).toFixed(1)} s`}`);
  }
  const cached = usage.prompt_tokens_details?.cached_tokens || 0;
  // The usage ahead of the output has no cached tokens yet. Rounded down, so that 100% would mean all of it.
  if (prompt > 0 && (cached > 0 || tokens > 0)) parts.push(`cache ${Math.floor((cached * 100) / prompt)}%`);
  const reasoning = usage.completion_tokens_details?.reasoning_tokens || 0;
  parts.push(`${count(tokens)} output${reasoning ? ` (${count(reasoning)} reasoning)` : ""}`);
  parts.push(`${count(prompt)} prompt${cached ? ` (${count(cached)} cached)` : ""}`);
  if (contextLength) parts.push(`context ${count(prompt + tokens)} of ${count(contextLength)}`);
  return parts.join(" · ");
}
