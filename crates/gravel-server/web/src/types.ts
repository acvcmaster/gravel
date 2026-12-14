// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// What the modules have in common.

/** An image of a question. The file itself is in a store of its own, under the id. */
export interface ImageInfo {
  id: string;
  type: string;
  width: number;
  height: number;
  bytes: number;
  /** How much of the context it takes. */
  tokens: number;
  /** Its size before it was shrunk. */
  from?: [number, number];
  /** Whether it was a GIF, of which only the first picture is used. */
  firstFrame?: boolean;
}

/** A question. */
export interface Question {
  role: "user";
  text: string;
  images?: ImageInfo[];
  time?: number;
  /** Whether the page wrote it for the reader, who pressed Continue. */
  auto?: boolean;
  /** If it is the model's summary of the conversation before it, which is sent from then on instead of that: the counts. */
  summary?: Compaction;
}

/** What a compaction made of the context. A count that the server did not give is missing. */
export interface Compaction {
  /** Tokens that the conversation took before, as the pie showed them. */
  before?: number;
  /** Tokens of the summary. */
  after?: number;
  /** The most that the model takes. */
  whole?: number;
}

export type ToolName = "date_time" | "web_search";
/** Which tools are on. */
export type Tools = Record<ToolName, boolean>;

export interface Source {
  title: string;
  url: string;
}

/** A call of a tool that the model made. */
export interface ToolCall {
  id: string;
  name: string;
  /** As the model wrote them, which can be anything. */
  arguments: string;
  state: "waiting" | "running" | "done" | "failed" | "stopped";
  /** What the model gets. */
  result?: string;
  /** The words that were sent for a search, and to whom: the provider as the server calls it. */
  sent?: string;
  provider?: string;
  sources?: Source[];
}

/** What was counted and measured for an answer. With tools, an answer has several requests, and these are the sums of all of them. */
export interface Figures {
  requests: number;
  /** Tokens of the prompts, and those of them that came from the prefix cache. */
  prompt: number;
  cached: number;
  output: number;
  reasoning: number;
  /** Tokens of the last request, prompt and answer together, and the most that the model takes. */
  context: number;
  contextLength: number;
  /** Tokens after the first of each request, and the seconds that they took. 0 if that was not measured. */
  timed: number;
  seconds: number;
  /** Milliseconds to the first token of the first request. 0 if that was not measured. */
  wait: number;
  /** Prompt tokens that ran, and the engine's time for them in milliseconds. 0 if that was not measured. */
  ran: number;
  ranMs: number;
}

/** An answer, or the part of one up to its calls of tools, and what is shown under it. */
export interface Answer {
  role: "assistant";
  text: string;
  reasoning: string;
  time?: number;
  /** How long it reasoned. */
  seconds?: number;
  calls?: ToolCall[];
  figures?: Figures;
  /** The line of figures as chats had it before `figures`. */
  stats?: string;
  error?: string;
  /** Whether the reader stopped it. */
  stopped?: boolean;
  /** Whether the token limit ended it. */
  limited?: boolean;
  /** Whether the server did not take the request as it was, so that nothing was generated. */
  refused?: boolean;
  /** Why the model could call no more tools, if it was told so: all rounds were used, or there was no room for results. */
  noCalls?: "rounds" | "room";
}

export type Message = Question | Answer;

export interface Chat {
  id: string;
  /** The name that it was given, or nothing. */
  title: string;
  time: number;
  messages: Message[];
}

export interface Settings {
  effort: string;
  temperature: number | null;
  top_p: number | null;
  top_k: number | null;
  max_tokens: number | null;
  show_reasoning: boolean;
}

/** The model as `/v1/models` describes it. */
export interface Model {
  id: string;
  context_length: number;
}

/** Token counts of the OpenAI API. */
export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  prompt_tokens_details?: {cached_tokens?: number};
  completion_tokens_details?: {reasoning_tokens?: number};
}

/** What the engine measured for the prompt, without the queue and the network. What is missing was not measured. */
export interface Timings {
  prompt_n?: number;
  cache_n?: number;
  prompt_ms?: number;
  prompt_per_second?: number;
}

export interface Delta {
  reasoning_content?: string | null;
  content?: string | null;
  tool_calls?: {index: number; id?: string; function?: {name?: string; arguments?: string}}[];
}

/** One event of a streamed answer. */
export interface Chunk {
  choices?: {delta?: Delta; finish_reason?: string | null}[];
  usage?: Usage | null;
  timings?: Timings | null;
  error?: {message?: string};
}
