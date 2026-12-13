// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// What the modules have in common.

/** A question. */
export interface Question {
  role: "user";
  text: string;
  time?: number;
}

/** An answer, and what is shown under it. */
export interface Answer {
  role: "assistant";
  text: string;
  reasoning: string;
  time?: number;
  /** How long it reasoned. */
  seconds?: number;
  /** The line of figures. */
  stats?: string;
  error?: string;
  /** Whether the reader stopped it. */
  stopped?: boolean;
  /** Whether the token limit ended it. */
  limited?: boolean;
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

/** One event of a streamed answer. */
export interface Chunk {
  choices?: {delta?: {reasoning_content?: string | null; content?: string | null}; finish_reason?: string | null}[];
  usage?: Usage | null;
  error?: {message?: string};
}
