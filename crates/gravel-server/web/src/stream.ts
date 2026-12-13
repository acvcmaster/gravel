// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// Reads a streamed answer. The loop started as `generateReply` in `terminal/serve/web/app.js` of Strata
// (https://github.com/Niko1221/Strata, commit 7db50583). Changed for Gravel: the stream is resumable, so that a phone that loses
// its connection picks the answer up where it was.

import type {Chunk} from "./types.ts";

// How long to wait before each try to come back. The server keeps the stream for 5 minutes.
const PAUSES = [250, 500, 1000, 2000, 4000, 8000, 8000, 8000];

// How long Stop waits for the id of a stream that has none yet.
const ID_WAIT = 2000;

// The server refused or failed. `status` is null if it did so within a stream.
export class ServerError extends Error {
  status: number | null;
  constructor(message: string, status: number | null = null) {
    super(message);
    this.status = status;
  }
}

// Splits server-sent events. Their data is one line here, as this server writes them.
interface ServerEvent {
  id: number | null;
  data: string;
}
export function eventParser(): (text: string) => ServerEvent[] {
  let rest = "";
  return (text) => {
    rest += text;
    const frames = rest.split("\n\n");
    rest = frames.pop() ?? "";
    return frames.flatMap((frame) => {
      let id: number | null = null, data: string | null = null;
      for (const line of frame.split("\n")) {
        if (line.startsWith("id: ")) id = Number(line.slice(4));
        if (line.startsWith("data: ")) data = line.slice(6);
      }
      return data === null ? [] : [{id, data}];
    });
  };
}

async function refusal(response: Response): Promise<ServerError> {
  let message = `The server answered with HTTP ${response.status}.`;
  try { message = (await response.json()).error.message || message; } catch { /* not from this server */ }
  return new ServerError(message, response.status);
}

const sleep = (ms: number) => new Promise<void>((resolve) => { setTimeout(resolve, ms); });

// Asks for an answer. `onChunk` gets every chunk and `onConnection` whether the connection was lost. The result has `done`,
// which ends when the answer does and fails with a `ServerError` or when the server is gone, and `stop`.
interface AnswerOptions {
  body: unknown;
  headers: () => Record<string, string>;
  onChunk: (chunk: Chunk) => void;
  onConnection?: (is: boolean) => void;
  fetch?: typeof globalThis.fetch;
  pauses?: number[];
}
export interface AnswerRequest {
  done: Promise<void>;
  stop(): Promise<void>;
  abandon(): void;
}
export function startAnswer({body, headers, onChunk, onConnection = () => {}, fetch = globalThis.fetch, pauses = PAUSES}: AnswerOptions): AnswerRequest {
  const controller = new AbortController();
  let streamId: string | null = null, last = 0, stopped = false, halt = () => {};
  const halted = new Promise<void>((resolve) => { halt = resolve; });

  // Reads one connection. Returns whether the answer is complete.
  async function read(response: Response): Promise<boolean> {
    const reader = response.body!.getReader(), decoder = new TextDecoder(), parse = eventParser();
    for (;;) {
      const {value, done} = await reader.read();
      if (done) return false;
      for (const event of parse(decoder.decode(value, {stream: true}))) {
        if (event.id !== null) last = event.id;
        if (event.data === "[DONE]") return true;
        const chunk = JSON.parse(event.data);
        if (chunk.error) throw new ServerError(chunk.error.message || "The server failed.");
        if (!stopped) onChunk(chunk);
      }
    }
  }

  // Comes back to the stream until it is complete.
  async function resume() {
    for (let failures = 0; failures < pauses.length;) {
      onConnection(false);
      await sleep(pauses[failures]);
      if (stopped) return;
      const before = last;
      try {
        const response = await fetch(`v1/streams/${streamId}`, {
          headers: {...headers(), "Last-Event-ID": String(last)}, signal: controller.signal, cache: "no-store",
        });
        if (!response.ok) throw await refusal(response);
        onConnection(true);
        if (await read(response)) return;
      } catch (error) {
        if (error instanceof ServerError || stopped) throw error;
      }
      failures = last > before ? 0 : failures + 1;
    }
    throw new Error("The connection to the server was lost.");
  }

  const opened = fetch("v1/chat/completions", {
    method: "POST",
    headers: {...headers(), "Content-Type": "application/json", "x-gravel-resumable": "true"},
    body: JSON.stringify(body),
    signal: controller.signal,
  }).then(async (response) => {
    if (!response.ok) throw await refusal(response);
    streamId = response.headers.get("x-gravel-stream");
    return response;
  });

  async function run() {
    let response: Response;
    try { response = await opened; } catch (error) {
      throw error instanceof ServerError ? error : new Error("The server cannot be reached.");
    }
    try { if (await read(response)) return; } catch (error) {
      if (error instanceof ServerError || stopped) throw error;
    }
    if (!stopped && !streamId) throw new Error("The connection to the server was lost.");
    if (!stopped) await resume();
  }

  // Tells the server to stop, which otherwise would go on for a reader that may come back.
  const forget = (): Promise<unknown> => {
    if (!streamId) return Promise.resolve();
    return fetch(`v1/streams/${streamId}`, {method: "DELETE", headers: headers(), keepalive: true}).catch(() => {});
  };
  return {
    done: Promise.race([halted, run().catch((error) => { if (!stopped) throw error; })]),
    async stop() {
      if (stopped) return;
      stopped = true;
      halt();
      if (!streamId) await Promise.race([opened.catch(() => {}), sleep(ID_WAIT)]);
      const told = forget();
      controller.abort();
      await told;
    },
    // Stops while the page closes, where nothing can be waited for.
    abandon() {
      stopped = true;
      halt();
      forget();
      controller.abort();
    },
  };
}
