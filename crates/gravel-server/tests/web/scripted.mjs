// A server in front of the mock server, whose model says what a script tells it. Everything else goes to the mock.

import {spawn} from "node:child_process";
import {createServer, request} from "node:http";

import {lineOf} from "./firefox.mjs";

const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

// Makes the events of one answer: {reasoning, text, calls: [{name, arguments}], usage, timings, finish}, or {error} for one that fails.
export function events({reasoning = "", text = "", calls = [], usage = {}, timings, finish, error}) {
  if (error) return [JSON.stringify({error: {message: error}})];
  const words = (value) => value.match(/\s*\S+\s*/g) ?? [];
  const deltas = [
    ...words(reasoning).map((word) => ({reasoning_content: word})),
    ...words(text).map((word) => ({content: word})),
    ...calls.flatMap(({name, arguments: given, id = `call_${name}_${Math.random()}`}, index) => [
      {tool_calls: [{index, id, type: "function", function: {name, arguments: ""}}]},
      // In pieces, as a model writes them.
      ...(given.match(/[^]{1,7}/g) ?? []).map((piece) => ({tool_calls: [{index, function: {arguments: piece}}]})),
    ]),
  ];
  const count = {prompt: 100, cached: 0, reasoning: words(reasoning).length, output: deltas.length, ...usage};
  const usageOf = (output) => ({prompt_tokens: count.prompt, completion_tokens: output, total_tokens: count.prompt + output,
    prompt_tokens_details: {cached_tokens: count.cached}, completion_tokens_details: {reasoning_tokens: Math.min(count.reasoning, output)}});
  const chunks = deltas.map((delta, index) => ({choices: [{index: 0, delta, finish_reason: null}], usage: usageOf(Math.min(index + 1, count.output))}));
  chunks.push({choices: [{index: 0, delta: {}, finish_reason: finish ?? (calls.length ? "tool_calls" : "stop")}], usage: usageOf(count.output)});
  chunks.push({choices: [], usage: usageOf(count.output), ...(timings ? {timings} : {})});
  return [...chunks.map((chunk) => JSON.stringify(chunk)), "[DONE]"];
}

// `answer` gets each chat request and returns what `events` takes, or null for the mock. `pause` is the time between events.
export async function startScripted(binary, {answer = () => null, args = [], env = {}} = {}) {
  const variables = {...process.env, ...env};
  if (!env.GRAVEL_API_KEY) delete variables.GRAVEL_API_KEY;
  const mock = spawn(binary, ["0", ...args], {stdio: ["ignore", "pipe", "inherit"], env: variables});
  const [, port] = await lineOf(mock.stdout, /listening on .*:(\d+)/);
  const server = {requests: [], searches: [], answer, pause: 0, model: null, config: null, refuse: null};
  const front = createServer(async (incoming, outgoing) => {
    const parts = [];
    for await (const part of incoming) parts.push(part);
    const body = Buffer.concat(parts);
    if (incoming.url === "/web/search") server.searches.push({body: JSON.parse(body), headers: incoming.headers});
    if (server.model && incoming.url === "/v1/models") {
      outgoing.writeHead(200, {"Content-Type": "application/json"}).end(JSON.stringify({data: [server.model]}));
      return;
    }
    if (server.config && incoming.url === "/web/config") {
      outgoing.writeHead(200, {"Content-Type": "application/json"}).end(JSON.stringify(server.config));
      return;
    }
    if (incoming.url === "/v1/chat/completions") {
      const asked = JSON.parse(body);
      server.requests.push(asked);
      if (server.refuse) {
        const [status, code, message] = server.refuse;
        outgoing.writeHead(status, {"Content-Type": "application/json"}).end(JSON.stringify({error: {message, type: "error", code}}));
        return;
      }
      const said = await server.answer(asked, server.requests.length - 1);
      if (said) {
        outgoing.writeHead(200, {"Content-Type": "text/event-stream"});
        for (const [index, data] of events(said).entries()) {
          if (outgoing.destroyed) return;
          outgoing.write(`id: ${index + 1}\ndata: ${data}\n\n`);
          if (server.pause) await sleep(server.pause);
        }
        outgoing.end();
        return;
      }
    }
    const far = request({port, host: "127.0.0.1", path: incoming.url, method: incoming.method, headers: incoming.headers}, (response) => {
      outgoing.writeHead(response.statusCode, response.headers);
      response.pipe(outgoing);
    });
    far.on("error", () => outgoing.destroy());
    outgoing.on("close", () => far.destroy());
    far.end(body);
  });
  await new Promise((resolve) => { front.listen(0, "127.0.0.1", resolve); });
  server.origin = `http://127.0.0.1:${front.address().port}`;
  server.stop = () => { front.closeAllConnections(); front.close(); mock.kill(); };
  return server;
}
