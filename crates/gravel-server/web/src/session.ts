// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// What the page does with chats and the server, without showing any of it. It started as `terminal/serve/web/app.js` and
// `chats-ui.js` of Strata (https://github.com/Niko1221/Strata, commit 7db50583). Changed for Gravel: one state that is replaced and
// never changed in place, so that React sees what is new, and only what this server can do.

import {continued, figuresOf, newChat, readChat, requestBody, retry} from "./history.ts";
import type {Timing} from "./history.ts";
import {createChatStore, key, values} from "./store.ts";
import {ServerError, startAnswer} from "./stream.ts";
import {MOST_FULL, MOST_ROUNDS, noMoreCalls, runCall} from "./tools.ts";
import type {Answer, Chat, Delta, Figures, Message, Model, Settings, ToolCall, ToolName, Tools} from "./types.ts";

export const EFFORTS = [["none", "Off"], ["low", "Low"], ["high", "High"], ["xhigh", "Extra high"]] as const;
const DEFAULTS: Settings = {effort: "high", temperature: null, top_p: null, top_k: null, max_tokens: null, show_reasoning: true};

const KEY_WANTED = "This server asks for a key. It is the GRAVEL_API_KEY that the server was started with.";
const KEY_REFUSED = "The server does not take this key. It is the GRAVEL_API_KEY that the server was started with.";

// How long a notice stays.
const TOAST_MS = 6000;

export interface Toast {
  id: number;
  text: string;
  action?: {label: string; run: () => void};
}

export interface State {
  chats: Chat[];
  /** The open chat. It joins the others with its first question. */
  chat: Chat;
  /** Whether an answer is being written, which is then the last message of the open chat. */
  busy: boolean;
  /** Where the answer is, while a call of a tool runs. */
  step: string | null;
  draft: string;
  model: Model | null;
  status: {state: "waiting" | "ready" | "busy" | "problem"; text: string};
  settings: Settings;
  tools: Tools;
  /** Who searches the web for the server, as it calls them. Null if it has no search, which is the normal case. */
  provider: string | null;
  /** Why the key is asked for, while it is. */
  keyNote: string | null;
  toasts: Toast[];
  /** Goes up when the conversation has to show its end. */
  jump: number;
  /** Goes up when the text field has to get the focus. `always` means on a phone too. */
  focus: {turn: number; always: boolean};
}

function firstSettings(): Settings {
  const settings = {...DEFAULTS, ...values.get<Partial<Settings>>("settings", {})};
  return EFFORTS.some(([effort]) => effort === settings.effort) ? settings : {...settings, effort: DEFAULTS.effort};
}

// What is stored of the search is the provider that the reader agreed to. It is off until the server says that it is still the same.
interface StoredTools {
  date_time?: unknown;
  web_search?: unknown;
}
const storedTools = () => values.get<StoredTools | null>("tools", null) ?? {};
const firstTools = (): Tools => ({date_time: storedTools().date_time !== false, web_search: false});

/** The tools that a question can use now. */
export const activeTools = ({tools, provider}: State): Tools => ({date_time: tools.date_time, web_search: tools.web_search && provider !== null});

// Puts the pieces of a call together, as they come.
function addCalls(calls: ToolCall[], pieces: NonNullable<Delta["tool_calls"]>): ToolCall[] {
  const out = [...calls];
  for (const {index, id, function: called} of pieces) {
    const before = out[index] ?? {id: "", name: "", arguments: "", state: "waiting"};
    out[index] = {...before, id: id ?? before.id, name: called?.name ?? before.name, arguments: before.arguments + (called?.arguments ?? "")};
  }
  return out.filter(Boolean);
}

// What stops the work on an answer, whatever it is doing.
interface Running {
  stop: () => void;
  /** The same while the page closes, where nothing can be waited for. */
  abandon: () => void;
}

export class Session {
  private state: State = {
    chats: [], chat: newChat(), busy: false, step: null, draft: "", model: null, status: {state: "waiting", text: "Connecting"}, settings: firstSettings(),
    tools: firstTools(), provider: null, keyNote: null, toasts: [], jump: 0, focus: {turn: 0, always: false},
  };
  private listeners = new Set<() => void>();
  private store = createChatStore({onProblem: (kind) => this.toast({
    memory: "This browser keeps no chats. They are gone when you close the page.",
    full: "This browser has no more room, so this chat is not kept.",
    failed: "This browser could not keep the chat.",
  }[kind])});
  private running: Running | null = null;
  private checks = 0;
  private lastToast = 0;
  /** Whether the page shows something that needs the key. */
  private needsKey: () => boolean;

  constructor(needsKey: () => boolean) { this.needsKey = needsKey; }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };
  get = () => this.state;
  private set(next: Partial<State>) {
    this.state = {...this.state, ...next};
    for (const listener of this.listeners) listener();
  }

  /** Reads the chats that the browser kept. */
  async start() {
    await this.store.start();
    const chats = [...(await this.store.all()).map(readChat).filter((chat) => chat !== null), ...this.state.chats];
    const last = chats.find((item) => item.id === values.get("chat", ""));
    const opens = last && !this.state.busy && !this.state.chat.messages.length;
    this.set({chats, ...(opens ? {chat: last, jump: this.state.jump + 1} : {})});
    this.focusInput();
  }

  // -------------------------------------------------------------- notices

  toast(text: string, action?: Toast["action"]) {
    const id = ++this.lastToast;
    this.set({toasts: [...this.state.toasts, {id, text, action}]});
    setTimeout(() => this.dismiss(id), TOAST_MS);
  }
  dismiss = (id: number) => { this.set({toasts: this.state.toasts.filter((toast) => toast.id !== id)}); };

  private focusInput(always = false) { this.set({focus: {turn: this.state.focus.turn + 1, always}}); }

  // Whether an answer is being written, with a notice if so.
  private isWriting(): boolean {
    if (this.state.busy) this.toast("Stop the answer first.");
    return this.state.busy;
  }

  // -------------------------------------------------------------- server

  private headers = (): Record<string, string> => (key.get() ? {Authorization: `Bearer ${key.get()}`} : {});

  private showReady() {
    if (this.state.model && !this.state.busy) this.set({status: {state: "ready", text: this.state.model.id}});
  }

  /** Asks for the model, which tells whether the server is there and takes the key. Tries again until it is. */
  connect = async () => {
    const check = ++this.checks;
    try {
      const response = await fetch("v1/models", {headers: this.headers(), cache: "no-store"});
      if (check !== this.checks) return;
      if (response.status === 401) { this.askForKey(); return; }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const [model] = (await response.json()).data as Model[];
      this.set({model});
      this.showReady();
      await this.readConfig();
    } catch {
      if (check !== this.checks) return;
      if (!this.state.busy) this.set({status: {state: "problem", text: "Server not reachable"}});
      setTimeout(() => { if (check === this.checks) void this.connect(); }, 3000);
    }
  };

  // Asks who searches the web. A reader who agreed to one company did not agree to another.
  private async readConfig() {
    const config = await fetch("web/config", {cache: "no-store"}).then((answer) => (answer.ok ? answer.json() : null)).catch(() => null);
    const provider: string | null = config?.web_search === true ? String(config.web_search_provider ?? "") : null;
    const agreed = storedTools().web_search;
    if (provider !== null && agreed !== provider && typeof agreed === "string") values.set("tools", {...storedTools(), web_search: false});
    this.set({provider, tools: {...this.state.tools, web_search: provider !== null && agreed === provider}});
  }

  private askForKey() {
    this.set({status: {state: "problem", text: "API key needed"}});
    if (this.needsKey()) this.set({keyNote: key.get() ? KEY_REFUSED : KEY_WANTED});
  }
  openKey = (keyNote: string | null) => { this.set({keyNote}); };
  useKey = (value: string, remember: boolean) => {
    key.set(value.trim(), remember);
    this.set({keyNote: null});
    void this.connect();
  };

  changeSettings = (change: Partial<Settings>) => {
    const settings = {...this.state.settings, ...change};
    values.set("settings", settings);
    this.set({settings});
  };
  switchTool = (name: ToolName) => {
    const tools = {...this.state.tools, [name]: !this.state.tools[name]};
    values.set("tools", {...storedTools(), date_time: tools.date_time, ...(name === "web_search" ? {web_search: tools.web_search && this.state.provider} : {})});
    this.set({tools});
  };
  resetSettings = () => { this.changeSettings(DEFAULTS); };

  // -------------------------------------------------------------- chats

  // Puts a chat in the place of the one with its id.
  private replace(chat: Chat) {
    this.set({chats: this.state.chats.map((item) => (item.id === chat.id ? chat : item)), ...(this.state.chat.id === chat.id ? {chat} : {})});
  }
  private save(chat: Chat) { if (chat.messages.length) this.store.put(chat); }
  // Puts a chat among the others, if it is not there.
  private keep(chat: Chat) {
    if (!this.state.chats.some((item) => item.id === chat.id)) this.set({chats: [...this.state.chats, chat]});
  }

  private show(chat: Chat) {
    values.set("chat", chat.id);
    this.set({chat, jump: this.state.jump + 1});
    this.focusInput();
  }
  /** Opens a chat. Returns whether it could. */
  openChat = (chat: Chat): boolean => {
    if (this.isWriting()) return false;
    if (chat.id !== this.state.chat.id) this.show(chat);
    return true;
  };
  newChat = (): boolean => this.openChat(this.state.chat.messages.length ? newChat() : this.state.chat);

  deleteChat = (chat: Chat) => {
    if (this.isWriting()) return;
    this.set({chats: this.state.chats.filter((item) => item.id !== chat.id)});
    this.store.remove(chat.id);
    if (chat.id === this.state.chat.id) this.show(newChat());
    this.toast("Chat deleted.", {label: "Undo", run: () => { this.keep(chat); this.save(chat); }});
  };
  renameChat = (id: string, title: string) => {
    const chat = this.state.chats.find((item) => item.id === id);
    if (!chat) return;
    const named = {...chat, title: title.trim()};
    this.replace(named);
    this.save(named);
  };

  // -------------------------------------------------------------- questions

  setDraft = (draft: string) => { this.set({draft}); };
  /** Puts a text into the field for the reader to change or send. */
  startDraft = (draft: string) => { this.set({draft}); this.focusInput(true); };

  send = () => {
    const text = this.state.draft.trim();
    if (!text || this.state.busy) return;
    const chat: Chat = {...this.state.chat, messages: [...this.state.chat.messages, {role: "user", text, time: Date.now()}]};
    this.set({draft: ""});
    this.keep(chat);
    this.replace(chat);
    void this.answer();
  };

  askAgain = (index: number) => {
    if (this.isWriting()) return;
    const kept = retry(this.state.chat.messages, index);
    if (!kept) return;
    this.cut(kept, "The earlier answer was replaced.");
    void this.answer();
  };

  /** Goes on after an answer without a text, from what there is. */
  goOn = () => {
    if (this.isWriting()) return;
    const messages = continued(this.state.chat.messages);
    if (!messages) return;
    this.replace({...this.state.chat, messages});
    void this.answer();
  };

  /** Puts a question back into the text field, without it and what came after it in the chat. */
  editQuestion = (index: number) => {
    if (this.isWriting()) return;
    const {messages} = this.state.chat;
    this.cut(messages.slice(0, index), "Change the question below and send it.");
    this.set({draft: messages[index].text, jump: this.state.jump + 1});
    this.focusInput(true);
  };

  // Changes the messages, with a way back.
  private cut(messages: Message[], text: string) {
    const before = this.state.chat;
    this.replace({...before, messages});
    this.toast(text, {label: "Undo", run: () => {
      if (this.isWriting()) return;
      this.keep(before);
      this.replace(before);
      this.save(before);
      if (before.id === this.state.chat.id) this.set({draft: "", jump: this.state.jump + 1});
    }});
  }

  // Asks for an answer to the messages as they are. If the model calls tools, it gets their results and is asked again.
  private async answer() {
    const {id, messages} = this.state.chat, started = Date.now(), tools = activeTools(this.state);
    const parts: Answer[] = [];
    // Shows the answer as it is now.
    const write = () => {
      const chat = this.state.chats.find((item) => item.id === id);
      if (chat) this.replace({...chat, time: started, messages: [...messages, ...parts.map((part) => ({...part}))]});
    };
    const save = () => {
      const chat = this.state.chats.find((item) => item.id === id);
      if (chat) this.save(chat);
    };
    const start = () => {
      const part: Answer = {role: "assistant", text: "", reasoning: "", time: Date.now()};
      parts.push(part);
      return part;
    };
    let part = start(), refused: number | null = null, figures: Figures | null = null, noCalls: Answer["noCalls"];
    write();
    this.set({busy: true, jump: this.state.jump + 1});
    // How often the model was told that no more calls are possible.
    let told = 0;
    for (let round = 1;; round++) {
      const around = {part, tools, write, save, figures};
      ({refused, figures} = await this.ask([...messages, ...parts.slice(0, -1)], around));
      if (part.error || part.stopped || part.limited || !part.calls?.length || told > 1) break;
      const isFull = !!figures?.contextLength && figures.context >= MOST_FULL * figures.contextLength;
      const runs = told === 0;
      noCalls ??= round >= MOST_ROUNDS ? "rounds" : isFull ? "room" : undefined;
      if (noCalls) told++;
      await this.runCalls({...around, round, runs, noCalls});
      save();
      if (part.stopped) break;
      part = start();
      write();
    }
    if (noCalls) part.noCalls = noCalls;
    // It may be too long or not allowed, and will be every time. What was found before it stays.
    if (refused === 400 || refused === 413) part.refused = parts.length === 1;
    // What was not run any more never will be.
    if (part.calls) part.calls = part.calls.map((call) => (["waiting", "running"].includes(call.state) ? {...call, state: "stopped"} : call));
    this.running = null;
    this.set({busy: false, step: null});
    write();
    save();
    this.showReady();
    if (refused === 401) this.askForKey();
    if (part.error && !refused) void this.connect();
  }

  // Sends one request and reads its answer into a part.
  private async ask(messages: Message[], {part, tools, write, save, figures: before}: Around): Promise<{refused: number | null; figures: Figures | null}> {
    const {model, settings} = this.state;
    const timing: Timing = {startedAt: performance.now(), firstAt: 0, countedAt: 0, usage: null, timings: null, resumed: false};
    const measure = () => {
      const figures = figuresOf(timing, this.state.model?.context_length, before);
      if (figures) part.figures = figures;
      return figures;
    };
    let frame = 0, saved = performance.now(), connected = true;
    const paint = () => {
      frame = 0;
      measure();
      write();
      const text = !connected ? "Reconnecting" : part.text ? "Writing" : part.reasoning ? "Reasoning" : "Reading the prompt";
      this.set({status: {state: "busy", text}});
    };
    const repaint = () => { frame ||= requestAnimationFrame(paint); };
    const request = startAnswer({
      body: requestBody(messages, {model: model?.id ?? "gravel", settings, tools}),
      headers: this.headers,
      onConnection(is) { connected = is; timing.resumed = true; repaint(); },
      onChunk(chunk) {
        const now = performance.now();
        const choice = chunk.choices?.[0];
        const {reasoning_content: reasoning, content, tool_calls: calls} = choice?.delta || {};
        if (reasoning || content || calls) {
          timing.firstAt ||= now;
          timing.countedAt = now;
        }
        if (reasoning) part.reasoning += reasoning;
        if ((content || calls) && part.reasoning && !part.seconds) part.seconds = (now - timing.firstAt) / 1000;
        if (content) part.text += content;
        if (calls) part.calls = addCalls(part.calls ?? [], calls);
        if (choice?.finish_reason === "length") part.limited = true;
        if (chunk.usage) timing.usage = chunk.usage;
        if (chunk.timings) timing.timings = chunk.timings;
        // So that a crash or a full battery does not lose a long answer.
        if (now - saved > 3000) { saved = now; write(); save(); }
        repaint();
      },
    });
    const halt = (end: () => unknown) => () => { part.stopped = true; write(); void end(); };
    this.running = {stop: halt(request.stop), abandon: halt(request.abandon)};
    repaint();
    let refused: number | null = null;
    try { await request.done; } catch (error) {
      part.error = (error as Error).message;
      refused = error instanceof ServerError ? error.status : null;
    }
    if (frame) cancelAnimationFrame(frame);
    const figures = measure();
    write();
    return {refused, figures};
  }

  // Runs the calls of a part, one after the other. Each step is shown, so that the reader sees what goes out before it does.
  private async runCalls({part, tools: offered, write, round, runs, noCalls}: Around & {round: number; runs: boolean; noCalls: Answer["noCalls"]}) {
    const control = new AbortController(), halt = () => { part.stopped = true; control.abort(); };
    this.running = {stop: halt, abandon: halt};
    const set = (index: number, call: ToolCall) => { part.calls = part.calls!.map((item, at) => (at === index ? call : item)); write(); };
    const step = `Step ${Math.min(round, MOST_ROUNDS)} of at most ${MOST_ROUNDS}`;
    for (const [index, call] of part.calls!.entries()) {
      if (control.signal.aborted) return;
      if (!runs) { set(index, {...call, state: "failed", result: noMoreCalls(noCalls ?? "rounds")}); continue; }
      const show = (what: string) => this.set({step, status: {state: "busy", text: `${step}: ${what}`}});
      show(call.name === "web_search" ? "searching the web" : "using a tool");
      set(index, {...call, state: "running"});
      // The server can have been started again with another provider since the page last asked.
      if (call.name === "web_search") await this.readConfig();
      // A tool that the reader turned off meanwhile does not run any more.
      const now = activeTools(this.state);
      const tools = {date_time: offered.date_time && now.date_time, web_search: offered.web_search && now.web_search};
      const done = await runCall(call, index, {tools, provider: this.state.provider, headers: this.headers, signal: control.signal,
        onWait: () => this.set({step: `${step}, waiting until the server takes another search`})});
      // The last result also says that it is the last.
      const isLast = noCalls && index === part.calls!.length - 1 && done.result !== undefined;
      set(index, isLast ? {...done, result: `${done.result}\n\n${noMoreCalls(noCalls)}`} : done);
    }
    this.set({step: null});
  }

  stop = () => { this.running?.stop(); };
  /** Stops while the page closes. The server would go on for minutes and keep others waiting, for a page that is gone. */
  leave = () => {
    if (!this.running) return;
    this.running.abandon();
    this.save(this.state.chat);
  };
}

// What the steps of one answer share.
interface Around {
  part: Answer;
  tools: Tools;
  write: () => void;
  save: () => void;
  /** Those of the requests before. */
  figures: Figures | null;
}
