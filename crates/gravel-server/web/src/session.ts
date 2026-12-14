// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// What the page does with chats and the server, without showing any of it. It started as `terminal/serve/web/app.js` and
// `chats-ui.js` of Strata (https://github.com/Niko1221/Strata, commit 7db50583). Changed for Gravel: one state that is replaced and
// never changed in place, so that React sees what is new, and only what this server can do.

import {cannotCompact, contextUse, continued, figuresOf, imagesOf, newChat, readChat, requestBody, retry, summaryBody} from "./history.ts";
import type {ImageUrl, Timing} from "./history.ts";
import {ImageProblem, MOST_IMAGES, MOST_IMAGES_SENT, MOST_SENT} from "./images.ts";
import {dataUrl, prepare} from "./prepare.ts";
import {createChatStore, createImageStore, key, values} from "./store.ts";
import {ServerError, startAnswer} from "./stream.ts";
import {MOST_FULL, MOST_ROUNDS, noMoreCalls, runCall} from "./tools.ts";
import type {Answer, Chat, Delta, Figures, ImageInfo, Message, Model, Question, Settings, ToolCall, ToolName, Tools, Usage} from "./types.ts";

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

/** An image at the text field, which is not sent yet. */
export interface Attachment {
  key: number;
  /** Null while it is being prepared for the first time. */
  image: ImageInfo | null;
  isWorking: boolean;
  /** Whether it is taken in its original size. */
  original: boolean;
  /** Whether the file that the reader chose is still there, so that the size can be changed. */
  canSwitch: boolean;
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
  attachments: Attachment[];
  /** Why something could not be attached or sent. */
  attachProblem: string | null;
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
  /** The context that a compaction would start from, while the reader is asked whether to compact. */
  compactAsk: {used: number; whole: number} | null;
  /** A summary that is being written for a compaction, or why the last one changed nothing. It is not kept. */
  compaction: Compacting | null;
}

/** A compaction of a chat, as it goes. */
export interface Compacting {
  chat: string;
  /** The summary so far. */
  text: string;
  error: string | null;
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
    chats: [], chat: newChat(), busy: false, step: null, draft: "", attachments: [], attachProblem: null, model: null, status: {state: "waiting", text: "Connecting"}, settings: firstSettings(),
    tools: firstTools(), provider: null, keyNote: null, toasts: [], jump: 0, focus: {turn: 0, always: false}, compactAsk: null, compaction: null,
  };
  private listeners = new Set<() => void>();
  private store = createChatStore({onProblem: (kind) => this.toast({
    memory: "This browser keeps no chats. They are gone when you close the page.",
    full: "This browser has no more room, so this chat is not kept.",
    failed: "This browser could not keep the chat.",
  }[kind])});
  readonly images = createImageStore({onProblem: (kind) => this.toast({
    memory: "This browser keeps no images. They are gone when you close the page.",
    full: "This browser has no more room, so the image is not kept. It is gone when you close the page.",
    failed: "This browser could not keep the image. It is gone when you close the page.",
  }[kind])});
  /** The files that the reader chose, by the key of their attachment. */
  private sources = new Map<number, Blob>();
  private preparing = Promise.resolve();
  private lastAttachment = 0;
  /** Chats that can still come back with Undo. */
  private held = new Set<Chat>();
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
    void this.sweepImages();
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
    this.set({chat, jump: this.state.jump + 1, compaction: null});
    this.focusInput();
  }
  /** Opens a chat. Returns whether it could. */
  openChat = (chat: Chat): boolean => {
    if (this.isWriting()) return false;
    if (chat.id !== this.state.chat.id) this.show(chat);
    return true;
  };
  newChat = (): boolean => this.openChat(this.state.chat.messages.length ? newChat() : this.state.chat);

  // Deletes the images that no chat has any more. The chats of other tabs are in the store only.
  private async sweepImages() {
    const stored = (await this.store.all()).map(readChat).filter((chat) => chat !== null);
    const chats = [...stored, ...this.state.chats, ...this.held, this.state.chat];
    const used = chats.flatMap(({messages}) => messages.flatMap((message) => (message.role === "user" ? message.images ?? [] : [])));
    await this.images.sweep(new Set([...used, ...this.state.attachments.map(({image}) => image)].flatMap((image) => image?.id ?? [])));
  }
  // Keeps the images of a chat as long as it can come back.
  private hold(chat: Chat) {
    this.held.add(chat);
    setTimeout(() => { this.held.delete(chat); void this.sweepImages(); }, TOAST_MS + 1000);
  }

  deleteChat = (chat: Chat) => {
    if (this.isWriting()) return;
    this.set({chats: this.state.chats.filter((item) => item.id !== chat.id)});
    this.store.remove(chat.id);
    this.hold(chat);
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

  /** Attaches files. Each is prepared by itself, one after the other, because a large photo needs much memory. */
  attach = (files: Iterable<Blob>) => {
    this.set({attachProblem: null});
    for (const file of files) {
      if (this.state.attachments.length >= MOST_IMAGES) { this.set({attachProblem: `At most ${MOST_IMAGES} images go with one question.`}); return; }
      const key = ++this.lastAttachment;
      this.sources.set(key, file);
      this.set({attachments: [...this.state.attachments, {key, image: null, isWorking: true, original: false, canSwitch: true}]});
      this.prepareLater(key);
    }
  };
  detach = (key: number) => {
    this.sources.delete(key);
    this.set({attachments: this.state.attachments.filter((attachment) => attachment.key !== key), attachProblem: null});
  };
  /** Takes an image in its original size, or shrinks it. */
  switchSize = (key: number) => {
    this.changeAttachment(key, (attachment) => ({...attachment, original: !attachment.original, isWorking: true}));
    this.prepareLater(key);
  };
  private changeAttachment(key: number, change: (attachment: Attachment) => Attachment) {
    this.set({attachments: this.state.attachments.map((attachment) => (attachment.key === key ? change(attachment) : attachment))});
  }
  private prepareLater(key: number) {
    this.preparing = this.preparing.then(async () => {
      const file = this.sources.get(key), attachment = this.state.attachments.find((item) => item.key === key);
      if (!file || !attachment) return;
      try {
        const {blob, image} = await prepare(file, attachment.original), id = crypto.randomUUID?.() ?? `i${Date.now().toString(36)}${Math.random().toString(36).slice(2)}`;
        // It was removed or switched again meanwhile.
        if (this.state.attachments.find((item) => item.key === key)?.original !== attachment.original) return;
        this.images.hold(id, blob);
        this.changeAttachment(key, (item) => ({...item, image: {id, ...image}, isWorking: false}));
      } catch (error) {
        const why = error instanceof ImageProblem ? error.message : "The image could not be prepared.";
        this.detach(key);
        this.set({attachProblem: why});
      }
    });
  }

  send = () => {
    const text = this.state.draft.trim(), {attachments} = this.state;
    if ((!text && !attachments.length) || this.state.busy || attachments.some(({isWorking}) => isWorking)) return;
    const images = attachments.flatMap(({image}) => image ?? []), before = imagesOf(this.state.chat.messages);
    const bytes = [...before, ...images].reduce((sum, image) => sum + image.bytes, 0);
    // The server would refuse all of it. What was typed and attached stays where it is.
    if (images.length && (bytes > MOST_SENT || before.length + images.length > MOST_IMAGES_SENT)) {
      this.set({attachProblem: "The images of this chat are too much for one request. Every question sends all of them again. Start a new chat, or take fewer or smaller ones."});
      return;
    }
    const chat: Chat = {...this.state.chat, messages: [...this.state.chat.messages, {role: "user", text, time: Date.now(), ...(images.length ? {images} : {})}]};
    for (const {key} of attachments) this.sources.delete(key);
    this.set({draft: "", attachments: [], attachProblem: null});
    this.keep(chat);
    this.replace(chat);
    if (images.length) {
      // The chat first, because another tab deletes images that no chat has.
      this.save(chat);
      void this.images.keep(images.map(({id}) => id));
    }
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
    const {messages} = this.state.chat, question = messages[index];
    if (question.role !== "user") return;
    this.cut(messages.slice(0, index), "Change the question below and send it.");
    const attachments = (question.images ?? []).map((image): Attachment => ({key: ++this.lastAttachment, image, isWorking: false, original: !image.from, canSwitch: false}));
    this.set({draft: question.text, attachments, attachProblem: null, jump: this.state.jump + 1});
    this.focusInput(true);
  };

  // Changes the messages, with a way back.
  private cut(messages: Message[], text: string) {
    const before = this.state.chat, {draft, attachments} = this.state;
    this.hold(before);
    this.replace({...before, messages});
    this.toast(text, {label: "Undo", run: () => {
      if (this.isWriting()) return;
      this.keep(before);
      this.replace(before);
      this.save(before);
      if (before.id === this.state.chat.id) this.set({draft, attachments, attachProblem: null, jump: this.state.jump + 1});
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
    this.set({busy: true, jump: this.state.jump + 1, compaction: null});
    const halt = () => { part.stopped = true; write(); };
    this.running = {stop: halt, abandon: halt};
    const imageUrl = await this.loadImages(messages);
    // How often the model was told that no more calls are possible.
    let told = 0;
    for (let round = 1; !part.stopped; round++) {
      const around = {part, tools, imageUrl, write, save, figures};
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

  // Reads the images of a conversation, for all requests of one answer.
  private async loadImages(messages: Message[]): Promise<ImageUrl> {
    const urls = new Map<string, string>();
    for (const {id} of imagesOf(messages)) {
      const blob = urls.has(id) ? null : await this.images.get(id);
      if (blob) urls.set(id, await dataUrl(blob));
    }
    return ({id}) => urls.get(id) ?? null;
  }

  // Sends one request and reads its answer into a part.
  private async ask(messages: Message[], {part, tools, imageUrl, write, save, figures: before}: Around): Promise<{refused: number | null; figures: Figures | null}> {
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
      body: requestBody(messages, {model: model?.id ?? "gravel", settings, tools, imageUrl}),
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

  // -------------------------------------------------------------- compaction

  /** Asks the reader whether to compact the open chat, because the details are gone for the model once it is. */
  askCompact = () => {
    if (this.isWriting() || cannotCompact(this.state.chat.messages)) return;
    const use = contextUse(this.state.chat.messages);
    if (use) this.set({compactAsk: use});
  };
  closeCompact = () => { this.set({compactAsk: null}); };

  /** Has the model write a summary of the open chat, which then stands for everything before it. Nothing changes if that fails or is stopped. */
  compact = async () => {
    const asked = this.state.compactAsk;
    this.set({compactAsk: null});
    if (!asked || this.isWriting() || cannotCompact(this.state.chat.messages)) return;
    const {id, messages} = this.state.chat, {model, settings} = this.state;
    const got = {text: "", usage: null as Usage | null, limited: false, stopped: false};
    const show = (error: string | null = null) => this.set({compaction: {chat: id, text: got.text, error}});
    let frame = 0;
    const paint = () => { frame = 0; show(); };
    this.set({busy: true, jump: this.state.jump + 1, status: {state: "busy", text: "Summarizing"}});
    show();
    const request = startAnswer({
      body: summaryBody(messages, {model: model?.id ?? "gravel", settings}),
      headers: this.headers,
      onChunk(chunk) {
        const choice = chunk.choices?.[0];
        if (choice?.delta?.content) got.text += choice.delta.content;
        if (choice?.finish_reason === "length") got.limited = true;
        if (chunk.usage) got.usage = chunk.usage;
        frame ||= requestAnimationFrame(paint);
      },
    });
    const halt = (end: () => unknown) => () => { got.stopped = true; void end(); };
    this.running = {stop: halt(request.stop), abandon: halt(request.abandon)};
    let error: string | null = null, refused: number | null = null;
    try { await request.done; } catch (failure) {
      error = (failure as Error).message;
      refused = failure instanceof ServerError ? failure.status : null;
    }
    if (frame) cancelAnimationFrame(frame);
    this.running = null;
    const text = got.text.trim();
    error ??= got.stopped ? "Stopped." : got.limited ? "The token limit ended the summary before it was complete." : text ? null : "The model wrote no summary.";
    this.set({busy: false, step: null});
    this.showReady();
    if (error) {
      show(`${error} Nothing was changed.`);
      if (refused === 401) this.askForKey();
      if (!got.stopped && !refused) void this.connect();
      return;
    }
    const after = got.usage ? got.usage.completion_tokens - (got.usage.completion_tokens_details?.reasoning_tokens ?? 0) : undefined;
    const summary: Question = {role: "user", text, time: Date.now(), summary: {before: asked.used, ...(after === undefined ? {} : {after}), whole: asked.whole}};
    const chat = this.state.chats.find((item) => item.id === id) ?? this.state.chat, compacted = {...chat, messages: [...chat.messages, summary]};
    this.replace(compacted);
    this.save(compacted);
    this.set({compaction: null, jump: this.state.jump + 1});
    this.toast("The earlier conversation was compacted.", {label: "Undo", run: () => {
      const now = this.state.chats.find((item) => item.id === id);
      // Only as long as nothing came after the summary.
      if (this.isWriting() || now?.messages.at(-1) !== summary) return;
      const back = {...now, messages: now.messages.slice(0, -1)};
      this.replace(back);
      this.save(back);
    }});
  };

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
  imageUrl: ImageUrl;
  write: () => void;
  save: () => void;
  /** Those of the requests before. */
  figures: Figures | null;
}
