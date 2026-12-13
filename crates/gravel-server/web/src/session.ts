// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// What the page does with chats and the server, without showing any of it. It started as `terminal/serve/web/app.js` and
// `chats-ui.js` of Strata (https://github.com/Niko1221/Strata, commit 7db50583). Changed for Gravel: one state that is replaced and
// never changed in place, so that React sees what is new, and only what this server can do.

import {newChat, readChat, requestBody, retry, statsLine} from "./history.ts";
import type {Timing} from "./history.ts";
import {createChatStore, key, values} from "./store.ts";
import {ServerError, startAnswer} from "./stream.ts";
import type {AnswerRequest} from "./stream.ts";
import type {Answer, Chat, Message, Model, Settings} from "./types.ts";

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
  draft: string;
  model: Model | null;
  status: {state: "waiting" | "ready" | "busy" | "problem"; text: string};
  settings: Settings;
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

export class Session {
  private state: State = {
    chats: [], chat: newChat(), busy: false, draft: "", model: null, status: {state: "waiting", text: "Connecting"}, settings: firstSettings(),
    keyNote: null, toasts: [], jump: 0, focus: {turn: 0, always: false},
  };
  private listeners = new Set<() => void>();
  private store = createChatStore({onProblem: (kind) => this.toast({
    memory: "This browser keeps no chats. They are gone when you close the page.",
    full: "This browser has no more room, so this chat is not kept.",
    failed: "This browser could not keep the chat.",
  }[kind])});
  private running: {request: AnswerRequest; stop: () => void} | null = null;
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
    } catch {
      if (check !== this.checks) return;
      if (!this.state.busy) this.set({status: {state: "problem", text: "Server not reachable"}});
      setTimeout(() => { if (check === this.checks) void this.connect(); }, 3000);
    }
  };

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

  // Asks for an answer to the messages as they are.
  private async answer() {
    const {model, settings} = this.state, {id, messages} = this.state.chat;
    const body = requestBody(messages, {model: model?.id ?? "gravel", settings});
    const message: Answer = {role: "assistant", text: "", reasoning: "", time: Date.now()};
    const timing: Timing = {startedAt: performance.now(), firstAt: 0, countedAt: 0, usage: null, resumed: false};
    const started = Date.now();
    const write = () => {
      message.stats = statsLine(timing, this.state.model?.context_length);
      const chat = this.state.chats.find((item) => item.id === id);
      if (chat) this.replace({...chat, time: started, messages: [...messages, {...message}]});
    };
    const save = () => {
      const chat = this.state.chats.find((item) => item.id === id);
      if (chat) this.save(chat);
    };
    let frame = 0, saved = performance.now(), connected = true;
    const paint = () => {
      frame = 0;
      write();
      const text = !connected ? "Reconnecting" : message.text ? "Writing" : message.reasoning ? "Reasoning" : "Reading the prompt";
      if (this.state.busy) this.set({status: {state: "busy", text}});
    };
    const repaint = () => { frame ||= requestAnimationFrame(paint); };
    const request = startAnswer({
      body,
      headers: this.headers,
      onConnection(is) { connected = is; timing.resumed = true; repaint(); },
      onChunk(chunk) {
        const now = performance.now();
        const choice = chunk.choices?.[0];
        const {reasoning_content: reasoning, content} = choice?.delta || {};
        if (reasoning || content) {
          timing.firstAt ||= now;
          timing.countedAt = now;
        }
        if (reasoning) message.reasoning += reasoning;
        if (content) {
          if (message.reasoning && !message.seconds) message.seconds = (now - timing.firstAt) / 1000;
          message.text += content;
        }
        if (choice?.finish_reason === "length") message.limited = true;
        if (chunk.usage) timing.usage = chunk.usage;
        // So that a crash or a full battery does not lose a long answer.
        if (now - saved > 3000) { saved = now; write(); save(); }
        repaint();
      },
    });
    this.running = {request, stop() { message.stopped = true; write(); }};
    write();
    this.set({busy: true, jump: this.state.jump + 1});
    repaint();
    let refused: number | null = null;
    try { await request.done; } catch (error) {
      message.error = (error as Error).message;
      refused = error instanceof ServerError ? error.status : null;
    }
    if (frame) cancelAnimationFrame(frame);
    this.running = null;
    this.set({busy: false});
    write();
    save();
    this.showReady();
    if (refused === 401) this.askForKey();
    if (message.error && !refused) void this.connect();
  }

  stop = () => {
    this.running?.stop();
    void this.running?.request.stop();
  };
  /** Stops while the page closes. The server would go on for minutes and keep others waiting, for a page that is gone. */
  leave = () => {
    if (!this.running) return;
    this.running.stop();
    this.save(this.state.chat);
    this.running.request.abandon();
  };
}
