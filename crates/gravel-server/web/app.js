// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// The page, after `terminal/serve/web/app.js` and `chats-ui.js` of Strata (https://github.com/Niko1221/Strata, commit 7db50583).
// Changed for Gravel: modules, elements instead of HTML text, this server's endpoints, and only what it can do.

import {chatTitle, filterChats, groupName, isKept, newChat, readChat, requestBody, retry, statsLine} from "./history.js";
import {createDashboard} from "./dashboard.js";
import {watch} from "./ime.js";
import {show} from "./markdown.js";
import {draw} from "./math.js";
import {createChatStore, key, values} from "./store.js";
import {startAnswer} from "./stream.js";

const $ = (id) => document.getElementById(id);
const narrow = matchMedia("(max-width: 800px)");

// Makes an element. Text only ever goes in as text.
function make(tag, {className = "", text = null, title = null, onclick = null} = {}, children = []) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== null) element.textContent = text;
  if (title) { element.title = title; element.setAttribute("aria-label", title); }
  if (onclick) element.onclick = onclick;
  if (tag === "button") element.type = "button";
  element.append(...children);
  return element;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

const iconButton = (name, title, onclick) => make("button", {className: "icon-button", title, onclick}, [icon(name)]);

function toast(text, action = null) {
  const element = make("div", {className: "toast"}, [make("span", {text})]);
  if (action) element.append(make("button", {text: action.label, onclick() { element.remove(); action.run(); }}));
  $("toasts").append(element);
  setTimeout(() => element.remove(), 6000);
}

async function copy(text, button) {
  try { await navigator.clipboard.writeText(text); } catch {
    // Only HTTPS and localhost have the clipboard above.
    const area = make("textarea");
    area.value = text;
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
  const use = button.querySelector("use");
  use.setAttribute("href", "#i-check");
  setTimeout(() => use.setAttribute("href", "#i-copy"), 1500);
}

// ---------------------------------------------------------------- theme

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $("theme-icon").setAttribute("href", theme === "dark" ? "#i-sun" : "#i-moon");
}
$("theme-button").onclick = () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  setTheme(theme);
  values.set("theme", theme);
};
setTheme(document.documentElement.dataset.theme);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (event) => {
  if (!values.get("theme", null)) setTheme(event.matches ? "dark" : "light");
});

// ---------------------------------------------------------------- server

let model = null;

function headers() {
  return key.get() ? {Authorization: `Bearer ${key.get()}`} : {};
}

function setStatus(state, text) {
  $("status").dataset.state = state;
  $("status-text").textContent = text;
  $("status").title = text;
}
const showReady = () => { if (model && !busy) setStatus("ready", model.id); };

let checks = 0;
// Asks for the model, which tells whether the server is there and takes the key. Tries again until it is.
async function connect() {
  const check = ++checks;
  try {
    const response = await fetch("v1/models", {headers: headers(), cache: "no-store"});
    if (check !== checks) return;
    if (response.status === 401) { needKey(); return; }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    [model] = (await response.json()).data;
    $("about-model").textContent = model.id;
    $("about-context").textContent = `${model.context_length.toLocaleString("en")} tokens, prompt and answer together`;
    $("empty-note").textContent = `${model.id} runs on this server. Nothing goes anywhere else.`;
    showReady();
  } catch {
    if (check !== checks) return;
    if (!busy) setStatus("problem", "Server not reachable");
    setTimeout(() => { if (check === checks) connect(); }, 3000);
  }
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && !busy) connect(); });

function needKey() {
  setStatus("problem", "API key needed");
  // The metrics need none.
  if (showsMetrics()) return;
  openKeyDialog(key.get() ? "The server does not take this key. It is the GRAVEL_API_KEY that the server was started with."
    : "This server asks for a key. It is the GRAVEL_API_KEY that the server was started with.");
}
function openKeyDialog(note) {
  $("key-note").textContent = note;
  $("key").value = key.get();
  if (!$("key-dialog").open) $("key-dialog").showModal();
}
$("key-button").onclick = () => {
  $("settings").close();
  openKeyDialog("Only needed if the server was started with one. It goes nowhere but to this server.");
};
$("key-form").onsubmit = () => { key.set($("key").value.trim(), $("key-remember").checked); $("key").value = ""; connect(); };
$("key-forget").onclick = () => { key.set("", false); $("key").value = ""; $("key-dialog").close(); connect(); };
$("key-close").onclick = () => { $("key").value = ""; $("key-dialog").close(); };

// ---------------------------------------------------------------- settings

const DEFAULTS = {effort: "high", temperature: null, top_p: null, top_k: null, max_tokens: null, show_reasoning: true};
const NUMBERS = ["temperature", "top_p", "top_k", "max_tokens"];
let settings = {...DEFAULTS, ...values.get("settings", {})};
if (![...$("effort").options].some((option) => option.value === settings.effort)) settings.effort = DEFAULTS.effort;

function showSettings() {
  $("effort").value = settings.effort;
  for (const name of NUMBERS) $(name).value = settings[name] ?? "";
  $("show_reasoning").checked = settings.show_reasoning;
}
function saveSettings() { values.set("settings", settings); }
$("effort").onchange = () => { settings.effort = $("effort").value; saveSettings(); };
for (const name of NUMBERS) {
  $(name).oninput = () => {
    // What is out of range is marked, and the dialog stays open.
    if (!$(name).validity.valid) return;
    settings[name] = $(name).value === "" ? null : Number($(name).value);
    saveSettings();
  };
}
$("show_reasoning").onchange = () => { settings.show_reasoning = $("show_reasoning").checked; saveSettings(); };
$("reset-button").onclick = () => { settings = {...DEFAULTS}; saveSettings(); showSettings(); };
$("settings-button").onclick = () => { showSettings(); $("settings").showModal(); };
$("settings").querySelector('[value="cancel"]').formNoValidate = true;
$("about-button").onclick = () => $("about").showModal();
$("about-openai").textContent = new URL("v1", location.href).href;
$("about-anthropic").textContent = new URL(".", location.href).href.replace(/\/$/, "");
for (const dialog of document.querySelectorAll("dialog")) {
  dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); });
}

// ---------------------------------------------------------------- chats

const store = createChatStore({onProblem(kind) {
  toast({memory: "This browser keeps no chats. They are gone when you close the page.",
    full: "This browser has no more room, so this chat is not kept.",
    failed: "This browser could not keep the chat."}[kind]);
}});
let chats = [], chat = newChat();

// Keeps the open chat, or another one that an answer belongs to.
function save(which = chat) {
  if (which.messages.length) store.put(structuredClone(which));
}

function renderList() {
  const rows = [];
  let group = "";
  for (const item of filterChats(chats, $("search").value)) {
    const name = groupName(item.time);
    if (name !== group) rows.push(make("p", {className: "group", text: name}));
    group = name;
    const title = make("button", {className: "chat-title", text: chatTitle(item), onclick() { openChat(item); }});
    title.title = chatTitle(item);
    const row = make("div", {className: `chat${item === chat ? " open" : ""}`}, [title]);
    row.append(iconButton("edit", "Rename", () => renameChat(item, title)), iconButton("delete", "Delete", () => deleteChat(item)));
    rows.push(row);
  }
  if (!rows.length) rows.push(make("p", {className: "note group", text: $("search").value.trim() ? "No chat has these words." : "No chats yet."}));
  $("chat-list").replaceChildren(...rows);
}

function setSidebar(open) {
  document.body.classList.toggle("no-sidebar", !open);
  $("sidebar-button").setAttribute("aria-expanded", String(open));
}
$("sidebar-button").onclick = () => {
  const open = document.body.classList.contains("no-sidebar");
  setSidebar(open);
  if (!narrow.matches) values.set("sidebar", open);
};
$("scrim").onclick = () => setSidebar(false);
narrow.addEventListener("change", () => setSidebar(!narrow.matches && values.get("sidebar", true)));

function showChat(next) {
  chat = next;
  values.set("chat", chat.id);
  renderList();
  renderMessages();
  if (narrow.matches) setSidebar(false); else $("input").focus();
}
function openChat(next) {
  if (busy) { toast("Stop the answer first."); return; }
  if (next !== chat) showChat(next); else if (narrow.matches) setSidebar(false);
}
$("new-button").onclick = () => openChat(chat.messages.length ? newChat() : chat);
$("search").oninput = renderList;

function deleteChat(item) {
  if (busy) { toast("Stop the answer first."); return; }
  chats = chats.filter((other) => other !== item);
  store.remove(item.id);
  if (item === chat) showChat(newChat()); else renderList();
  toast("Chat deleted.", {label: "Undo", run() { chats.push(item); save(item); renderList(); }});
}

function renameChat(item, title) {
  const field = make("input", {className: "field", title: "Name of the chat"});
  field.value = chatTitle(item);
  title.replaceWith(field);
  field.select();
  let done = false;
  const finish = (keep) => {
    if (done) return;
    done = true;
    if (keep) { item.title = field.value.trim(); save(item); }
    renderList();
  };
  const forIme = watch(field);
  field.onkeydown = (event) => {
    if (forIme(event)) return;
    if (event.key === "Enter") finish(true);
    if (event.key === "Escape") finish(false);
  };
  field.onblur = () => finish(true);
}

// ---------------------------------------------------------------- messages

const special = {
  code({lang, text}) {
    const button = iconButton("copy", "Copy the code", () => copy(text, button));
    const head = make("div", {className: "code-head"}, [make("span", {text: lang.split(/\s/)[0] || "text"}), button]);
    return make("div", {className: "code"}, [head, make("pre", {}, [make("code", {text})])]);
  },
  math(formula) {
    const element = make("span", {className: formula.display ? "math-display" : "math", text: formula.raw});
    draw(element, formula);
    return element;
  },
};

// The element of a question.
function questionElement(message, index) {
  const actions = make("div", {className: "actions"}, [
    iconButton("edit", "Edit and ask again", () => editQuestion(index)),
  ]);
  return make("article", {className: "message user"}, [make("div", {className: "text", text: message.text}), actions]);
}

// The element of an answer and what shows its current state.
function answerElement(message, index) {
  const title = make("span");
  const thoughts = make("div", {className: "reasoning-text"});
  const details = make("details", {className: "reasoning"}, [make("summary", {}, [icon("chevron"), title]), thoughts]);
  const answer = make("div", {className: "answer"});
  const problem = make("p", {className: "problem"});
  const remark = make("p", {className: "remark"});
  const copyButton = iconButton("copy", "Copy the answer", () => copy(message.text, copyButton));
  const retryButton = iconButton("retry", "Try again", () => askAgain(index));
  const stats = make("span", {className: "stats"});
  const actions = make("div", {className: "actions"}, [copyButton, retryButton, stats]);
  let touched = false, ours = null;
  details.querySelector("summary").addEventListener("click", () => {
    touched = true;
    // What the reader opens stays where it is.
    if (!details.open) following = false;
  });
  // A long reasoning is only put on the page while it is open.
  const fill = () => {
    if (!details.open) { if (thoughts.firstChild) thoughts.textContent = ""; return; }
    const shown = thoughts.firstChild?.data ?? "";
    const atEnd = thoughts.scrollHeight - thoughts.scrollTop - thoughts.clientHeight < 24;
    if (shown && message.reasoning.startsWith(shown)) thoughts.firstChild.appendData(message.reasoning.slice(shown.length));
    else thoughts.textContent = message.reasoning;
    if (atEnd && ours) thoughts.scrollTop = thoughts.scrollHeight;
  };
  details.addEventListener("toggle", fill);

  function update(running) {
    const thinking = running && !message.text;
    details.hidden = !message.reasoning;
    title.textContent = thinking ? "Reasoning" : message.seconds >= 0.1 ? `Reasoned for ${message.seconds.toFixed(1)} s` : "Reasoning";
    // Open while it is written and closed once the answer starts, unless the reader decided.
    if (!touched) {
      ours = thinking && settings.show_reasoning;
      if (details.open !== ours) details.open = ours;
    }
    fill();
    show(answer, message.text, special);
    answer.classList.toggle("writing", running);
    problem.hidden = !message.error;
    problem.textContent = message.error || "";
    const remarks = [];
    if (message.stopped) remarks.push("Stopped.");
    if (message.limited) remarks.push("The token limit ended this answer.");
    if (!running && !isKept(message)) remarks.push("Without an answer, the model will not see this question again.");
    remark.hidden = !remarks.length;
    remark.textContent = remarks.join(" ");
    copyButton.hidden = running || !message.text;
    retryButton.hidden = running;
    stats.textContent = message.stats || "";
  }
  update(false);
  return {element: make("article", {className: "message assistant"}, [details, answer, problem, remark, actions]), update};
}

function renderMessages() {
  $("empty").hidden = chat.messages.length > 0;
  $("messages").replaceChildren(...chat.messages.map((message, index) => (
    message.role === "user" ? questionElement(message, index) : answerElement(message, index).element)));
  scrollDown(true);
}

// Follows the end of the conversation until the reader scrolls up, and again once they are back there.
let following = true, lastTop = 0;
function scrollDown(force = false) {
  if (force) following = true;
  if (!following) return;
  $("scroll").scrollTop = $("scroll").scrollHeight;
  lastTop = $("scroll").scrollTop;
}
{
  const area = $("scroll");
  area.addEventListener("wheel", (event) => { if (event.deltaY < 0) following = false; }, {passive: true});
  area.addEventListener("keydown", (event) => { if (["PageUp", "ArrowUp", "Home"].includes(event.key)) following = false; });
  area.addEventListener("scroll", () => {
    const top = area.scrollTop, distance = area.scrollHeight - top - area.clientHeight;
    const up = lastTop - top;
    // Text that gets shorter also moves the view up, but leaves it at the end. Positions are rounded, hence the 2.
    if (following && up > 2 && distance > 2) following = false;
    // An event without a movement can still come from before the reader turned the wheel.
    if (!following && up < 0 && distance <= 24) following = true;
    if (!following || distance <= 2) lastTop = top;
  }, {passive: true});
  // The end also moves without new text: formulas are drawn later, the text field grows, and a phone shows its keyboard.
  const observer = new ResizeObserver(() => scrollDown());
  observer.observe(area);
  observer.observe($("messages"));
}

// ---------------------------------------------------------------- answers

let busy = null;

function setBusy(next) {
  busy = next;
  $("stop-button").hidden = !busy;
  $("send-button").hidden = !!busy;
  // A question can only be changed and asked again while nothing is written.
  for (const button of $("messages").querySelectorAll(".message.user .icon-button")) button.disabled = !!busy;
}

function send() {
  const text = $("input").value.trim();
  if (!text || busy) return;
  $("input").value = "";
  fitInput();
  if (!chats.includes(chat)) chats.push(chat);
  chat.messages.push({role: "user", text, time: Date.now()});
  answer();
}

function askAgain(index) {
  if (busy) { toast("Stop the answer first."); return; }
  const kept = retry(chat.messages, index);
  if (!kept) return;
  replaceMessages(kept, "The earlier answer was replaced.");
  answer();
}

// Puts a question back into the composer, without it and what came after it in the chat.
function editQuestion(index) {
  if (busy) { toast("Stop the answer first."); return; }
  const {text} = chat.messages[index];
  replaceMessages(chat.messages.slice(0, index), "Change the question below and send it.");
  renderMessages();
  $("input").value = text;
  fitInput();
  $("input").focus();
}

// Changes the messages, with a way back.
function replaceMessages(messages, text) {
  const edited = chat, before = chat.messages;
  edited.messages = messages;
  toast(text, {label: "Undo", run() {
    if (busy) { toast("Stop the answer first."); return; }
    edited.messages = before;
    if (!chats.includes(edited)) chats.push(edited);
    save(edited);
    if (edited === chat) { $("input").value = ""; fitInput(); renderMessages(); }
  }});
}

// Asks for an answer to the messages as they are.
async function answer() {
  const owner = chat;
  const body = requestBody(owner.messages, {model: model?.id ?? "gravel", settings});
  const message = {role: "assistant", text: "", reasoning: "", time: Date.now()};
  const timing = {startedAt: performance.now(), firstAt: 0, countedAt: 0, usage: null, resumed: false};
  owner.messages.push(message);
  owner.time = Date.now();
  renderList();
  renderMessages();
  const view = answerElement(message, owner.messages.length - 1);
  $("messages").lastChild.replaceWith(view.element);
  view.update(true);
  let frame = 0, saved = performance.now(), connected = true;
  const paint = () => {
    frame = 0;
    message.stats = statsLine(timing, model?.context_length);
    view.update(busy !== null);
    scrollDown();
    const state = !connected ? "Reconnecting" : message.text ? "Writing" : message.reasoning ? "Reasoning" : "Reading the prompt";
    if (busy) setStatus("busy", state);
  };
  const repaint = () => { frame ||= requestAnimationFrame(paint); };
  const request = startAnswer({
    body,
    headers,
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
      if (now - saved > 3000) { saved = now; save(owner); }
      repaint();
    },
  });
  setBusy({request, message, owner});
  repaint();
  let refused = null;
  try { await request.done; } catch (error) {
    message.error = error.message;
    refused = error.status ?? null;
  }
  if (frame) cancelAnimationFrame(frame);
  setBusy(null);
  message.stats = statsLine(timing, model?.context_length);
  view.update(false);
  scrollDown();
  save(owner);
  showReady();
  if (refused === 401) needKey(); else if (message.error && !refused) connect();
}

$("stop-button").onclick = () => {
  if (!busy) return;
  busy.message.stopped = true;
  busy.request.stop();
};
// The server would go on for minutes and keep others waiting, for a page that is gone.
window.addEventListener("pagehide", () => {
  if (!busy) return;
  busy.message.stopped = true;
  save(busy.owner);
  busy.request.abandon();
});

// ---------------------------------------------------------------- views

// The metrics have an address of their own, so that a reload and the browser's back button work. An answer goes on meanwhile.
const showsMetrics = () => location.hash === "#metrics";
const dashboard = createDashboard($("metrics"));
let readAt = 0;

function showView() {
  const metrics = showsMetrics();
  // What is not shown forgets where it was scrolled to.
  if (metrics && !$("chat").hidden) readAt = $("scroll").scrollTop;
  $("chat").hidden = metrics;
  $("metrics").hidden = !metrics;
  $("sidebar-button").hidden = metrics;
  const name = metrics ? "Back to the chat" : "Metrics";
  $("view-button").title = name;
  $("view-button").setAttribute("aria-label", name);
  $("view-icon").setAttribute("href", metrics ? "#i-chat" : "#i-metrics");
  document.title = metrics ? "Gravel metrics" : "Gravel";
  if (metrics && !document.hidden) dashboard.start(); else dashboard.stop();
  if (metrics) return;
  if (following) scrollDown(); else { $("scroll").scrollTop = readAt; lastTop = readAt; }
  fitInput();
}
$("view-button").onclick = () => { location.hash = showsMetrics() ? "chat" : "metrics"; };
window.addEventListener("hashchange", () => { showView(); if (!showsMetrics() && !busy && !model) connect(); });
document.addEventListener("visibilitychange", showView);

// ---------------------------------------------------------------- composer

function fitInput() {
  const input = $("input"), area = $("scroll"), top = area.scrollTop;
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
  // To measure it, the field was low for a moment, which can move the conversation.
  area.scrollTop = top;
  $("send-button").disabled = !input.value.trim();
}
$("input").addEventListener("input", fitInput);
$("composer").onsubmit = (event) => { event.preventDefault(); send(); };
const forIme = watch($("input"));
$("input").addEventListener("keydown", (event) => {
  if (forIme(event) || event.key !== "Enter" || event.shiftKey) return;
  // On a phone, Enter makes a new line, because there is no Shift+Enter.
  if (matchMedia("(pointer: coarse)").matches) return;
  event.preventDefault();
  send();
});

// ---------------------------------------------------------------- start

setSidebar(!narrow.matches && values.get("sidebar", true));
showView();
showSettings();
fitInput();
renderList();
renderMessages();
connect();
await store.start();
chats = [...(await store.all()).map(readChat).filter(Boolean), ...chats];
const last = chats.find((item) => item.id === values.get("chat", ""));
if (last && !busy && !chat.messages.length) chat = last;
renderList();
if (!busy) renderMessages();
if (!narrow.matches && !document.querySelector("dialog[open]")) $("input").focus();
