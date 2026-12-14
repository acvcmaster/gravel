// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// The conversation and the text field, after `terminal/serve/web/app.js` of Strata (https://github.com/Niko1221/Strata, commit
// 7db50583). Changed for Gravel: React components, and the end stays in view whatever moves it.

import {Fragment, memo, useCallback, useEffect, useLayoutEffect, useRef, useState} from "react";
import type {RefObject} from "react";

import {AnswerText} from "./answer-text.tsx";
import {cannotCompact, contextUse, continued, earlierCount, ending, figureList} from "./history.ts";
import {watch} from "./ime.ts";
import {safeUrl} from "./markdown.ts";
import {CopyButton, Icon, IconButton, Select} from "./parts.tsx";
import {AttachButton, Attachments, Pictures, useDrop} from "./pictures.tsx";
import {EFFORTS, activeTools} from "./session.ts";
import type {Compacting, Session, State} from "./session.ts";
import {providerName, providerNote, readArguments} from "./tools.ts";
import type {Answer, Message, Question, ToolCall} from "./types.ts";

const count = (number: number) => number.toLocaleString("en");

// The line where a compaction cut the conversation, and the summary that the model continues from, which is closed.
function SummaryView({message, earlier}: {message: Question; earlier: boolean}) {
  const {before, after} = message.summary ?? {};
  const counts = before !== undefined && after !== undefined ? `: ${count(before)} → ${count(after)} tokens` : "";
  return (
    <section className={`message compacted ${earlier ? "earlier" : ""}`} aria-label="Summary of the earlier conversation">
      <p className="went-on"><span>Earlier conversation compacted{counts}</span></p>
      <details className="reasoning summary-text">
        <summary><Icon name="chevron"/><span>The summary that the model continues from</span></summary>
        <div className="answer"><AnswerText text={message.text}/></div>
      </details>
    </section>
  );
}

function QuestionView({message, index, session, busy, earlier}: {message: Question; index: number; session: Session; busy: boolean; earlier: boolean}) {
  if (message.summary) return <SummaryView message={message} earlier={earlier}/>;
  // What the page wrote for Continue is in the conversation, so it is shown, but it is no question of the reader.
  if (message.auto) return <p className={`message went-on ${earlier ? "earlier" : ""}`} title={message.text}><span>Continued</span></p>;
  return (
    <article className={`message user ${earlier ? "earlier" : ""}`}>
      <div className="question">
        {!!message.images?.length && <Pictures store={session.images} images={message.images}/>}
        {message.text && <div className="text">{message.text}</div>}
      </div>
      <div className="actions"><IconButton icon="edit" title="Edit and ask again" disabled={busy} onClick={() => session.editQuestion(index)}/></div>
    </article>
  );
}

// The sign that something is going on.
const Stones = () => <span className="stones" aria-hidden="true"><i/><i/><i/></span>;

const STATES = {waiting: "Waiting", running: "Running", done: "Done", failed: "Failed", stopped: "Stopped"};

// What a call is, in words. The query is what the model wrote, until it is known what was sent.
function callTitle(call: ToolCall): string {
  if (call.name === "date_time") return "Date and time";
  if (call.name !== "web_search") return `Unknown tool ${call.name}`;
  return "Web search";
}
function callQuery(call: ToolCall): string {
  if (call.sent !== undefined) return call.sent;
  if (call.name !== "web_search") return "";
  const {query} = readArguments(call.arguments) ?? {};
  return typeof query === "string" ? query : "";
}

// A call with everything that went out and came back, so that nothing happens behind the reader's back. All of it is text.
const Call = memo(({call, step, letGo}: {call: ToolCall; step: string | null; letGo: () => void}) => {
  const query = callQuery(call);
  return (
    <details className="call" data-state={call.state}>
      <summary onClick={({currentTarget}) => { if (!(currentTarget.parentElement as HTMLDetailsElement).open) letGo(); }}>
        <Icon name={call.name === "web_search" ? "globe" : call.name === "date_time" ? "clock" : "tool"}/>
        <span className="call-title"><strong>{callTitle(call)}</strong>{query && <q>{query}</q>}</span>
        {call.state === "running" && step && <span className="step">{step}</span>}
        {["waiting", "running"].includes(call.state) ? <Stones/> : call.state !== "done" && <span className="call-state">{STATES[call.state]}</span>}
        <Icon name="chevron"/>
      </summary>
      <div className="call-body">
        <h4>What the model asked for</h4>
        <pre>{call.arguments || "No arguments"}</pre>
        {call.sent !== undefined && <><h4>Sent to {providerName(call.provider)}</h4><pre>{call.sent}</pre></>}
        {!!call.sources?.length && <><h4>Found</h4><ol>{call.sources.map(({title, url}, index) => {
          const href = safeUrl(url);
          return <li key={index}>{href ? <a href={href} title={href} target="_blank" rel="noopener noreferrer nofollow">{title || href}</a> : `${title} ${url}`}</li>;
        })}</ol></>}
        {call.result !== undefined && <><h4>What the model got</h4><pre>{call.result}</pre></>}
      </div>
    </details>
  );
});

// The line under an answer, without the context, which is the pie beside the text field. Chats from before have it as a text.
function Stats({message}: {message: Answer}) {
  if (!message.figures) return <span className="stats">{message.stats}</span>;
  return (
    <span className="stats">{figureList(message.figures).filter(({name}) => name !== "context").map(({name, text, title, share}, index) => (
      <Fragment key={name}>{index > 0 && <span className="dot-between">{" · "}</span>}
        <span className={`figure ${name}`} title={title}>{share !== undefined && <svg className="bar" viewBox="0 0 34 6" aria-hidden="true"><rect className="bar-whole" width="34" height="6" rx="3"/>
          <rect className="bar-part" width={0.34 * share} height="6" rx="3"/></svg>}{text}</span></Fragment>))}</span>
  );
}

interface ReasoningProps {
  message: Answer;
  thinking: boolean;
  /** Whether to open it while it is written. */
  opens: boolean;
  onOpen: () => void;
}

// Open while it is written and closed once the answer starts, unless the reader decided.
function Reasoning({message, thinking, opens, onOpen}: ReasoningProps) {
  const [chosen, setChosen] = useState<boolean | null>(null);
  const text = useRef<HTMLDivElement>(null), atEnd = useRef(true);
  const open = chosen ?? (thinking && opens);
  useLayoutEffect(() => {
    if (open && chosen === null && atEnd.current) text.current!.scrollTop = text.current!.scrollHeight;
  }, [open, chosen, message.reasoning]);
  const done = !thinking && message.seconds !== undefined && message.seconds >= 0.1;
  return (
    <details className="reasoning" hidden={!message.reasoning} open={open}>
      <summary onClick={(event) => {
        event.preventDefault();
        // What the reader opens stays where it is.
        if (!open) onOpen();
        setChosen(!open);
      }}><Icon name="chevron"/><span>{done ? `Reasoned for ${message.seconds!.toFixed(1)} s` : "Reasoning"}</span>
        {thinking && <Stones/>}</summary>
      {/* A long reasoning is only put on the page while it is open. */}
      <div className="reasoning-text" ref={text} onScroll={({currentTarget: area}) => {
        atEnd.current = area.scrollHeight - area.scrollTop - area.clientHeight < 24;
      }}>{open ? message.reasoning : ""}</div>
    </details>
  );
}

interface AnswerProps {
  message: Answer;
  index: number;
  session: Session;
  /** Whether it is being written. */
  running: boolean;
  /** Whether another part of the same answer comes before or after it, with the results of tools. */
  continues: boolean;
  continued: boolean;
  /** Whether this is the end of the conversation, from which it can go on. */
  isEnd: boolean;
  /** Whether the whole answer had searches. */
  searched: boolean;
  step: string | null;
  opens: boolean;
  letGo: () => void;
  /** Whether a compaction after it took it out of what is sent. */
  earlier: boolean;
}

function AnswerView({message, index, session, running, continues, continued: goesOn, isEnd, searched, step, opens, letGo, earlier}: AnswerProps) {
  const calls = message.calls ?? [], thinking = running && !message.text && !calls.length;
  const remark = goesOn || running ? "" : ending(message, searched);
  return (
    <article className={`message assistant ${continues ? "continues" : ""} ${earlier ? "earlier" : ""}`}>
      <Reasoning message={message} thinking={thinking} opens={opens} onOpen={letGo}/>
      <div className={`answer ${running && !calls.length && !(thinking && message.reasoning) ? "writing" : ""}`}><AnswerText text={message.text}/></div>
      {calls.map((call, at) => <Call key={at} call={call} step={call.state === "running" ? step : null} letGo={letGo}/>)}
      <p className="problem" hidden={!message.error}>{message.error}</p>
      <p className="remark" hidden={!remark}>{remark}</p>
      {isEnd && !running && !!continued([message]) && !/^The context is full/.test(remark)
        && <button type="button" className="button go-on" onClick={session.goOn}><Icon name="chevron"/>Continue</button>}
      {!goesOn && <div className="actions">
        <CopyButton title="Copy the answer" text={message.text} hidden={running || !message.text}/>
        <IconButton icon="retry" title="Try again" hidden={running} onClick={() => session.askAgain(index)}/>
        <Stats message={message}/>
      </div>}
    </article>
  );
}

interface MessagesProps {
  messages: Message[];
  session: Session;
  busy: boolean;
  step: string | null;
  opens: boolean;
  letGo: () => void;
}

// Whether the answer that a message belongs to had searches.
function hadSearches(messages: Message[], index: number): boolean {
  for (let at = index, message; (message = messages[at])?.role === "assistant"; at--) if (message.calls?.some(({name}) => name === "web_search")) return true;
  return false;
}

const MemoQuestion = memo(QuestionView), MemoAnswer = memo(AnswerView);

// A message is only drawn again if it changed, so that a long conversation does not slow down the answer that is written.
const Messages = memo(({messages, session, busy, step, opens, letGo}: MessagesProps) => {
  const earlier = earlierCount(messages);
  return messages.map((message, index) => (
    message.role === "user"
      ? <MemoQuestion key={index} message={message} index={index} session={session} busy={busy} earlier={index < earlier}/>
      : <MemoAnswer key={index} message={message} index={index} session={session} running={busy && index === messages.length - 1}
        continues={messages[index - 1]?.role === "assistant"} continued={messages[index + 1]?.role === "assistant"}
        isEnd={index === messages.length - 1} searched={hadSearches(messages, index)} step={index === messages.length - 1 ? step : null} opens={opens} letGo={letGo}
        earlier={index < earlier}/>));
});

// The summary while it is written for a compaction, or why the chat was not compacted. It is not part of the chat.
function CompactingView({compaction, running}: {compaction: Compacting; running: boolean}) {
  return (
    <article className="message assistant compacting" aria-label="Compaction">
      <p className="remark">{running ? <>Summarizing the conversation to compact it <Stones/></> : "The conversation was not compacted."}</p>
      {running && compaction.text && <div className="reasoning-text">{compaction.text}</div>}
      <p className="problem" hidden={!compaction.error}>{compaction.error}</p>
    </article>
  );
}

interface Follow {
  area: RefObject<HTMLDivElement | null>;
  content: RefObject<HTMLDivElement | null>;
  jump: number;
  hidden: boolean;
}

// Follows the end of the conversation until the reader scrolls up, and again once they are back there.
function useFollow({area: areaRef, content, jump, hidden}: Follow): () => void {
  const state = useRef({following: true, lastTop: 0, readAt: 0, height: 0, view: 0});
  const scrollDown = useCallback((force = false) => {
    const area = areaRef.current!, at = state.current;
    if (force) at.following = true;
    at.height = area.scrollHeight;
    at.view = area.clientHeight;
    if (!at.following) return;
    area.scrollTop = area.scrollHeight;
    at.lastTop = area.scrollTop;
  }, [areaRef]);

  useEffect(() => {
    const area = areaRef.current!, at = state.current;
    const onWheel = (event: WheelEvent) => { if (event.deltaY < 0) at.following = false; };
    const onKey = (event: KeyboardEvent) => { if (["PageUp", "ArrowUp", "Home"].includes(event.key)) at.following = false; };
    const onScroll = () => {
      if (area.hidden || !area.clientHeight) return;
      const top = area.scrollTop, distance = area.scrollHeight - top - area.clientHeight;
      at.readAt = top;
      const up = at.lastTop - top;
      // Text that gets shorter also moves the view up, and by the time this is told, it can be longer again. So this is the reader only if
      // the sizes are still those of the last time that the page went to the end. Otherwise the observer below is about to go there again.
      // Positions are rounded, hence the 2.
      const isSettled = area.scrollHeight === at.height && area.clientHeight === at.view;
      if (at.following && isSettled && up > 2 && distance > 2) at.following = false;
      // An event without a movement can still come from before the reader turned the wheel.
      if (!at.following && up < 0 && distance <= 24) at.following = true;
      if (!at.following || distance <= 2) at.lastTop = top;
    };
    area.addEventListener("wheel", onWheel, {passive: true});
    area.addEventListener("keydown", onKey);
    area.addEventListener("scroll", onScroll, {passive: true});
    // The end also moves without new text: formulas are drawn later, the text field grows, and a phone shows its keyboard.
    const observer = new ResizeObserver(() => scrollDown());
    observer.observe(area);
    observer.observe(content.current!);
    return () => {
      area.removeEventListener("wheel", onWheel);
      area.removeEventListener("keydown", onKey);
      area.removeEventListener("scroll", onScroll);
      observer.disconnect();
    };
  }, [areaRef, content, scrollDown]);

  useLayoutEffect(() => { scrollDown(true); }, [jump, scrollDown]);
  // What is not shown forgets where it was scrolled to.
  useLayoutEffect(() => {
    if (hidden) return;
    const at = state.current;
    if (at.following) scrollDown(); else { areaRef.current!.scrollTop = at.readAt; at.lastTop = at.readAt; }
  }, [hidden, areaRef, scrollDown]);
  return useCallback(() => { state.current.following = false; }, []);
}

// How full the context is, as a pie: the share by its shape and the exact numbers on hover, focus and touch.
const NEARLY_FULL = 0.8;
// The smallest slice, so that the circle is never empty once something is used.
const LEAST_SLICE = 0.06;

interface PieProps {
  messages: Message[];
  /** What the images at the text field will take. */
  attached: number;
  /** The size of the context before anything was counted. */
  length: number;
  busy: boolean;
  session: Session;
}

// A click, Enter or Space on it compacts the chat, after a question. A tap shows the numbers instead, as hovering does, with a button to compact.
function ContextPie({messages, attached, length, busy, session}: PieProps) {
  const [open, setOpen] = useState<"" | "note" | "touch">(""), pointer = useRef(""), counted = contextUse(messages);
  if (!counted && !(attached && length)) return null;
  const use = {used: (counted?.used ?? 0) + attached, whole: counted?.whole ?? length};
  const share = Math.min(1, use.used / use.whole), percent = Math.floor(share * 100), isFull = share >= NEARLY_FULL;
  const slice = Math.max(LEAST_SLICE, share), [x, y] = [10 + 7 * Math.sin(2 * Math.PI * slice), 10 - 7 * Math.cos(2 * Math.PI * slice)];
  const exact = `${count(use.used)} of ${count(use.whole)} tokens`;
  const why = busy ? "It can be compacted once the answer is written." : cannotCompact(messages);
  const action = why || "Click the pie, or press Enter, to compact the chat: the model then continues from a summary of it.";
  return (
    <span className="context-box" onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setOpen(""); }}>
      <button type="button" id="context" className={isFull ? "full" : ""} aria-label={`Context: ${exact} used, ${percent}%${isFull ? ", nearly full" : ""}`}
        aria-describedby="context-action" aria-disabled={why ? true : undefined} onPointerDown={(event) => { pointer.current = event.pointerType; }}
        onPointerEnter={(event) => { if (event.pointerType !== "touch") setOpen("note"); }} onPointerLeave={(event) => { if (event.pointerType !== "touch") setOpen(""); }}
        onFocus={() => setOpen((was) => was || "note")} onClick={(event) => {
          // Enter and Space make a click without a pointer.
          if (event.detail > 0 && pointer.current === "touch") { setOpen("touch"); return; }
          if (!why) session.askCompact();
        }}>
        <svg viewBox="0 0 20 20" aria-hidden="true"><circle className="pie-whole" cx="10" cy="10" r="8.5"/>
          {share >= 1 ? <circle className="pie-part" cx="10" cy="10" r="7"/>
            : <path className="pie-part" d={`M10 10V3A7 7 0 ${share > 0.5 ? 1 : 0} 1 ${x.toFixed(3)} ${y.toFixed(3)}Z`}/>}</svg>
        {isFull && <span>{percent}%</span>}
      </button>
      <span id="context-action" hidden>{action}</span>
      {open && <span className="context-note" role="tooltip"><strong>{exact}</strong> of the context are used by this chat{attached ? `, with ${count(attached)} for the attached images` : ""}, {percent}%.
        {isFull ? " It is nearly full: the model cannot go on when it is. Compact it, or start a new chat for another subject." : ""}
        <span className="context-action">{open === "touch" && !why ? "Compacting has the model continue from a summary of this chat." : action}</span>
        {open === "touch" && !why && <button type="button" className="button primary" id="compact-touch" onClick={() => { setOpen(""); session.askCompact(); }}>Compact</button>}</span>}
    </span>
  );
}

function ToolSwitch({name, icon, title, on, session}: {name: "date_time" | "web_search"; icon: string; title: string; on: boolean; session: Session}) {
  return (
    <button type="button" className="switch" id={`tool-${name}`} aria-pressed={on} title={title} onClick={() => session.switchTool(name)}>
      <Icon name={icon}/><span>{name === "web_search" ? "Search" : "Time"}</span></button>
  );
}

interface ComposerProps {
  state: State;
  session: Session;
  area: RefObject<HTMLDivElement | null>;
  hidden: boolean;
  narrow: boolean;
}

function Composer({state, session, area, hidden, narrow}: ComposerProps) {
  const input = useRef<HTMLTextAreaElement>(null), forIme = useRef<(event: KeyboardEvent) => boolean>(() => false);
  const {draft, busy, settings, focus, tools, attachments} = state;
  const attached = attachments.reduce((sum, {image}) => sum + (image?.tokens ?? 0), 0), isPreparing = attachments.some(({isWorking}) => isWorking);
  useEffect(() => { forIme.current = watch(input.current!); }, []);
  useLayoutEffect(() => {
    if (hidden) return;
    const field = input.current!, conversation = area.current!, top = conversation.scrollTop;
    field.style.height = "auto";
    field.style.height = `${field.scrollHeight}px`;
    // To measure it, the field was low for a moment, which can move the conversation.
    conversation.scrollTop = top;
  }, [draft, hidden, area]);
  // On a phone, the focus opens the keyboard, so it is only taken when the reader is about to write.
  const isNarrow = useRef(narrow);
  isNarrow.current = narrow;
  useEffect(() => {
    if (focus.turn && (focus.always || !isNarrow.current) && !document.querySelector("dialog[open]")) input.current!.focus();
  }, [focus]);
  return (
    <form id="composer" onSubmit={(event) => { event.preventDefault(); session.send(); }}>
      <Attachments attachments={attachments} problem={state.attachProblem} session={session}/>
      <textarea id="input" ref={input} rows={1} placeholder="Message" aria-label="Message" enterKeyHint="send" value={draft}
        onInput={(event) => session.setDraft(event.currentTarget.value)}
        onPaste={(event) => {
          // Office programs put a picture of the text beside the text.
          const files = [...event.clipboardData.files];
          if (!files.length || event.clipboardData.getData("text/plain")) return;
          event.preventDefault();
          session.attach(files);
        }}
        onKeyDown={(event) => {
          if (forIme.current(event.nativeEvent) || event.key !== "Enter" || event.shiftKey) return;
          // On a phone, Enter makes a new line, because there is no Shift+Enter.
          if (matchMedia("(pointer: coarse)").matches) return;
          event.preventDefault();
          session.send();
        }}/>
      <div className="composer-bar">
        <AttachButton session={session}/>
        <label className="effort"><span>Reasoning</span>
          <Select id="effort" value={settings.effort} onChange={(event) => session.changeSettings({effort: event.currentTarget.value})}>
            {EFFORTS.map(([value, name]) => <option key={value} value={value}>{name}</option>)}
          </Select></label>
        <ToolSwitch name="date_time" icon="clock" on={tools.date_time} session={session} title="Let the model ask this browser for the date and time"/>
        {state.provider !== null && <ToolSwitch name="web_search" icon="globe" on={tools.web_search} session={session}
          title={`Let the model search the web. The search words ${providerNote(state.provider)}`}/>}
        <span className="spacer"/>
        <ContextPie messages={state.chat.messages} attached={attached} length={state.model?.context_length ?? 0} busy={busy} session={session}/>
        <button className="round-button" id="stop-button" type="button" title="Stop" aria-label="Stop" hidden={!busy} onClick={session.stop}><Icon name="stop"/></button>
        <button className="round-button" id="send-button" type="submit" title="Send" aria-label="Send" hidden={busy} disabled={(!draft.trim() && !attachments.length) || isPreparing}><Icon name="send"/></button>
      </div>
      {activeTools(state).web_search && <p className="note" id="search-note">Web search is on: the model's search words, which can come from this chat, {providerNote(state.provider)}</p>}
    </form>
  );
}

const STARTERS: [string, string][] = [
  ["clock", "What day is it today, and how many days are left in this year?"],
  ["code", "Write a Rust function that finds the longest word in a text, with a test."],
  ["formula", "Why is the sum of the first n odd numbers n²? Show it with formulas."],
];

function Empty({state, session}: {state: State; session: Session}) {
  return (
    <div id="empty" hidden={state.chat.messages.length > 0}>
      <img src="web/mark.svg" alt="" width="84" height="84"/>
      <h2>What is on your mind?</h2>
      <p id="empty-note">{state.model ? `${state.model.id} runs on this server.` : "The model runs on this server."}{" "}
        {activeTools(state).web_search ? "Only the words of a web search go elsewhere." : "Nothing goes anywhere else."}</p>
      <div className="starters">{STARTERS.map(([icon, text]) => (
        <button type="button" key={text} onClick={() => session.startDraft(text)}><Icon name={icon}/><span>{text}</span></button>))}</div>
    </div>
  );
}

export function Conversation({state, session, hidden, narrow}: {state: State; session: Session; hidden: boolean; narrow: boolean}) {
  const area = useRef<HTMLDivElement>(null), content = useRef<HTMLDivElement>(null);
  const letGo = useFollow({area, content, jump: state.jump, hidden});
  const {messages} = state.chat, isOver = useDrop(hidden ? null : session.attach);
  return (
    <section className="conversation" aria-label="Conversation">
      {isOver && <div className="drop"><Icon name="image"/>Drop images here</div>}
      <div id="scroll" tabIndex={-1} ref={area}>
        {/* Another chat gets new elements, so that nothing that was opened or chosen stays. */}
        <div id="messages" ref={content}>
          <Messages key={state.chat.id} messages={messages} session={session} busy={state.busy} step={state.step} opens={state.settings.show_reasoning} letGo={letGo}/>
          {state.compaction?.chat === state.chat.id && <CompactingView compaction={state.compaction} running={state.busy}/>}
        </div>
        <Empty state={state} session={session}/>
      </div>
      <Composer state={state} session={session} area={area} hidden={hidden} narrow={narrow}/>
    </section>
  );
}
