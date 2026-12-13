// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// The conversation and the text field, after `terminal/serve/web/app.js` of Strata (https://github.com/Niko1221/Strata, commit
// 7db50583). Changed for Gravel: React components, and the end stays in view whatever moves it.

import {memo, useCallback, useEffect, useLayoutEffect, useRef, useState} from "react";
import type {RefObject} from "react";

import {AnswerText} from "./answer-text.tsx";
import {isKept} from "./history.ts";
import {watch} from "./ime.ts";
import {CopyButton, Icon, IconButton} from "./parts.tsx";
import {EFFORTS} from "./session.ts";
import type {Session, State} from "./session.ts";
import type {Answer, Message, Question} from "./types.ts";

function QuestionView({message, index, session, busy}: {message: Question; index: number; session: Session; busy: boolean}) {
  return (
    <article className="message user">
      <div className="text">{message.text}</div>
      <div className="actions"><IconButton icon="edit" title="Edit and ask again" disabled={busy} onClick={() => session.editQuestion(index)}/></div>
    </article>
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
      }}><Icon name="chevron"/><span>{done ? `Reasoned for ${message.seconds!.toFixed(1)} s` : "Reasoning"}</span></summary>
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
  opens: boolean;
  letGo: () => void;
}

function AnswerView({message, index, session, running, opens, letGo}: AnswerProps) {
  const remarks = [
    message.stopped && "Stopped.",
    message.limited && "The token limit ended this answer.",
    !running && !isKept(message) && "Without an answer, the model will not see this question again.",
  ].filter(Boolean);
  return (
    <article className="message assistant">
      <Reasoning message={message} thinking={running && !message.text} opens={opens} onOpen={letGo}/>
      <div className={`answer ${running ? "writing" : ""}`}><AnswerText text={message.text}/></div>
      <p className="problem" hidden={!message.error}>{message.error}</p>
      <p className="remark" hidden={!remarks.length}>{remarks.join(" ")}</p>
      <div className="actions">
        <CopyButton title="Copy the answer" text={message.text} hidden={running || !message.text}/>
        <IconButton icon="retry" title="Try again" hidden={running} onClick={() => session.askAgain(index)}/>
        <span className="stats">{message.stats}</span>
      </div>
    </article>
  );
}

interface MessagesProps {
  messages: Message[];
  session: Session;
  busy: boolean;
  opens: boolean;
  letGo: () => void;
}

const MemoQuestion = memo(QuestionView), MemoAnswer = memo(AnswerView);

// A message is only drawn again if it changed, so that a long conversation does not slow down the answer that is written.
const Messages = memo(({messages, session, busy, opens, letGo}: MessagesProps) => messages.map((message, index) => (
  message.role === "user"
    ? <MemoQuestion key={index} message={message} index={index} session={session} busy={busy}/>
    : <MemoAnswer key={index} message={message} index={index} session={session} running={busy && index === messages.length - 1} opens={opens} letGo={letGo}/>)));

interface Follow {
  area: RefObject<HTMLDivElement | null>;
  content: RefObject<HTMLDivElement | null>;
  jump: number;
  hidden: boolean;
}

// Follows the end of the conversation until the reader scrolls up, and again once they are back there.
function useFollow({area: areaRef, content, jump, hidden}: Follow): () => void {
  const state = useRef({following: true, lastTop: 0, readAt: 0});
  const scrollDown = useCallback((force = false) => {
    const area = areaRef.current!;
    if (force) state.current.following = true;
    if (!state.current.following) return;
    area.scrollTop = area.scrollHeight;
    state.current.lastTop = area.scrollTop;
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
      // Text that gets shorter also moves the view up, but leaves it at the end. Positions are rounded, hence the 2.
      if (at.following && up > 2 && distance > 2) at.following = false;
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

interface ComposerProps {
  state: State;
  session: Session;
  area: RefObject<HTMLDivElement | null>;
  hidden: boolean;
  narrow: boolean;
}

function Composer({state, session, area, hidden, narrow}: ComposerProps) {
  const input = useRef<HTMLTextAreaElement>(null), forIme = useRef<(event: KeyboardEvent) => boolean>(() => false);
  const {draft, busy, settings, focus} = state;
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
      {/* Attachments go above the text, once the server takes images. */}
      <textarea id="input" ref={input} rows={1} placeholder="Message" aria-label="Message" enterKeyHint="send" value={draft}
        onInput={(event) => session.setDraft(event.currentTarget.value)}
        onKeyDown={(event) => {
          if (forIme.current(event.nativeEvent) || event.key !== "Enter" || event.shiftKey) return;
          // On a phone, Enter makes a new line, because there is no Shift+Enter.
          if (matchMedia("(pointer: coarse)").matches) return;
          event.preventDefault();
          session.send();
        }}/>
      <div className="composer-bar">
        <label className="effort">Reasoning{" "}
          <select id="effort" value={settings.effort} onChange={(event) => session.changeSettings({effort: event.currentTarget.value})}>
            {EFFORTS.map(([value, name]) => <option key={value} value={value}>{name}</option>)}
          </select></label>
        <span className="spacer"/>
        <span className="note" id="composer-note">Shift+Enter for a new line</span>
        <button className="round-button" id="stop-button" type="button" title="Stop" aria-label="Stop" hidden={!busy} onClick={session.stop}><Icon name="stop"/></button>
        <button className="round-button" id="send-button" type="submit" title="Send" aria-label="Send" hidden={busy} disabled={!draft.trim()}><Icon name="send"/></button>
      </div>
    </form>
  );
}

export function Conversation({state, session, hidden, narrow}: {state: State; session: Session; hidden: boolean; narrow: boolean}) {
  const area = useRef<HTMLDivElement>(null), content = useRef<HTMLDivElement>(null);
  const letGo = useFollow({area, content, jump: state.jump, hidden});
  const {messages} = state.chat;
  return (
    <section className="conversation" aria-label="Conversation">
      <div id="scroll" tabIndex={-1} ref={area}>
        {/* Another chat gets new elements, so that nothing that was opened or chosen stays. */}
        <div id="messages" ref={content}>
          <Messages key={state.chat.id} messages={messages} session={session} busy={state.busy} opens={state.settings.show_reasoning} letGo={letGo}/>
        </div>
        <div id="empty" hidden={messages.length > 0}>
          <img src="web/mark.svg" alt="" width="72" height="72"/>
          <h2>What is on your mind?</h2>
          <p id="empty-note">{state.model ? `${state.model.id} runs on this server.` : "The model runs on this server."} Nothing goes anywhere else.</p>
        </div>
      </div>
      <Composer state={state} session={session} area={area} hidden={hidden} narrow={narrow}/>
    </section>
  );
}
