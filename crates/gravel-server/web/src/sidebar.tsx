// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// The list of chats, after `terminal/serve/web/chats-ui.js` of Strata (https://github.com/Niko1221/Strata, commit 7db50583).
// Changed for Gravel: React components, and only the chats.

import {Fragment, memo, useEffect, useRef, useState} from "react";

import {chatTitle, filterChats, groupName} from "./history.ts";
import {watch} from "./ime.ts";
import {Icon, IconButton} from "./parts.tsx";
import type {Session} from "./session.ts";
import type {Chat} from "./types.ts";

function NameField({chat, onDone}: {chat: Chat; onDone: (name: string | null) => void}) {
  const field = useRef<HTMLInputElement>(null), done = useRef(false), forIme = useRef<(event: KeyboardEvent) => boolean>(() => false);
  useEffect(() => { forIme.current = watch(field.current!); field.current!.select(); }, []);
  const finish = (keep: boolean) => {
    if (done.current) return;
    done.current = true;
    onDone(keep ? field.current!.value : null);
  };
  return (
    <input className="field" title="Name of the chat" aria-label="Name of the chat" ref={field} defaultValue={chatTitle(chat)} onBlur={() => finish(true)}
      onKeyDown={(event) => {
        if (forIme.current(event.nativeEvent)) return;
        if (event.key === "Enter") finish(true);
        if (event.key === "Escape") finish(false);
      }}/>
  );
}

interface RowProps {
  chat: Chat;
  isOpen: boolean;
  session: Session;
  onOpen: (chat: Chat) => void;
}

function Row({chat, isOpen, session, onOpen}: RowProps) {
  const [named, setNamed] = useState(false);
  const title = chatTitle(chat);
  return (
    <div className={`chat ${isOpen ? "open" : ""}`}>
      {named
        ? <NameField chat={chat} onDone={(name) => { setNamed(false); if (name !== null) session.renameChat(chat.id, name); }}/>
        : <button type="button" className="chat-title" title={title} aria-current={isOpen || undefined} onClick={() => onOpen(chat)}>{title}</button>}
      <IconButton icon="edit" title="Rename" onClick={() => setNamed(true)}/>
      <IconButton icon="delete" title="Delete" onClick={() => session.deleteChat(chat)}/>
    </div>
  );
}

interface SidebarProps {
  chats: Chat[];
  open: string;
  session: Session;
  /** Called when a chat was opened. */
  onOpened: () => void;
}

export const Sidebar = memo(({chats, open, session, onOpened}: SidebarProps) => {
  const [query, setQuery] = useState("");
  const found = filterChats(chats, query);
  return (
    <aside id="sidebar" aria-label="Chats">
      <button type="button" className="button" id="new-button" onClick={() => { if (session.newChat()) onOpened(); }}><Icon name="new"/>New chat</button>
      <input className="field" id="search" type="search" placeholder="Search chats" aria-label="Search chats" autoComplete="off" value={query}
        onInput={(event) => setQuery(event.currentTarget.value)}/>
      <div id="chat-list">
        {found.map((chat, index) => {
          const group = groupName(chat.time);
          return (
            <Fragment key={chat.id}>
              {(index === 0 || groupName(found[index - 1].time) !== group) && <p className="group">{group}</p>}
              <Row chat={chat} isOpen={chat.id === open} session={session} onOpen={(next) => { if (session.openChat(next)) onOpened(); }}/>
            </Fragment>
          );
        })}
        {!found.length && <p className="note group">{query.trim() ? "No chat has these words." : "No chats yet."}</p>}
      </div>
      <p className="note">Chats are kept in this browser only.</p>
    </aside>
  );
});
