// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// The page as a whole, after `terminal/serve/web/index.html` and `app.js` of Strata (https://github.com/Niko1221/Strata, commit
// 7db50583). Changed for Gravel: React components, and only what this server has.

import {useCallback, useEffect, useLayoutEffect, useState, useSyncExternalStore} from "react";

import {Conversation} from "./conversation.tsx";
import {Dashboard} from "./dashboard.tsx";
import {AboutDialog, CompactDialog, KeyDialog, SettingsDialog} from "./dialogs.tsx";
import {IconButton, useMedia} from "./parts.tsx";
import {Enlarge, Viewer} from "./pictures.tsx";
import type {Session} from "./session.ts";
import {Sidebar} from "./sidebar.tsx";
import {values} from "./store.ts";
import type {ImageInfo} from "./types.ts";

// The metrics have an address of their own, so that a reload and the browser's back button work. An answer goes on meanwhile.
export const showsMetrics = () => location.hash === "#metrics";

function useWindow<T>(read: () => T, target: Window | Document, event: string): T {
  return useSyncExternalStore(useCallback((change) => {
    target.addEventListener(event, change);
    return () => target.removeEventListener(event, change);
  }, [target, event]), read);
}

const readTheme = () => document.documentElement.dataset.theme === "dark";

function ThemeButton() {
  const [dark, setDark] = useState(readTheme), system = useMedia("(prefers-color-scheme: dark)");
  // The system decides until the reader does.
  useEffect(() => { if (!values.get<string | null>("theme", null)) setDark(system); }, [system]);
  useLayoutEffect(() => {
    const root = document.documentElement, theme = dark ? "dark" : "light";
    if (root.dataset.theme === theme) return;
    // Everything changes at once. Otherwise the new text would be on the old ground for the time of a transition.
    root.classList.add("switching");
    root.dataset.theme = theme;
    // Asking for a style applies it to the page, so that nothing is left to fade once transitions are back.
    void getComputedStyle(document.body).backgroundColor;
    root.classList.remove("switching");
  }, [dark]);
  return <IconButton id="theme-button" icon={dark ? "sun" : "moon"} title="Light or dark" onClick={() => { values.set("theme", dark ? "light" : "dark"); setDark(!dark); }}/>;
}

export function App({session}: {session: Session}) {
  const state = useSyncExternalStore(session.subscribe, session.get);
  const metrics = useWindow(showsMetrics, window, "hashchange"), hiddenTab = useWindow(() => document.hidden, document, "visibilitychange");
  const narrow = useMedia("(max-width: 800px)");
  const [sidebar, setSidebar] = useState(() => !narrow && values.get("sidebar", true));
  const [dialog, setDialog] = useState<"settings" | "about" | null>(null);
  const [enlarged, setEnlarged] = useState<ImageInfo | null>(null);
  const {model, status, toasts} = state;

  // The chats lie over the conversation on a phone and start closed.
  const [wasNarrow, setWasNarrow] = useState(narrow);
  if (narrow !== wasNarrow) { setWasNarrow(narrow); setSidebar(!narrow && values.get("sidebar", true)); }
  useLayoutEffect(() => { document.body.classList.toggle("no-sidebar", !sidebar); }, [sidebar]);
  useEffect(() => { document.title = metrics ? "Gravel metrics" : "Gravel"; }, [metrics]);
  // The server can have changed while nobody looked, and the chat can need a key that the metrics did not.
  useEffect(() => { if (!hiddenTab && !session.get().busy) void session.connect(); }, [hiddenTab, metrics, session]);
  const onOpened = useCallback(() => { if (narrow) setSidebar(false); }, [narrow]);
  const closeDialog = () => setDialog(null);

  return (
    <>
      <header>
        <IconButton id="sidebar-button" icon="menu" title="Chats" aria-controls="sidebar" aria-expanded={sidebar} hidden={metrics}
          onClick={() => { if (!narrow) values.set("sidebar", !sidebar); setSidebar(!sidebar); }}/>
        <img className="brand-mark" src="web/mark.svg" alt="" width="26" height="26"/>
        <h1 className="brand">Gravel</h1>
        <span className="spacer"/>
        <span className="status" id="status" data-state={status.state} title={status.text} role="status"><span className="status-dot"/><span id="status-text">{status.text}</span></span>
        <IconButton id="view-button" icon={metrics ? "chat" : "metrics"} title={metrics ? "Back to the chat" : "Metrics"}
          onClick={() => { location.hash = metrics ? "chat" : "metrics"; }}/>
        <IconButton id="settings-button" icon="settings" title="Settings" onClick={() => setDialog("settings")}/>
        <ThemeButton/>
        <IconButton id="about-button" icon="about" title="About" onClick={() => setDialog("about")}/>
      </header>
      <main id="metrics" aria-label="Metrics" hidden={!metrics}><Dashboard visible={metrics && !hiddenTab}/></main>
      <main id="chat" hidden={metrics}>
        <Sidebar chats={state.chats} open={state.chat.id} session={session} onOpened={onOpened}/>
        <div className="scrim" id="scrim" onClick={() => setSidebar(false)}/>
        <Enlarge value={setEnlarged}><Conversation state={state} session={session} hidden={metrics} narrow={narrow}/></Enlarge>
      </main>
      <SettingsDialog open={dialog === "settings"} onClose={closeDialog} settings={state.settings} session={session}/>
      <AboutDialog open={dialog === "about"} onClose={closeDialog} model={model}/>
      <Viewer store={session.images} image={enlarged} onClose={() => setEnlarged(null)}/>
      <KeyDialog note={state.keyNote} session={session}/>
      <CompactDialog ask={state.compactAsk} session={session}/>
      <div id="toasts" aria-live="polite">
        {toasts.map(({id, text, action}) => (
          <div className="toast" key={id}><span>{text}</span>
            {action && <button type="button" onClick={() => { session.dismiss(id); action.run(); }}>{action.label}</button>}</div>))}
      </div>
    </>
  );
}
