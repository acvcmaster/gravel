// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// The settings, the API key, About, and the question before a compaction.

import {useRef, useState} from "react";

import {Dialog, DialogHead, IconButton} from "./parts.tsx";
import type {Session, State} from "./session.ts";
import {key} from "./store.ts";
import type {Model, Settings} from "./types.ts";

type NumberName = "temperature" | "top_p" | "top_k" | "max_tokens";
interface NumberProps {
  name: NumberName;
  settings: Settings;
  session: Session;
  min: number;
  max?: number;
  step: number | "any";
  placeholder: string;
}

function NumberField({name, settings, session, ...rest}: NumberProps) {
  return (
    <input className="field" id={name} type="number" inputMode={rest.step === "any" ? "decimal" : "numeric"} defaultValue={settings[name] ?? ""} {...rest}
      onInput={({currentTarget: field}) => {
        // What is out of range is marked, and the dialog stays open.
        if (field.validity.valid) session.changeSettings({[name]: field.value === "" ? null : Number(field.value)});
      }}/>
  );
}

interface DialogProps {
  open: boolean;
  onClose: () => void;
}

export function SettingsDialog({open, onClose, settings, session}: DialogProps & {settings: Settings; session: Session}) {
  // The fields belong to the reader while the dialog is open. They start again when it opens and with Reset.
  const [resets, setResets] = useState(0);
  const shared = {settings, session};
  return (
    <Dialog id="settings" title="Settings" open={open} onClose={onClose}>
      <form method="dialog" key={`${open} ${resets}`}>
        <DialogHead title="Settings"/>
        <p className="note">An empty field leaves the choice to the server.</p>
        <label>Temperature <span className="note">0 to 2, where 0 always takes the most likely token</span>
          <NumberField name="temperature" min={0} max={2} step="any" placeholder="Default" {...shared}/></label>
        <label>Token limit <span className="note">reasoning and answer together</span>
          <NumberField name="max_tokens" min={1} step={1} placeholder="Until it is done" {...shared}/></label>
        <div className="columns">
          <label>Top-p <NumberField name="top_p" min={0} max={1} step="any" placeholder="Default" {...shared}/></label>
          <label>Top-k <NumberField name="top_k" min={1} max={64} step={1} placeholder="Default" {...shared}/></label>
        </div>
        <label className="check"><input id="show_reasoning" type="checkbox" checked={settings.show_reasoning}
          onChange={(event) => session.changeSettings({show_reasoning: event.currentTarget.checked})}/> Open the reasoning while it is written</label>
        <div className="dialog-actions">
          <button className="button" id="key-button" type="button" onClick={() => {
            onClose();
            session.openKey("Only needed if the server was started with one. It goes nowhere but to this server.");
          }}>API key</button>
          <span className="spacer"/>
          <button className="button" id="reset-button" type="button" onClick={() => { session.resetSettings(); setResets(resets + 1); }}>Reset</button>
          <button className="button primary" value="done">Done</button></div>
      </form>
    </Dialog>
  );
}

export function KeyDialog({note, session}: {note: string | null; session: Session}) {
  const field = useRef<HTMLInputElement>(null), remember = useRef<HTMLInputElement>(null);
  return (
    <Dialog id="key-dialog" title="API key" open={note !== null} onClose={() => session.openKey(null)}>
      {/* The key is only in the field while the dialog is open. */}
      <form id="key-form" key={`${note !== null}`} onSubmit={(event) => { event.preventDefault(); session.useKey(field.current!.value, remember.current!.checked); }}>
        <div className="dialog-head"><h2>API key</h2>
          <button className="icon-button" id="key-close" type="button" aria-label="Close" onClick={() => session.openKey(null)}>
            <svg className="icon" aria-hidden="true"><use href="#i-close"/></svg></button></div>
        <p id="key-note">{note}</p>
        <label>Key <input className="field" id="key" ref={field} type="password" autoComplete="off" spellCheck={false} defaultValue={note === null ? "" : key.get()}/></label>
        <label className="check"><input id="key-remember" ref={remember} type="checkbox"/> Remember it in this browser. Otherwise this tab forgets it when it closes.</label>
        <div className="dialog-actions"><span className="spacer"/>
          <button className="button" id="key-forget" type="button" onClick={() => session.useKey("", false)}>Forget the key</button>
          <button className="button primary">Use this key</button></div>
      </form>
    </Dialog>
  );
}

// Asks before a compaction, because what the summary leaves out is gone for the model.
export function CompactDialog({ask, session}: {ask: State["compactAsk"]; session: Session}) {
  const count = (number = 0) => number.toLocaleString("en");
  return (
    <Dialog id="compact-dialog" title="Compact this chat" open={ask !== null} onClose={session.closeCompact}>
      <form onSubmit={(event) => { event.preventDefault(); void session.compact(); }}>
        <div className="dialog-head"><h2>Compact this chat</h2>
          <IconButton icon="close" title="Close" onClick={session.closeCompact}/></div>
        <p>This chat now uses <strong>{count(ask?.used)} of {count(ask?.whole)} tokens</strong> of the context. The model will write a summary of it,
          and from then on continues from the summary alone.</p>
        <p className="note">What the summary leaves out is gone for the model. The earlier messages stay here, dimmed, and so does the summary.</p>
        <div className="dialog-actions"><span className="spacer"/>
          <button className="button" type="button" onClick={session.closeCompact}>Cancel</button>
          <button className="button primary" id="compact-button">Compact</button></div>
      </form>
    </Dialog>
  );
}

const outside = {target: "_blank", rel: "noopener noreferrer"};

export function AboutDialog({open, onClose, model}: DialogProps & {model: Model | null}) {
  return (
    <Dialog id="about" title="About" open={open} onClose={onClose}>
      <form method="dialog">
        <DialogHead title="About"/>
        <dl>
          <dt>Model</dt><dd>{model?.id ?? "Not known yet"}</dd>
          <dt>Context</dt><dd>{model ? `${model.context_length.toLocaleString("en")} tokens, prompt and answer together` : "Not known yet"}</dd>
          <dt>OpenAI API</dt><dd><code>{new URL("v1", location.href).href}</code></dd>
          <dt>Anthropic API</dt><dd><code>{new URL(".", location.href).href.replace(/\/$/, "")}</code></dd>
        </dl>
        <p>Gravel is an inference engine for one model on NVIDIA Blackwell. MIT licence, Copyright (c) 2026 The Gravel Engine contributors.</p>
        <p id="credit">Based on the web UI of <a href="https://github.com/Niko1221/Strata" {...outside}>Strata</a>
          , <a href="web/licenses/strata.txt" target="_blank">MIT licence</a>, Copyright (c) 2026 Niko1221 and the Strata contributors. Gravel changed
          it, and is a separate project that they do not endorse. Formulas are drawn with <a href="https://katex.org" {...outside}>KaTeX</a>
          , <a href="web/licenses/katex.txt" target="_blank">MIT licence</a>, Copyright (c) 2013-2020 Khan Academy and other contributors. The page is
          made with <a href="https://react.dev" {...outside}>React</a>, <a href="web/licenses/react.txt" target="_blank">MIT licence</a>, Copyright (c)
          Meta Platforms, Inc. and affiliates.</p>
      </form>
    </Dialog>
  );
}
