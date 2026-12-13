// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// Small parts that several views use.

import {useEffect, useRef, useState} from "react";
import type {ButtonHTMLAttributes, ReactNode} from "react";

/** An icon by the name of its symbol in `index.html`. */
export function Icon({name, className = ""}: {name: string; className?: string}) {
  return <svg className={`icon ${className}`} aria-hidden="true"><use href={`#i-${name}`}/></svg>;
}

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement>;

export function IconButton({icon, title, ...rest}: ButtonProps & {icon: string; title: string}) {
  return <button type="button" className="icon-button" title={title} aria-label={title} {...rest}><Icon name={icon}/></button>;
}

async function copy(text: string) {
  try { await navigator.clipboard.writeText(text); } catch {
    // Only HTTPS and localhost have the clipboard above.
    const area = document.createElement("textarea");
    area.value = text;
    document.body.append(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
}

export function CopyButton({text, title, hidden}: {text: string; title: string; hidden?: boolean}) {
  const [done, setDone] = useState(false);
  useEffect(() => {
    if (!done) return undefined;
    const timer = setTimeout(() => setDone(false), 1500);
    return () => clearTimeout(timer);
  }, [done]);
  return <IconButton icon={done ? "check" : "copy"} title={title} hidden={hidden} onClick={() => { void copy(text).then(() => setDone(true)); }}/>;
}

/** A dialog over the page. A click beside it closes it, like Escape. */
export function Dialog({id, title, open, onClose, children}: {id: string; title: string; open: boolean; onClose: () => void; children: ReactNode}) {
  const place = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = place.current!;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);
  return (
    <dialog id={id} ref={place} aria-label={title} onClose={onClose} onClick={(event) => { if (event.target === place.current) place.current.close(); }}>
      {children}
    </dialog>
  );
}

/** The top of a dialog. Its button closes the form around it. */
export function DialogHead({title}: {title: string}) {
  return (
    <div className="dialog-head"><h2>{title}</h2>
      <button className="icon-button" value="cancel" formNoValidate aria-label="Close"><Icon name="close"/></button></div>
  );
}

/** Whether a media query matches, and whenever that changes. */
export function useMedia(query: string): boolean {
  const [matches, setMatches] = useState(() => matchMedia(query).matches);
  useEffect(() => {
    const list = matchMedia(query), change = () => setMatches(list.matches);
    list.addEventListener("change", change);
    return () => list.removeEventListener("change", change);
  }, [query]);
  return matches;
}
