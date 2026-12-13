// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// Small parts that several views use.

import {useEffect, useLayoutEffect, useRef, useState} from "react";
import type {ButtonHTMLAttributes, ReactNode, SelectHTMLAttributes} from "react";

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

/** A list of choices in the look of the page. */
export function Select({children, className = "", ...rest}: SelectHTMLAttributes<HTMLSelectElement>) {
  return <span className={`select ${className}`}><select {...rest}>{children}</select><Icon name="down"/></span>;
}

/** A dialog over the page. A click beside it closes it, like Escape. */
export function Dialog({id, title, open, onClose, children}: {id: string; title: string; open: boolean; onClose: () => void; children: ReactNode}) {
  const place = useRef<HTMLDialogElement>(null);
  useLayoutEffect(() => {
    const dialog = place.current!;
    if (open && !dialog.open) {
      dialog.showModal();
      // The browser would choose the button that closes it.
      (dialog.querySelector<HTMLElement>("#key") ?? dialog).focus();
    }
    if (!open && dialog.open) dialog.close();
  }, [open]);
  return (
    <dialog id={id} ref={place} tabIndex={-1} aria-label={title} onClick={(event) => { if (event.target === place.current) place.current.close(); }}
      // The browser tells this later, when it can be open again already.
      onClose={() => { if (!place.current!.open) onClose(); }}>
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
