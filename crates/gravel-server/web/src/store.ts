// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// What this browser keeps. The chats are from `terminal/serve/web/chatstore.js` of Strata (https://github.com/Niko1221/Strata,
// commit 7db50583), where they came from pull request #1787 by Scotty-Hudson. Changed for Gravel: a module, with Gravel's
// names, and the small values and the API key in the same file.
//
// The server has no place for chats and never stores them. They are in IndexedDB, one record per chat, because a chat can be
// several megabytes and localStorage holds about 5 for the whole page. Where the browser keeps nothing (a private window, a
// full disk), the list lives until the page closes, and `onProblem` is told once.

import type {Chat} from "./types.ts";

// Small values: the theme, the settings, which chat is open.
export const values = {
  get<T>(name: string, fallback: T): T {
    try {
      const value = localStorage.getItem(`gravel.${name}`);
      return value === null ? fallback : JSON.parse(value);
    } catch { return fallback; }
  },
  set(name: string, value: unknown): boolean {
    try { localStorage.setItem(`gravel.${name}`, JSON.stringify(value)); return true; } catch { return false; }
  },
};

// The API key: for this tab, or on request for this browser. It only ever goes into a request header.
let apiKey: string | null = null;
const places = () => [() => sessionStorage, () => localStorage];
export const key = {
  get(): string {
    if (apiKey !== null) return apiKey;
    for (const place of places()) {
      try { apiKey ||= place().getItem("gravel.key"); } catch { /* no storage */ }
    }
    return (apiKey ||= "");
  },
  set(value: string, remember: boolean) {
    apiKey = value;
    for (const place of places()) {
      try { place().removeItem("gravel.key"); } catch { /* no storage */ }
    }
    try { if (value) (remember ? localStorage : sessionStorage).setItem("gravel.key", value); } catch { /* this page only */ }
  },
};

export type StoreProblem = "memory" | "full" | "failed";
const problemOf = (error: DOMException | null): StoreProblem => (error?.name === "QuotaExceededError" ? "full" : "failed");
interface StoreOptions {
  indexedDB?: IDBFactory;
  onProblem?: (kind: StoreProblem) => void;
}
export type ChatStore = ReturnType<typeof createChatStore>;

export function createChatStore({indexedDB: idb = globalThis.indexedDB, onProblem = () => {}}: StoreOptions = {}) {
  let db: IDBDatabase | null = null, told = false;
  const problem = (kind: StoreProblem) => { if (!told) { told = true; onProblem(kind); } };

  function open(): Promise<IDBDatabase | null> {
    return new Promise((resolve) => {
      let request: IDBOpenDBRequest;
      try { request = idb.open("gravel", 1); } catch { resolve(null); return; }
      request.onupgradeneeded = () => request.result.createObjectStore("chats", {keyPath: "id"});
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
      request.onblocked = () => resolve(null);
    });
  }
  // A request that fails because the storage is full aborts its transaction, so that it fires abort and not error.
  function write(run: (chats: IDBObjectStore) => void) {
    if (!db) return;
    const transaction = db.transaction("chats", "readwrite");
    run(transaction.objectStore("chats"));
    const warn = () => problem(problemOf(transaction.error));
    transaction.onerror = warn;
    transaction.onabort = warn;
  }
  return {
    async start() {
      db = await open();
      if (!db) problem("memory");
    },
    // Whatever is there. `readChat` looks at it.
    all(): Promise<unknown[]> {
      return new Promise((resolve) => {
        if (!db) { resolve([]); return; }
        const request = db.transaction("chats", "readonly").objectStore("chats").getAll();
        request.onsuccess = () => resolve(request.result || []);
        request.onerror = () => resolve([]);
        request.transaction!.onabort = () => resolve([]);
      });
    },
    put(chat: Chat) { write((chats) => chats.put(chat)); },
    remove(id: string) { write((chats) => chats.delete(id)); },
  };
}

// The images of all chats, one record each, as files. They have a database of their own: a new version of the other one would be blocked by every
// open tab with an older page, and an older server could not read the chats any more. If the browser keeps none, they are in memory until the page
// closes, and the chats do not suffer.
export type ImageStore = ReturnType<typeof createImageStore>;

export function createImageStore({indexedDB: idb = globalThis.indexedDB, onProblem = () => {}}: StoreOptions = {}) {
  const memory = new Map<string, Blob>();
  let told = false;
  const problem = (kind: StoreProblem) => { if (!told) { told = true; onProblem(kind); } };
  let opening: Promise<IDBDatabase | null> | null = null;
  const open = () => (opening ??= new Promise((resolve) => {
    let request: IDBOpenDBRequest;
    try { request = idb.open("gravel-images", 1); } catch { resolve(null); return; }
    request.onupgradeneeded = () => request.result.createObjectStore("images", {keyPath: "id"});
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => resolve(null);
    request.onblocked = () => resolve(null);
  }));
  async function ask<T>(mode: IDBTransactionMode, run: (images: IDBObjectStore) => IDBRequest<T>): Promise<T | null> {
    const db = await open();
    if (!db) return null;
    return new Promise((resolve, reject) => {
      const transaction = db.transaction("images", mode), request = run(transaction.objectStore("images"));
      transaction.oncomplete = () => resolve(request.result);
      transaction.onabort = () => reject(transaction.error);
    });
  }
  return {
    /** Holds an image until the page closes, for example one that is not sent yet. */
    hold(id: string, blob: Blob) { memory.set(id, blob); },
    /** Keeps images that are held. What cannot be kept stays in memory. */
    async keep(ids: string[]) {
      for (const id of ids) {
        const blob = memory.get(id);
        if (!blob) continue;
        try {
          if (await ask("readwrite", (images) => images.put({id, blob})) === null) { problem("memory"); continue; }
          memory.delete(id);
        } catch (error) { problem(problemOf(error as DOMException | null)); }
      }
    },
    /** An image. Null if it is gone, or if what is there is none. */
    async get(id: string): Promise<Blob | null> {
      const held = memory.get(id);
      if (held) return held;
      const found = await ask<{blob?: unknown} | undefined>("readonly", (images) => images.get(id)).catch(() => null);
      return found?.blob instanceof Blob && ["image/png", "image/jpeg"].includes(found.blob.type) ? found.blob : null;
    },
    /** Deletes all images but these. */
    async sweep(used: Set<string>) {
      for (const id of memory.keys()) if (!used.has(id)) memory.delete(id);
      const ids = await ask("readonly", (images) => images.getAllKeys()).catch(() => null);
      for (const id of ids ?? []) if (!used.has(id as string)) await ask("readwrite", (images) => images.delete(id)).catch(() => null);
    },
  };
}
