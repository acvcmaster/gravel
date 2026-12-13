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
    const warn = () => problem(transaction.error?.name === "QuotaExceededError" ? "full" : "failed");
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
