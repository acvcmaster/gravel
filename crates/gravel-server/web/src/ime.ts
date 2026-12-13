// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence, see licenses/strata.txt.
//
// From `terminal/serve/web/ime.js` of Strata (https://github.com/Niko1221/Strata, commit 7db50583), as a module.
//
// The Enter that ends a conversion in an input method (Japanese, Chinese, Korean) belongs to the input method. The browsers
// disagree on the order of the events:
//   Chrome, Edge, Firefox:  keydown(Enter, keyCode 229, isComposing true)  ->  compositionend
//   Safari:                 compositionend  ->  keydown(Enter, keyCode 229, isComposing false)
//   WebKitGTK (IBus):       compositionend  ->  keydown(Enter, keyCode 13, isComposing false)
// So a key that is composing or has keyCode 229 is not for the page, and neither is the first Enter within 50 ms of a
// compositionend.

const WINDOW_MS = 50;

interface Key {
  key: string;
  keyCode: number;
  isComposing: boolean;
}

export function createGuard(windowMs = WINDOW_MS) {
  let armedAt: number | null = null;
  return {
    compositionStart() { armedAt = null; },
    compositionEnd(now: number) { armedAt = now; },
    keyDown(event: Key, now: number): boolean {
      const armed = armedAt;
      armedAt = null;                       // the next key of any kind uses it up
      if (event.isComposing || event.keyCode === 229) return true;
      return armed !== null && event.key === "Enter" && now - armed >= 0 && now - armed <= windowMs;
    },
    reset() { armedAt = null; },
  };
}

// Watches a field. The returned function says whether a keydown on it is for the input method.
export function watch(field: HTMLElement): (event: KeyboardEvent) => boolean {
  const guard = createGuard();
  field.addEventListener("compositionstart", () => guard.compositionStart());
  field.addEventListener("compositionend", (event) => guard.compositionEnd(event.timeStamp));
  field.addEventListener("blur", () => guard.reset());
  return (event) => guard.keyDown(event, event.timeStamp);
}
