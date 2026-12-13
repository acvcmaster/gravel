// Sets the theme before the first paint: the one that was chosen, or the system's. It is not a module, so that the browser
// waits for it.
"use strict";
(() => {
  let chosen = null;
  try { chosen = JSON.parse(localStorage.getItem("gravel.theme") ?? "null"); } catch { /* no storage */ }
  const dark = chosen ? chosen === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "dark" : "light";
})();
