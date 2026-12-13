// Drives an installed Firefox, without a window, over WebDriver BiDi. Needs Node 22 or later and no packages.

import {spawn} from "node:child_process";
import {mkdtemp, rm, writeFile} from "node:fs/promises";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {createInterface} from "node:readline";

// Waits for a line of a process that a pattern matches.
export function lineOf(stream, pattern) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`no line like ${pattern} in 60 s`)), 60000);
    createInterface({input: stream}).on("line", (line) => {
      const m = pattern.exec(line);
      if (m) { clearTimeout(timer); resolve(m); }
    });
  });
}

const sleep = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

export async function startFirefox() {
  const profile = await mkdtemp(join(tmpdir(), "gravel-firefox-"));
  // No telemetry, updates or anything else from elsewhere.
  await writeFile(join(profile, "user.js"), [
    ["browser.shell.checkDefaultBrowser", false], ["datareporting.policy.dataSubmissionEnabled", false],
    ["app.update.enabled", false], ["network.captive-portal-service.enabled", false], ["network.connectivity-service.enabled", false],
    ["browser.safebrowsing.downloads.enabled", false], ["extensions.getAddons.cache.enabled", false],
    ["services.settings.server", "data:,"], ["toolkit.telemetry.reportingpolicy.firstRun", false],
  ].map(([name, value]) => `user_pref(${JSON.stringify(name)}, ${JSON.stringify(value)});\n`).join(""));
  const firefox = spawn("firefox", ["--headless", "--no-remote", "--profile", profile, "--remote-debugging-port=0"],
    {stdio: ["ignore", "ignore", "pipe"]});
  const [, address] = await lineOf(firefox.stderr, /WebDriver BiDi listening on (ws:\S+)/);
  const socket = new WebSocket(`${address}/session`);
  await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
  const waiting = new Map(), logs = [];
  let next = 0;
  socket.onmessage = ({data}) => {
    const message = JSON.parse(data);
    if (message.type === "event") { logs.push(message); return; }
    const {resolve, reject} = waiting.get(message.id);
    waiting.delete(message.id);
    if (message.type === "error") reject(new Error(`${message.error}: ${message.message}`)); else resolve(message.result);
  };
  const call = (method, params) => new Promise((resolve, reject) => {
    waiting.set(++next, {resolve, reject});
    socket.send(JSON.stringify({id: next, method, params}));
  });
  await call("session.new", {capabilities: {}});
  await call("session.subscribe", {events: ["log.entryAdded", "network.beforeRequestSent"]});

  async function openTab() {
    const {context} = await call("browsingContext.create", {type: "tab"});
    const tab = {
      context,
      size: (width, height) => call("browsingContext.setViewport", {context, viewport: {width, height}}),
      open: (url) => call("browsingContext.navigate", {context, url, wait: "complete"}),
      // Runs a function on the page and returns its result, which must be JSON.
      async run(code, ...values) {
        const {result, exceptionDetails} = await call("script.callFunction", {
          functionDeclaration: `async (json) => JSON.stringify(await (${code})(...JSON.parse(json)) ?? null)`,
          arguments: [{type: "string", value: JSON.stringify(values)}], target: {context}, awaitPromise: true,
          userActivation: true,
        });
        if (exceptionDetails) throw new Error(exceptionDetails.text);
        return JSON.parse(result.value);
      },
      async until(what, code, ...values) {
        for (let i = 0; i < 200; i++) {
          const value = await tab.run(code, ...values);
          if (value) return value;
          await sleep(50);
        }
        throw new Error(`timed out: ${what}. The page says: ${await tab.run(() => document.body.innerText.slice(0, 1500))}`);
      },
      // Chooses files in a file field, as the system's dialog does.
      async choose(selector, ...files) {
        const {result} = await call("script.evaluate", {expression: `document.querySelector(${JSON.stringify(selector)})`, target: {context}, awaitPromise: false});
        await call("input.setFiles", {context, element: {sharedId: result.sharedId}, files});
      },
      async press(...keys) {
        const actions = keys.flatMap((value) => [{type: "keyDown", value}, {type: "keyUp", value}]);
        await call("input.performActions", {context, actions: [{type: "key", id: "keyboard", actions}]});
      },
      // Turns the wheel over a point, down for a positive distance.
      wheel: (x, y, deltaY) => call("input.performActions", {context, actions: [{type: "wheel", id: "wheel",
        actions: [{type: "scroll", x, y, deltaX: 0, deltaY}]}]}),
      async screenshot(path) {
        // What fades or moves gets to its end first. What pulses forever has none.
        await tab.run(() => Promise.allSettled(document.getAnimations().filter((animation) => animation.effect.getComputedTiming().iterations !== Infinity)
          .map((animation) => animation.finished)).then(() => null));
        const {data} = await call("browsingContext.captureScreenshot", {context});
        await writeFile(path, Buffer.from(data, "base64"));
      },
      close: () => call("browsingContext.close", {context}),
    };
    return tab;
  }

  return {
    openTab,
    logs,
    async stop() {
      socket.close();
      const ended = new Promise((resolve) => { firefox.on("exit", resolve); });
      firefox.kill();
      await ended;
      await rm(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 200});
    },
  };
}
