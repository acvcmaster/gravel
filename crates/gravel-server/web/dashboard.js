// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// The metrics view. Which panels there are was decided after the Monitor of Strata's web UI, see docs/spec/web-ui.md. The code is
// Gravel's. Everything comes from /metrics, which is public and holds nothing of any conversation. It is only asked for while the
// view can be seen.

import {html, meter, stackedBar, timeChart} from "./charts.js";
import {INTERVAL, MOST_TEXT, cardsOf, createHistory, draftersOf, format, parseMetrics, summary, tiersOf} from "./metrics.js";

const TIERS = {
  main: {label: "Main card", look: "s1"},
  peer: {label: "Second card", look: "s2"},
  ram: {label: "RAM, on the CPU", look: "s3"},
};
const PURPOSES = [["experts", "Experts", "s1"], ["dense", "Other weights", "s2"], ["kv", "Context (KV)", "s3"],
  ["scratch", "Work buffers", "s4"], ["drafter", "Drafter", "s5"]];
const DRAFTERS = {dflash2: {label: "DFlash 2", look: "s1"}, mtp: {label: "MTP", look: "s2"}};

// After so many seconds without a new reading of the cards, the view says so.
const OLD_READING = 16;

const now = () => performance.now() / 1000;
const one = (key, label) => () => [{key, label, look: "s1"}];
const forTiers = (name, left = []) => (sample) => tiersOf(sample).filter((tier) => !left.includes(tier))
  .map((tier) => ({key: `${name}/${tier}`, ...TIERS[tier]}));
const cardName = ({gpu, main}, cards) => (cards.length > 1 ? `Card ${gpu}, ${main ? "main" : "second"}` : `Card ${gpu}`);
const forCards = (name) => (sample) => cardsOf(sample).map((card, index, cards) => (
  {key: `${name}/${card.gpu}`, label: cardName(card, cards), look: `s${Math.min(index + 1, 3)}`}));

// The charts of each section. `series` gets the sample, because it depends on the server.
const CHARTS = {
  speed: [
    {title: "Generated tokens per second", note: "All requests together, over 2 s each", format: format.speed, series: one("decode", "Generated")},
    {title: "Prompt tokens per second", note: "Only those that had to run, over 2 s each", format: format.speed, series: one("prefill", "Prompt")},
    {title: "Time to the first token", note: "A point for each 2 s in which an answer started. Streams only", format: format.duration, dots: true,
      series: one("ttft", "Average")},
    {title: "Time between tokens", note: "Within one answer, averaged over 2 s each. Streams only", format: format.duration, series: one("gap", "Average")},
    {title: "Requests", note: "Those beyond the slots wait", format: format.count, whole: true, series: (sample) => [
      {key: "inFlight", label: "Being served or waiting", look: "s1"},
      ...(sample.get("gravel_slots_total") ? [{key: "slots", label: "In a slot", look: "s2"}] : [])]},
  ],
  cards: [
    {title: "Power", note: "Read every 5 s by the server", format: format.watts, series: forCards("power"),
      max: (sample) => Math.max(0, ...cardsOf(sample).map(({gpu}) => sample.get("gravel_gpu_power_limit_watts", {gpu}) ?? 0)) || null},
    {title: "Busy", note: "Share of the time with any work, not of the compute in use", format: format.percent, max: () => 100, series: forCards("busy")},
    {title: "Graphics clock", note: "The memory clock hardly changes and is above", format: format.gigahertz, series: forCards("clock")},
    {title: "Temperature", note: "Of the chip", format: format.celsius, series: forCards("heat")},
    {title: "PCIe, to the card", note: "Over 20 ms at each reading", format: format.bytesPerSecond, series: forCards("rx")},
    {title: "PCIe, from the card", note: "Over 20 ms at each reading", format: format.bytesPerSecond, series: forCards("tx")},
  ],
  experts: [
    {title: "Where experts ran", note: "Share of all that were needed, over 10 s each", format: format.percent, max: () => 100, series: forTiers("hits")},
    {title: "Experts moved to a card", note: "Bytes per second, over 10 s each", format: format.bytesPerSecond, series: forTiers("moved", ["ram"])},
  ],
  ngram: [
    {title: "Found in the row cache", note: "Share of the lookups, over 10 s each. The rest is read from the SSD", format: format.percent, max: () => 100,
      series: one("cacheHits", "Found")},
    {title: "Time of an SSD read", note: "Over 10 s each, at most that long. The 99% line is estimated", format: format.duration, series: () => [
      {key: "readAverage", label: "Average", look: "s1"}, {key: "readSlow", label: "99% are faster", look: "s2"}]},
  ],
  drafts: [
    {title: "Accepted drafts", note: "Share of the proposed tokens, over 10 s each", format: format.percent, max: () => 100,
      series: (sample) => draftersOf(sample).map((drafter) => ({key: `accepted/${drafter}`, ...DRAFTERS[drafter]}))},
  ],
};

const SECTIONS = [["speed", "Speed"], ["cards", "Cards"], ["experts", "Experts"], ["ngram", "N-gram table"], ["drafts", "Drafting"],
  ["memory", "Memory and requests"]];

// Shows a value or that there is none.
const shown = (value, how) => (typeof value === "number" ? how(value) : "–");

function tile(label, value, note) {
  return html("div", "tile card", null, [html("div", "note", label), html("div", "tile-value", value), html("div", "note", note)]);
}

function facts(title, rows) {
  const list = html("dl", "facts");
  for (const [name, value] of rows) list.append(html("dt", "", name), html("dd", "", value));
  return html("div", "card facts-card", null, [html("strong", "", title), list]);
}

async function load(signal) {
  const response = await fetch("metrics", {cache: "no-store", credentials: "omit", signal});
  if (!response.ok) throw new Error(`The server answered with HTTP ${response.status}.`);
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let text = "";
  for (;;) {
    const {value, done} = await reader.read();
    if (done) return text + decoder.decode();
    text += decoder.decode(value, {stream: true});
    if (text.length > MOST_TEXT) { reader.cancel(); throw new Error("The server's metrics are too long."); }
  }
}

// Builds the view into an element. `start` and `stop` say whether it can be seen.
export function createDashboard(root) {
  const history = createHistory();
  const state = html("span", "note"), tiles = html("div", "tiles");
  const range = html("select", "field");
  range.setAttribute("aria-label", "Time shown");
  for (const [seconds, text] of [[300, "Last 5 minutes"], [900, "Last 15 minutes"], [3600, "Last hour"]]) {
    const option = html("option", "", text);
    option.value = seconds;
    range.append(option);
  }
  const problem = html("p", "problem");
  problem.hidden = true;
  const table = html("tbody");
  const head = html("tr", "", null, ["", "Now", "Lowest", "Average", "Highest"].map((text) => html("th", "", text)));
  const numbers = html("details", "card numbers", null, [html("summary", "", "The charts as a table"),
    html("div", "table-frame", null, [html("table", "", null, [html("thead", "", null, [head]), table])])]);
  const sections = {}, charts = [];
  for (const [name, title] of SECTIONS) {
    const extra = html("div", "panels"), grid = html("div", "charts");
    for (const spec of CHARTS[name] || []) {
      const chart = timeChart(spec);
      charts.push({...spec, chart, section: name});
      grid.append(chart.element);
    }
    const apart = name === "cards" || name === "experts";
    if (!apart) { extra.className = "inline"; grid.append(extra); }
    sections[name] = {extra, element: html("section", "metrics-section", null, [html("h2", "", title), ...(apart ? [extra] : []), grid])};
    sections[name].element.hidden = true;
  }
  root.replaceChildren(html("div", "metrics-inner", null, [
    html("div", "metrics-bar", null, [range, state]), problem, tiles, ...Object.values(sections).map(({element}) => element), numbers,
    html("p", "note", "These figures are collected only while this view is open and are gone when the page closes. They hold nothing of your conversations."),
  ]));
  tiles.hidden = numbers.hidden = true;

  function showTiles(sample, values, points) {
    const cards = cardsOf(sample), {joules, seconds, perToken} = history.energy();
    const powers = cards.map(({gpu}) => values[`power/${gpu}`]), known = powers.every((value) => typeof value === "number");
    const limits = cards.map(({gpu}) => sample.get("gravel_gpu_power_limit_watts", {gpu}));
    const add = (list) => list.reduce((a, b) => a + b, 0);
    const fastest = summary(points, "decode");
    const slots = sample.get("gravel_slots_total"), waiting = slots ? Math.max(0, values.inFlight - values.slots) : null;
    const first = points.findLast((point) => typeof point.values.ttft === "number");
    tiles.replaceChildren(
      tile("Generating", shown(values.decode, format.speed), fastest?.high ? `Highest ${format.speed(fastest.high)}` : "Nothing generated yet"),
      tile(cards.length > 1 ? "Power of the cards" : "Power of the card", cards.length && known ? format.watts(add(powers)) : "–",
        !cards.length ? "Not read yet" : limits.every((limit) => limit > 0) ? `of a limit of ${format.watts(add(limits))}` : "The limit is not known"),
      tile("Energy used, est.", joules === null ? "–" : format.energy(joules),
        joules === null ? "Needs two readings, 5 s apart" : `In ${format.duration(seconds)} of watching`),
      tile("Energy per token, est.", perToken === null ? "–" : format.energy(perToken),
        perToken === null ? "Nothing generated while watching" : "With prompts, without idle time"),
      tile("Requests", shown(values.inFlight, format.count), slots ? `${format.count(values.slots)} of ${format.count(slots)} slots, ${format.count(waiting)} waiting` : "The slots are not known"),
      tile("First token", first ? format.duration(first.values.ttft) : "–", first ? "The latest measured" : "No stream started yet"),
    );
  }

  function showCards(sample) {
    const cards = cardsOf(sample);
    const old = cards.length && history.readingAge(now()) > OLD_READING;
    sections.cards.extra.replaceChildren(...cards.map((card, index) => {
      const {gpu} = card, get = (name, labels = {}) => sample.get(`gravel_gpu_${name}`, {gpu, ...labels});
      const used = get("memory_used_bytes"), total = get("memory_total_bytes");
      const parts = PURPOSES.map(([purpose, label, look]) => ({label, look, value: sample.get("gravel_vram_bytes", {gpu, purpose}) ?? 0}));
      const planned = parts.reduce((sum, {value}) => sum + value, 0);
      if (used > planned) parts.push({label: "Other, and other programs", look: "other", value: used - planned});
      const title = html("div", "card-title", null, [html("span", `key-fill s${Math.min(index + 1, 3)}`), html("strong", "", cardName(card, cards))]);
      return html("div", "card gpu", null, [title,
        ...(old ? [html("p", "remark", "The server could not read this card for a while, so these values are old.")] : []),
        meter({label: "Power", value: get("power_watts"), limit: get("power_limit_watts"), format: format.watts}),
        meter({label: "Busy", value: get("utilization_percent"), limit: 100, isShare: true, format: format.percent}),
        meter({label: "Memory", value: used, limit: total, format: format.bytes}),
        ...(planned > 0 ? [stackedBar({parts, whole: total ?? planned, format: format.bytes, label: "What the memory holds"})] : []),
        facts("", [["Temperature", shown(get("temperature_celsius"), format.celsius)],
          ["Graphics clock", shown(get("graphics_clock_mhz"), format.megahertz)], ["Memory clock", shown(get("memory_clock_mhz"), format.megahertz)],
          ["PCIe to the card", shown(get("pcie_throughput_bytes_per_second", {direction: "rx"}), format.bytesPerSecond)],
          ["PCIe from the card", shown(get("pcie_throughput_bytes_per_second", {direction: "tx"}), format.bytesPerSecond)]]),
      ]);
    }));
    sections.cards.element.hidden = !cards.length;
  }

  function showExperts(sample) {
    const tiers = tiersOf(sample), get = (name, tier) => sample.get(name, {tier});
    const placed = tiers.map((tier) => ({...TIERS[tier], value: get("gravel_tier_allocation_experts", tier)}));
    const ran = tiers.map((tier) => ({...TIERS[tier], value: get("gravel_expert_hits_total", tier) ?? 0}));
    const whole = (parts) => parts.reduce((sum, {value}) => sum + value, 0);
    const shares = (parts) => ({parts, whole: whole(parts), format: (value) => format.percent((100 * value) / whole(parts))});
    const trip = sample.get("gravel_peer_round_trip_seconds_count");
    sections.experts.extra.replaceChildren(
      html("div", "card", null, [
        stackedBar({...shares(placed), label: "Where the experts are"}),
        whole(ran) ? stackedBar({...shares(ran), label: "Where they ran since the server's start"}) : html("p", "note", "None has run yet.")]),
      facts("Since the server's start", [
        ...tiers.map((tier) => [`Experts: ${TIERS[tier].label.replace("Main", "main").replace("Second", "second")}`, `${shown(get("gravel_tier_allocation_experts", tier), format.count)} (${
          shown(get("gravel_tier_allocation_bytes", tier), format.bytes)})`]),
        ["Swaps", shown(sample.get("gravel_expert_swaps_total"), format.count)],
        ...tiers.filter((tier) => tier !== "ram").map((tier) => [`Moved to the ${TIERS[tier].label.toLowerCase()}`,
          shown(get("gravel_expert_bytes_moved_total", tier), format.bytes)]),
        // Only the second card has a deadline.
        ...(tiers.includes("peer") ? [["Missed deadlines", shown(sample.get("gravel_expert_deadline_misses_total"), format.count)],
          ["Round trip to the second card", trip ? format.duration(sample.get("gravel_peer_round_trip_seconds_sum") / trip) : "–"]] : []),
      ]));
    sections.experts.element.hidden = !tiers.length;
  }

  function showRest(sample) {
    const get = sample.get, sum = sample.sum;
    const lookups = sum("gravel_ngram_cache_lookups_total"), reads = get("gravel_ngram_reads_total");
    sections.ngram.extra.replaceChildren(facts("Since the server's start", [
      ["Lookups", shown(lookups, format.count)],
      ["Found in the row cache", lookups ? format.percent((100 * get("gravel_ngram_cache_lookups_total", {result: "hit"})) / lookups) : "–"],
      ["SSD reads", shown(reads, format.count)],
    ]));
    sections.ngram.element.hidden = lookups === null;

    const proposed = draftersOf(sample);
    sections.drafts.extra.replaceChildren(...proposed.map((drafter) => {
      const labels = {drafter}, all = sum("gravel_draft_proposed_tokens_total", labels), taken = sum("gravel_draft_accepted_tokens_total", labels);
      const windows = get("gravel_draft_windows_total", labels);
      return facts(`${DRAFTERS[drafter].label} since the start`, [["Proposed tokens", format.count(all)], ["Accepted tokens", shown(taken, format.count)],
        ["Accepted per window", windows ? format.count(Number((taken / windows).toFixed(2))) : "–"]]);
    }));
    sections.drafts.element.hidden = !proposed.length;

    const cells = get("gravel_kv_cells_total"), pinned = get("gravel_pinned_ram_bytes");
    const prefix = sum("gravel_prefix_cache_lookups_total"), hits = get("gravel_prefix_cache_lookups_total", {result: "hit"});
    const outcome = (name) => sum("gravel_requests_total", {outcome: name}) ?? 0;
    const names = [["ok", "Completed"], ["cancelled", "Stopped by the client"], ["invalid", "Invalid"], ["unauthorized", "Not allowed"], ["too_large", "Too large"],
      ["overloaded", "Refused, too busy"], ["tool_call_aborted", "Broken tool call"], ["error", "Failed"]];
    sections.memory.extra.replaceChildren(
      html("div", "card", null, [
        meter({label: "Context held, in tokens (KV cells)", value: cells ? get("gravel_kv_cells_used") : null, limit: cells, format: format.count}),
        html("p", "note", "Of all slots. It stays after an answer, for the next turn."),
        meter({label: "Pinned RAM", value: pinned || null, limit: null, format: format.bytes})]),
      facts("Prefix cache since the start", [
        ["Prompts that continued earlier ones", prefix ? `${format.count(hits)} of ${format.count(prefix)}` : "–"],
        ["Prompt tokens that did not have to run", shown(prefix ? get("gravel_prefix_cache_tokens_total") : null, format.count)],
      ]),
      facts("Requests to the APIs since the start", names.filter(([name]) => name === "ok" || outcome(name) > 0)
        .map(([name, label]) => [label, format.count(outcome(name))])));
    const kind = (name) => shown(sum("gravel_tokens_total", {kind: name}), format.count), queued = get("gravel_request_queue_seconds_count");
    sections.speed.extra.replaceChildren(facts("Finished requests since the start", [["Prompt tokens", kind("prompt")],
      ["Of them from the prefix cache", kind("cached_prompt")], ["Generated tokens", kind("completion")], ["Of them reasoning", kind("reasoning")],
      ["Average wait for a slot", queued ? format.duration(get("gravel_request_queue_seconds_sum") / queued) : "–"]]));
  }

  function render() {
    const sample = history.sample();
    if (!sample) return;
    const time = now(), span = Number(range.value), points = history.since(time - span), values = history.latest();
    tiles.hidden = numbers.hidden = false;
    showTiles(sample, values, points);
    showCards(sample);
    showExperts(sample);
    showRest(sample);
    sections.speed.element.hidden = sections.memory.element.hidden = false;
    const rows = [];
    for (const {chart, series, max, section, title, format: how} of charts) {
      if (sections[section].element.hidden) continue;
      const lines = series(sample);
      chart.update({points, series: lines, from: time - span, now: time, clockNow: Date.now(), max: max?.(sample) ?? null});
      if (!numbers.open) continue;
      for (const {key, label} of lines) {
        const found = summary(points, key);
        rows.push(html("tr", "", null, [html("th", "", lines.length > 1 ? `${title}, ${label}` : title),
          ...[values[key], found?.low, found?.average, found?.high].map((value) => html("td", "", shown(value, how)))]));
      }
    }
    if (numbers.open) table.replaceChildren(...rows);
  }
  range.onchange = render;
  numbers.addEventListener("toggle", render);

  let timer = null, turn = 0;
  async function poll(mine) {
    const began = performance.now();
    try {
      const sample = parseMetrics(await load(AbortSignal.timeout(5000)));
      if (mine !== turn) return;
      history.add(sample, now());
      problem.hidden = true;
      state.textContent = `Read at ${new Date().toLocaleTimeString("en-GB")}, every ${INTERVAL} s`;
      root.classList.remove("stale");
      render();
    } catch (error) {
      if (mine !== turn) return;
      problem.textContent = `No figures: ${error instanceof TypeError || error.name === "TimeoutError" ? "the server cannot be reached." : error.message} Trying again.`;
      problem.hidden = false;
      root.classList.add("stale");
    }
    timer = setTimeout(() => poll(mine), Math.max(250, INTERVAL * 1000 - (performance.now() - began)));
  }
  return {
    start() { if (timer === null) { timer = 0; poll(++turn); } },
    stop() { turn++; clearTimeout(timer); timer = null; },
  };
}
