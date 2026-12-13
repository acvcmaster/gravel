// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// What can be done with the text of /metrics, without a page. A value that was not measured is null everywhere, and never 0: a
// series that is missing, a rate without an earlier sample, a share of nothing.
//
// That the averages leave out idle time is an idea from the Monitor of Strata's web UI. The code is Gravel's.

// How often to ask, in seconds.
export const INTERVAL = 2;
// Samples further apart than this, in seconds, are not connected: nobody knows what was between them.
export const LONGEST_GAP = 3 * INTERVAL;
// The most samples to keep: one hour.
export const MOST_POINTS = 3600 / INTERVAL;
// The engine publishes some counters once a second, so what comes from them is taken over a longer time, in seconds.
const WIDE = 10, WIDE_LEAST = 4;
// The server reads the cards every 5 seconds. With more than this between two readings, some are missing.
const LONGEST_READING = 12;

// More than any server of this kind sends. A longer text is refused and not cut, because a part of it would be wrong.
export const MOST_TEXT = 2 * 1024 * 1024;
const MOST_SERIES = 20000;
// The server counts in 64 bits. What is beyond them is no measurement.
const MOST_VALUE = 2 ** 64;

const LABEL = /([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\\n]|\\.){0,200})",?/y;
const VALUE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

const keyOf = (name, labels) => `${name}|${JSON.stringify(Object.entries(labels).sort(([a], [b]) => (a < b ? -1 : 1)))}`;

// Reads one line of a sample. Null if it is not one.
function readLine(line) {
  const brace = line.indexOf("{"), space = line.indexOf(" ");
  const named = brace >= 0 && (space < 0 || brace < space);
  const name = line.slice(0, named ? brace : Math.max(space, 0));
  if (!/^gravel_[a-zA-Z0-9_]{1,100}$/.test(name)) return null;
  const labels = Object.create(null);
  let at = name.length;
  if (named) {
    LABEL.lastIndex = brace + 1;
    at = brace + 1;
    for (let m, n = 0; n < 10 && (m = LABEL.exec(line)); n++) {
      labels[m[1]] = m[2].replace(/\\(.)/g, (_, c) => (c === "n" ? "\n" : c));
      at = LABEL.lastIndex;
    }
    if (line[at++] !== "}") return null;
  }
  const [value] = line.slice(at).trimStart().split(" ", 1);
  return VALUE.test(value) ? {name, labels, value: Number(value)} : null;
}

// Parses the text into something that can be asked for values.
export function parseMetrics(text) {
  if (text.length > MOST_TEXT) throw new Error("The server's metrics are too long.");
  const values = new Map(), families = new Map(), counters = new Set();
  for (const line of text.split("\n")) {
    if (line.startsWith("#")) {
      const [, what, name, kind] = line.split(" ", 4);
      if (what === "TYPE" && kind === "counter") counters.add(name);
      if (what === "TYPE" && kind === "histogram") { counters.add(`${name}_count`); counters.add(`${name}_bucket`); }
      continue;
    }
    const sample = readLine(line);
    if (!sample || !(Math.abs(sample.value) <= MOST_VALUE)) continue;
    if (values.size >= MOST_SERIES) throw new Error("The server has too many metrics.");
    values.set(keyOf(sample.name, sample.labels), sample.value);
    if (!families.has(sample.name)) families.set(sample.name, []);
    families.get(sample.name).push(sample);
  }
  if (!families.size) throw new Error("The server sent no metrics of Gravel.");
  const all = (name) => families.get(name) || [];
  return {
    counters,
    values,
    all,
    get: (name, labels = {}) => values.get(keyOf(name, labels)) ?? null,
    // The sum of the series that have these labels. Null if there are none.
    sum(name, labels = {}) {
      const found = all(name).filter((sample) => Object.entries(labels).every(([key, value]) => sample.labels[key] === value));
      return found.length ? found.reduce((sum, {value}) => sum + value, 0) : null;
    },
  };
}

// Whether the server was started again between two samples: then a counter went back.
export function wasRestarted(before, now) {
  for (const [key, value] of before.values) {
    if (before.counters.has(key.slice(0, key.indexOf("|"))) && now.values.get(key) < value) return true;
  }
  return false;
}

// How much a counter grew.
export function growth(before, now, name, labels = {}) {
  const from = before?.sum(name, labels) ?? null, to = now.sum(name, labels);
  return from === null || to === null || to < from ? null : to - from;
}

// The observations of a histogram between two samples: how many, their average, and an estimate of a quantile from the buckets.
export function observed(before, now, name) {
  const count = growth(before, now, `${name}_count`), sum = growth(before, now, `${name}_sum`);
  if (!count || sum === null) return {count, average: null, quantile: () => null};
  const buckets = now.all(`${name}_bucket`).map(({labels}) => ({
    to: labels.le === "+Inf" ? Infinity : Number(labels.le),
    count: growth(before, now, `${name}_bucket`, {le: labels.le}) ?? 0,
  })).sort((a, b) => a.to - b.to);
  return {
    count,
    average: sum / count,
    quantile(q) {
      const rank = q * count, at = buckets.findIndex((bucket) => bucket.count >= rank);
      // Above the last bound nobody knows how far.
      if (at < 0 || buckets[at].to === Infinity) return null;
      const from = buckets[at - 1] || {to: 0, count: 0};
      return from.to + (buckets[at].to - from.to) * ((rank - from.count) / Math.max(buckets[at].count - from.count, 1));
    },
  };
}

const share = (part, whole) => (part === null || !whole ? null : (100 * part) / whole);
const per = (amount, seconds) => (amount === null || !(seconds > 0) ? null : amount / seconds);

// The cards that the server reads, the main one first. The main card holds the dense weights.
export function cardsOf(now) {
  const ids = [...new Set(now.all("gravel_gpu_power_watts").map(({labels}) => labels.gpu))].slice(0, 8);
  const isMain = (gpu) => now.get("gravel_vram_bytes", {gpu, purpose: "dense"}) > 0;
  const cards = ids.map((gpu) => ({gpu, main: isMain(gpu)}));
  return [...cards.filter((card) => card.main), ...cards.filter((card) => !card.main)];
}

// The places where experts are.
export function tiersOf(now) {
  return ["main", "peer", "ram"].filter((tier) => now.get("gravel_tier_allocation_experts", {tier}) > 0);
}

// The values of one sample for the charts. `before` is the sample before it and `wide` one from further back. Both can be null.
export function derive({now, before, seconds, wide, wideSeconds}) {
  const grew = (name, labels) => growth(before, now, name, labels);
  const grewWide = (name, labels) => growth(wide, now, name, labels);
  const ttft = observed(before, now, "gravel_time_to_first_token_seconds");
  const reads = observed(wide, now, "gravel_ngram_read_seconds");
  const lookups = grewWide("gravel_ngram_cache_lookups_total");
  const out = {
    decode: per(grew("gravel_decode_tokens_total"), seconds),
    prefill: per(grew("gravel_prefill_tokens_total"), seconds),
    ttft: ttft.average,
    gap: observed(before, now, "gravel_inter_token_seconds").average,
    inFlight: now.get("gravel_requests_in_flight"),
    slots: now.get("gravel_slots_total") ? now.get("gravel_slots_active") : null,
    cacheHits: share(grewWide("gravel_ngram_cache_lookups_total", {result: "hit"}), lookups),
    readAverage: reads.average,
    readSlow: reads.quantile(0.99),
  };
  for (const {gpu} of cardsOf(now)) {
    out[`power/${gpu}`] = now.get("gravel_gpu_power_watts", {gpu});
    out[`busy/${gpu}`] = now.get("gravel_gpu_utilization_percent", {gpu});
    out[`clock/${gpu}`] = now.get("gravel_gpu_graphics_clock_mhz", {gpu});
    out[`heat/${gpu}`] = now.get("gravel_gpu_temperature_celsius", {gpu});
    out[`rx/${gpu}`] = now.get("gravel_gpu_pcie_throughput_bytes_per_second", {gpu, direction: "rx"});
    out[`tx/${gpu}`] = now.get("gravel_gpu_pcie_throughput_bytes_per_second", {gpu, direction: "tx"});
  }
  const hits = grewWide("gravel_expert_hits_total");
  for (const tier of tiersOf(now)) {
    out[`hits/${tier}`] = share(grewWide("gravel_expert_hits_total", {tier}), hits);
    if (tier !== "ram") out[`moved/${tier}`] = per(grewWide("gravel_expert_bytes_moved_total", {tier}), wideSeconds);
  }
  for (const drafter of draftersOf(now)) {
    out[`accepted/${drafter}`] = share(grewWide("gravel_draft_accepted_tokens_total", {drafter}),
      grewWide("gravel_draft_proposed_tokens_total", {drafter}));
  }
  return out;
}

// The drafters that have proposed anything.
export function draftersOf(now) {
  return ["dflash2", "mtp"].filter((drafter) => now.sum("gravel_draft_proposed_tokens_total", {drafter}) > 0);
}

// What the cards used, from readings of their power. An estimate: between two readings the power is taken to change evenly.
function energyMeter() {
  const cards = new Map();
  const total = (field) => [...cards.values()].reduce((sum, card) => sum + card[field], 0);
  return {
    add(now) {
      const tokens = now.get("gravel_decode_tokens_total");
      for (const {gpu} of cardsOf(now)) {
        const power = now.get("gravel_gpu_power_watts", {gpu});
        const read = now.get("gravel_gpu_sampled_timestamp_seconds", {gpu});
        if (power === null || read === null) continue;
        if (!cards.has(gpu)) cards.set(gpu, {joules: 0, seconds: 0, workJoules: 0, tokens: 0, last: null});
        const card = cards.get(gpu), {last} = card;
        if (last && read === last.read) continue;
        const seconds = last ? read - last.read : 0;
        if (seconds > 0 && seconds <= LONGEST_READING) {
          const joules = ((power + last.power) / 2) * seconds, made = tokens - last.tokens;
          card.joules += joules;
          card.seconds += seconds;
          if (made > 0) { card.workJoules += joules; card.tokens += made; }
        }
        card.last = {read, power, tokens};
      }
    },
    // Forgets the last reading, so that nothing is added for the time up to the next one.
    pause() { for (const card of cards.values()) card.last = null; },
    result() {
      const seconds = Math.max(0, ...[...cards.values()].map((card) => card.seconds));
      const tokens = Math.max(0, ...[...cards.values()].map((card) => card.tokens));
      return {
        joules: seconds ? total("joules") : null,
        seconds,
        // Only the time in which tokens were generated.
        perToken: tokens ? total("workJoules") / tokens : null,
      };
    },
  };
}

// Collects samples. Times are in seconds, of a clock that only goes forward.
export function createHistory() {
  let recent = [], points = [];
  let stamp = "", stampAt = 0;
  const energy = energyMeter();
  return {
    add(now, time) {
      const last = recent.at(-1);
      if (last && (time - last.time > LONGEST_GAP || wasRestarted(last.sample, now))) {
        // A point without values ends the lines.
        points.push({time: last.time + 0.001, values: {}});
        recent = [];
        energy.pause();
      }
      const before = recent.at(-1) ?? null;
      const wide = recent.find((entry) => time - entry.time <= WIDE + INTERVAL / 2 && time - entry.time >= WIDE_LEAST) ?? null;
      const values = derive({now, before: before?.sample ?? null, seconds: before ? time - before.time : 0,
        wide: wide?.sample ?? null, wideSeconds: wide ? time - wide.time : 0});
      recent = [...recent.filter((entry) => time - entry.time <= WIDE + INTERVAL), {sample: now, time}];
      const read = now.all("gravel_gpu_sampled_timestamp_seconds").map(({value}) => value).join();
      if (read !== stamp || !before) { stamp = read; stampAt = time; }
      points = [...points, {time, values}].slice(-MOST_POINTS);
      energy.add(now);
    },
    // The points of the last so many seconds.
    since: (time) => points.filter((point) => point.time >= time),
    latest: () => points.at(-1)?.values ?? {},
    sample: () => recent.at(-1)?.sample ?? null,
    // For how long the cards were not read again.
    readingAge: (time) => time - stampAt,
    energy: energy.result,
  };
}

// The lowest, the highest and the average of one series.
export function summary(points, key) {
  const values = points.map((point) => point.values[key]).filter((value) => typeof value === "number");
  if (!values.length) return null;
  return {low: Math.min(...values), high: Math.max(...values), average: values.reduce((a, b) => a + b, 0) / values.length};
}

// ---------------------------------------------------------------- numbers as text

const digits = (value) => (value < 10 ? 1 : 0);
const number = (value, places) => value.toLocaleString("en", {minimumFractionDigits: 0, maximumFractionDigits: places});
const scaled = (value, base, units) => {
  let at = 0;
  while (Math.abs(value) >= base && at < units.length - 1) { value /= base; at++; }
  return `${number(value, at ? digits(value) : 0)} ${units[at]}`;
};

const formats = {
  count: (value) => number(value, value < 10 && value % 1 ? 1 : 0),
  speed: (value) => `${number(value, value < 100 ? 1 : 0)} tok/s`,
  percent: (value) => `${number(value, value < 10 || value > 99 ? 1 : 0)}%`,
  watts: (value) => `${number(value, digits(value))} W`,
  celsius: (value) => `${number(value, 0)} °C`,
  megahertz: (value) => `${number(value, 0)} MHz`,
  gigahertz: (value) => `${number(value / 1000, 2)} GHz`,
  bytes: (value) => scaled(value, 1024, ["B", "KiB", "MiB", "GiB", "TiB"]),
  bytesPerSecond: (value) => scaled(value, 1000, ["B/s", "kB/s", "MB/s", "GB/s"]),
  energy: (joules) => (joules < 3600 ? `${number(joules, digits(joules))} J` : `${number(joules / 3600, joules < 36000 ? 2 : 1)} Wh`),
  duration(seconds) {
    if (seconds === 0) return "0 s";
    if (seconds < 0.001) return `${number(seconds * 1e6, 0)} µs`;
    if (seconds < 1) return `${number(seconds * 1000, seconds < 0.1 ? 1 : 0)} ms`;
    if (seconds < 90) return `${number(seconds, digits(seconds))} s`;
    return seconds < 5400 ? `${number(seconds / 60, 0)} min` : `${number(seconds / 3600, 1)} h`;
  },
};

// Each of them shows what was not measured as a dash, so that nobody has to think of it.
export const format = Object.fromEntries(Object.entries(formats).map(([name, how]) => (
  [name, (value) => (Number.isFinite(value) ? how(value) : "–")])));

// Round values for an axis from 0 to at least `top`.
export function ticks(top, {most = 4, whole = false} = {}) {
  const rough = (top > 0 ? top : 1) / most, power = 10 ** Math.floor(Math.log10(rough));
  let step = [1, 2, 2.5, 5, 10].map((factor) => factor * power).find((value) => value >= rough * 0.9999);
  if (whole) step = Math.max(1, Math.ceil(step));
  const out = [0];
  while (out.at(-1) < top * 0.9999 && out.length < 12) out.push(Number((out.length * step).toPrecision(6)));
  return out.length > 1 ? out : [0, step];
}
