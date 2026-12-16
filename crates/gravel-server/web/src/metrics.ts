// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// What can be done with the text of /metrics, without a page. A value that was not measured is null everywhere, and never 0: a
// series that is missing, a rate without an earlier sample, a share of nothing.
//
// That the averages leave out idle time is an idea from the Monitor of Strata's web UI. The code is Gravel's.

// How often the reader can have the view ask, in seconds, and how often it asks at first. The server reads the cards every 250 ms. A
// second is the default because the engine publishes the counters of experts, n-grams and drafts once a second, and because rates of
// tokens over a quarter of a second jump with every window.
export const INTERVALS = [0.25, 0.5, 1, 2, 5];
export const INTERVAL = 1;
// Samples further apart than so many intervals, and at least so many seconds, are not connected: nobody knows what was between them.
const GAP_INTERVALS = 3, LEAST_GAP = 2;
export const longestGap = (interval: number) => Math.max(GAP_INTERVALS * interval, LEAST_GAP);
// The history keeps every point of the last FINE seconds, and before them one for every COARSE seconds, for an hour in all.
export const FINE = 300, COARSE = 2, KEPT = 3600;
// The most points that it can hold: those of the fastest interval and the coarse ones, and for each a point that ends the lines.
const MOST_FINE = FINE / INTERVALS[0] + FINE / LEAST_GAP, MOST_COARSE = 2 * (KEPT / COARSE);
export const MOST_POINTS = MOST_FINE + MOST_COARSE;
// The engine publishes some counters once a second, so what comes from them is taken over a longer time, in seconds.
const WIDE = 10, WIDE_LEAST = 4;
// With more than this between two readings of the cards, in seconds, some are missing.
const LONGEST_READING = 12;

// The interval that was kept, if it is still one of the choices.
export const readInterval = (kept: unknown): number => (INTERVALS.includes(kept as number) ? kept as number : INTERVAL);

// More than any server of this kind sends. A longer text is refused and not cut, because a part of it would be wrong.
export const MOST_TEXT = 2 * 1024 * 1024;
const MOST_SERIES = 20000;
// The server counts in 64 bits. What is beyond them is no measurement.
const MOST_VALUE = 2 ** 64;

const LABEL = /([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\\n]|\\.){0,200})",?/y;
const VALUE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

export type Labels = Record<string, string>;
export interface Series {
  name: string;
  labels: Labels;
  value: number;
}
export type Value = number | null;
/** What one reading of /metrics says. */
export interface Sample {
  counters: Set<string>;
  values: Map<string, number>;
  all(name: string): Series[];
  get(name: string, labels?: Labels): Value;
  sum(name: string, labels?: Labels): Value;
}
/** The values of the charts at one time, by the key of their series. */
export type Values = Record<string, Value>;
export interface Point {
  time: number;
  values: Values;
}

const keyOf = (name: string, labels: Labels) => `${name}|${JSON.stringify(Object.entries(labels).sort(([a], [b]) => (a < b ? -1 : 1)))}`;

// Reads one line of a sample. Null if it is not one.
function readLine(line: string): Series | null {
  const brace = line.indexOf("{"), space = line.indexOf(" ");
  const named = brace >= 0 && (space < 0 || brace < space);
  const name = line.slice(0, named ? brace : Math.max(space, 0));
  if (!/^gravel_[a-zA-Z0-9_]{1,100}$/.test(name)) return null;
  const labels: Labels = Object.create(null);
  let at = name.length;
  if (named) {
    LABEL.lastIndex = brace + 1;
    at = brace + 1;
    for (let m: RegExpExecArray | null, n = 0; n < 10 && (m = LABEL.exec(line)); n++) {
      labels[m[1]] = m[2].replace(/\\(.)/g, (_, c: string) => (c === "n" ? "\n" : c));
      at = LABEL.lastIndex;
    }
    if (line[at++] !== "}") return null;
  }
  const [value] = line.slice(at).trimStart().split(" ", 1);
  return VALUE.test(value) ? {name, labels, value: Number(value)} : null;
}

// Parses the text into something that can be asked for values.
export function parseMetrics(text: string): Sample {
  if (text.length > MOST_TEXT) throw new Error("The server's metrics are too long.");
  const found: [string, Series][] = [], counters = new Set<string>();
  for (const line of text.split("\n")) {
    if (line.startsWith("#")) {
      const [, what, name, kind] = line.split(" ", 4);
      if (what === "TYPE" && kind === "counter") counters.add(name);
      if (what === "TYPE" && kind === "histogram") { counters.add(`${name}_count`); counters.add(`${name}_bucket`); }
      continue;
    }
    const sample = readLine(line);
    if (!sample || !(Math.abs(sample.value) <= MOST_VALUE)) continue;
    if (found.length >= MOST_SERIES) throw new Error("The server has too many metrics.");
    found.push([keyOf(sample.name, sample.labels), sample]);
  }
  if (!found.length) throw new Error("The server sent no metrics of Gravel.");
  return sampleOf(found, counters);
}

// A sample of these series, each with its key. `counters` has the names of the series that count.
function sampleOf(found: [string, Series][], counters: Set<string>): Sample {
  const values = new Map<string, number>(), families = new Map<string, Series[]>();
  for (const [key, sample] of found) {
    values.set(key, sample.value);
    if (!families.has(sample.name)) families.set(sample.name, []);
    families.get(sample.name)!.push(sample);
  }
  const all = (name: string) => families.get(name) || [];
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

// ---------------------------------------------------------------- the server's history

// More than the history of an hour of any server of this kind. A longer text is refused and not cut.
export const MOST_HISTORY_TEXT = 16 * 1024 * 1024;
const MOST_HISTORY_SERIES = 1000, MOST_HISTORY_SAMPLES = 10000;

/** What `/metrics/history` holds: the samples that the server took on its own, as if the view had asked for them. */
export interface Loaded {
  /** When the server's process started, in seconds since 1970. Another value is another process. */
  start: number;
  /** When the server answered, in seconds since its start. */
  now: number;
  /** The samples, oldest first, at seconds since the server's start. */
  samples: {at: number; sample: Sample}[];
}

// Reads the text of /metrics/history. A series or a sample that cannot be read is left out; a text that is not a history at all is
// refused.
export function readHistory(text: string): Loaded {
  if (text.length > MOST_HISTORY_TEXT) throw new Error("The server's history of metrics is too long.");
  const unreadable = () => new Error("The server's history of metrics cannot be read.");
  let data: unknown;
  try { data = JSON.parse(text); } catch { throw unreadable(); }
  const {start, now, series, counters, samples} = (data ?? {}) as Record<string, unknown>;
  if (!Number.isFinite(start) || !Number.isFinite(now) || !Array.isArray(series) || !Array.isArray(counters) || !Array.isArray(samples)
    || series.length > MOST_HISTORY_SERIES || samples.length > MOST_HISTORY_SAMPLES) throw unreadable();
  const known = series.map((key) => (typeof key === "string" && key.length < 1000 ? readLine(`${key} 0`) : null))
    .map((found): [string, Series] | null => (found && [keyOf(found.name, found.labels), found]));
  const counting = new Set(counters.filter((name): name is string => typeof name === "string"));
  const out: Loaded = {start: start as number, now: now as number, samples: []};
  let last = -Infinity;
  for (const row of samples) {
    if (!Array.isArray(row) || !Number.isFinite(row[0]) || row[0] <= last || row[0] > out.now) continue;
    last = row[0];
    const found: [string, Series][] = [];
    for (let i = 0; i < known.length && i + 1 < row.length; i++) {
      const value = row[i + 1], series = known[i];
      if (series && typeof value === "number" && Math.abs(value) <= MOST_VALUE) found.push([series[0], {...series[1], value}]);
    }
    out.samples.push({at: last, sample: sampleOf(found, counting)});
  }
  return out;
}

// Whether the server was started again between two samples: then a counter went back.
export function wasRestarted(before: Sample, now: Sample): boolean {
  for (const [key, value] of before.values) {
    if (before.counters.has(key.slice(0, key.indexOf("|"))) && (now.values.get(key) ?? Infinity) < value) return true;
  }
  return false;
}

// How much a counter grew.
export function growth(before: Sample | null, now: Sample, name: string, labels: Labels = {}): Value {
  const from = before?.sum(name, labels) ?? null, to = now.sum(name, labels);
  return from === null || to === null || to < from ? null : to - from;
}

// The observations of a histogram between two samples: how many, their average, and an estimate of a quantile from the buckets.
export interface Observed {
  count: Value;
  average: Value;
  quantile(q: number): Value;
}
export function observed(before: Sample | null, now: Sample, name: string): Observed {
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

export const isPositive = (value: Value): value is number => value !== null && value > 0;
const share = (part: Value, whole: Value) => (part === null || !whole ? null : (100 * part) / whole);
const per = (amount: Value, seconds: number) => (amount === null || !(seconds > 0) ? null : amount / seconds);

// The cards that the server reads, the main one first. The main card holds the dense weights.
export interface Card {
  gpu: string;
  main: boolean;
}
export function cardsOf(now: Sample): Card[] {
  const ids = [...new Set(now.all("gravel_gpu_power_watts").map(({labels}) => labels.gpu))].slice(0, 8);
  const isMain = (gpu: string) => isPositive(now.get("gravel_vram_bytes", {gpu, purpose: "dense"}));
  const cards = ids.map((gpu) => ({gpu, main: isMain(gpu)}));
  return [...cards.filter((card) => card.main), ...cards.filter((card) => !card.main)];
}

// The places where experts are.
export type Tier = "main" | "peer" | "ram";
export function tiersOf(now: Sample): Tier[] {
  return (["main", "peer", "ram"] as const).filter((tier) => isPositive(now.get("gravel_tier_allocation_experts", {tier})));
}

// The values of one sample for the charts. `before` is the sample before it and `wide` one from further back. Both can be null.
interface Step {
  now: Sample;
  before: Sample | null;
  seconds: number;
  wide: Sample | null;
  wideSeconds: number;
}
export function derive({now, before, seconds, wide, wideSeconds}: Step): Values {
  const grew = (name: string, labels?: Labels) => growth(before, now, name, labels);
  const grewWide = (name: string, labels?: Labels) => growth(wide, now, name, labels);
  const ttft = observed(before, now, "gravel_time_to_first_token_seconds");
  const reads = observed(wide, now, "gravel_ngram_read_seconds");
  const lookups = grewWide("gravel_ngram_cache_lookups_total");
  const out: Values = {
    decode: per(grew("gravel_decode_tokens_total"), seconds),
    prefill: per(grew("gravel_prefill_tokens_total"), seconds),
    ttft: ttft.average,
    gap: observed(before, now, "gravel_inter_token_seconds").average,
    inFlight: now.get("gravel_requests_in_flight"),
    slots: now.get("gravel_slots_total") ? now.get("gravel_slots_active") : null,
    cacheHits: share(grewWide("gravel_ngram_cache_lookups_total", {result: "hit"}), lookups),
    readAverage: reads.average,
    readSlow: reads.quantile(0.99),
    // The totals, for what grew over the time shown (`predictionOver`), and the share over 10 s, for the chart.
    predictedCopies: now.sum(PREDICTED),
    predictedCopiesUsed: now.sum(PREDICTED_USED),
    predictedUsed: share(grewWide(PREDICTED_USED), grewWide(PREDICTED)),
    // The experts on the SSD: the same for the prefetches, and reads over 10 s.
    prefetches: now.get(PREFETCHES),
    prefetchHits: now.get(PREFETCH_HITS),
    prefetchUsed: share(grewWide(PREFETCH_HITS), grewWide(PREFETCHES)),
    ssdReads: per(grewWide(SSD_READS), wideSeconds),
    ssdBytes: per(grewWide(SSD_BYTES), wideSeconds),
    ...cameFrom(now, grewWide),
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

// The tier of experts on the SSD (docs/spec/ssd-experts.md): the RAM holds a cache of so many experts, and the others are read from the
// SSD when they are needed. All experts are 10,240, 256 in each of 40 layers (`gravel_model::geometry::EXPERTS_TOTAL`).
export const EXPERTS_TOTAL = 10240;
export const RAM_EXPERTS = "gravel_expert_ram_experts", RAM_LOOKUPS = "gravel_expert_ram_lookups_total";
export const SSD_READS = "gravel_expert_ssd_reads_total", SSD_BYTES = "gravel_expert_ssd_read_bytes_total";
export const PREFETCHES = "gravel_expert_prefetches_total", PREFETCH_HITS = "gravel_expert_prefetch_hits_total";

// Whether some experts are on the SSD: the RAM holds fewer than all of them, or its cache was asked for any. A server with all experts
// in RAM (`--expert-ram all`, or all fit) holds 10,240, and exports the lookups of the cache, the reads and the prefetches at 0. The
// gauge is 0 before the engine has loaded, and in the CPU mode.
export function ssdInUse(now: Sample): boolean {
  const held = now.get(RAM_EXPERTS);
  return (isPositive(held) && held < EXPERTS_TOTAL) || isPositive(now.sum(RAM_LOOKUPS));
}

// Where the experts that were needed came from, in percent: the memory of a card, RAM or the SSD. An estimate: those that the CPU ran
// are split by how often the RAM cache had what it was asked for, and the cache is also asked for the copies to the cards. Null
// while all experts are in RAM, and without experts that ran.
function cameFrom(now: Sample, grew: (name: string, labels?: Labels) => Value): Values {
  const all = grew("gravel_expert_hits_total"), lookups = grew(RAM_LOOKUPS), missed = grew(RAM_LOOKUPS, {result: "miss"});
  if (!ssdInUse(now) || !all || lookups === null || missed === null) return {"from/vram": null, "from/ram": null, "from/ssd": null};
  const cpu = grew("gravel_expert_hits_total", {tier: "ram"}) ?? 0, fromSsd = lookups ? cpu * (missed / lookups) : 0;
  return {"from/vram": share(all - cpu, all), "from/ram": share(cpu - fromSsd, all), "from/ssd": share(fromSsd, all)};
}

// Copies of experts that the main card started because a window was predicted to use them, and those of them that the window used.
// The second card does not predict and has no series.
export const PREDICTED = "gravel_expert_predicted_copies_total", PREDICTED_USED = "gravel_expert_predicted_copies_used_total";

// How much a counter grew over these points, from the totals that they kept: the growth within each line, added up, so that a restart
// and the time that nobody looked add nothing. Points older than FINE are averages of COARSE seconds, so at an old edge it is off by
// up to that much growth. Null if no line has two points.
export function grewOver(points: Point[], key: string): Value {
  const lines = runs(points, key).filter((line) => line.length > 1);
  return lines.length ? lines.reduce((sum, line) => sum + Math.max(0, line.at(-1)![1] - line[0][1]), 0) : null;
}

/** How well the prediction of experts did over some points. */
export interface Prediction {
  /** Whether the server counts predicted copies at all. */
  counted: boolean;
  /** Whether nothing was predicted since the server's start. That is how prediction looks when it is off, its default. */
  off: boolean;
  predicted: Value;
  used: Value;
  /** The share of the predicted copies that were used, in percent. Null without any. */
  share: Value;
}
export function predictionOver(points: Point[], now: Sample): Prediction {
  return usedOver(points, {since: now.sum(PREDICTED), total: "predictedCopies", used: "predictedCopiesUsed"});
}

// The same for the experts that were read from the SSD in advance, and asked for while they were still in RAM.
export function prefetchOver(points: Point[], now: Sample): Prediction {
  return usedOver(points, {since: now.sum(PREFETCHES), total: "prefetches", used: "prefetchHits"});
}

// What grew of two totals that the points kept, and the share of the second in the first. `since` is the first since the server's start.
function usedOver(points: Point[], {since, total, used}: {since: Value; total: string; used: string}): Prediction {
  const predicted = grewOver(points, total), grown = grewOver(points, used);
  return {counted: since !== null, off: since === 0, predicted, used: grown, share: share(grown, predicted)};
}

// The drafters that have proposed anything.
export type Drafter = "dflash2" | "mtp";
export function draftersOf(now: Sample): Drafter[] {
  return (["dflash2", "mtp"] as const).filter((drafter) => isPositive(now.sum("gravel_draft_proposed_tokens_total", {drafter})));
}

// What the cards used, from readings of their power. An estimate: between two readings the power is taken to change evenly.
export interface Energy {
  joules: Value;
  seconds: number;
  perToken: Value;
}
interface CardEnergy {
  joules: number;
  seconds: number;
  workJoules: number;
  tokens: number;
  last: {read: number; power: number; tokens: number} | null;
}
function energyMeter() {
  const cards = new Map<string, CardEnergy>();
  const total = (field: "joules" | "workJoules") => [...cards.values()].reduce((sum, card) => sum + card[field], 0);
  return {
    add(now: Sample) {
      const tokens = now.get("gravel_decode_tokens_total") ?? 0;
      for (const {gpu} of cardsOf(now)) {
        const power = now.get("gravel_gpu_power_watts", {gpu});
        const read = now.get("gravel_gpu_sampled_timestamp_seconds", {gpu});
        if (power === null || read === null) continue;
        if (!cards.has(gpu)) cards.set(gpu, {joules: 0, seconds: 0, workJoules: 0, tokens: 0, last: null});
        const card = cards.get(gpu)!, {last} = card;
        if (last && read === last.read) continue;
        const seconds = last ? read - last.read : 0;
        if (last && seconds > 0 && seconds <= LONGEST_READING) {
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
    // What was added up so far, kept with each point so that the time shown can take its part.
    totals: (): Values => ({
      energyJoules: total("joules"),
      energySeconds: Math.max(0, ...[...cards.values()].map((card) => card.seconds)),
      workJoules: total("workJoules"),
      workTokens: Math.max(0, ...[...cards.values()].map((card) => card.tokens)),
    }),
  };
}

// The energy over these points, from the totals that they kept: what grew within each line, so that a restart and the time that
// nobody measured add nothing.
export function energyOver(points: Point[]): Energy {
  const seconds = grewOver(points, "energySeconds") ?? 0, tokens = grewOver(points, "workTokens");
  return {
    joules: seconds ? grewOver(points, "energyJoules") : null,
    seconds,
    // Only the time in which tokens were generated.
    perToken: tokens ? (grewOver(points, "workJoules") ?? 0) / tokens : null,
  };
}

// A sample of the server's history this close after one that the view has, in seconds, is left out: it adds nothing but noise to
// the rates.
export const JOIN_GAP = 0.2;

// Collects samples. Times are in seconds, of a clock that only goes forward. `interval` is how often the view asks now.
export type History = ReturnType<typeof createHistory>;

export function createHistory() {
  let recent: {sample: Sample; time: number; interval: number}[] = [], points: Point[] = [], older: Point[] = [];
  let stamp = "", stampAt = 0;
  // The process of the server that the last samples came from, and how far its clock is from the view's. Null if not known.
  let server: {start: number; offset: number} | null = null;
  const energy = energyMeter();
  // A point without values ends the lines.
  const cut = () => {
    const last = recent.at(-1);
    if (last) points.push({time: last.time + 0.001, values: {}});
    recent = [];
    energy.pause();
  };
  const add = (now: Sample, time: number, interval = INTERVAL) => {
    const last = recent.at(-1), restarted = last !== undefined && wasRestarted(last.sample, now);
    // Which process the samples come from is not known any more.
    if (restarted) server = null;
    // After a change of the interval, the longer one counts once.
    if (last && (time - last.time > longestGap(Math.max(interval, last.interval)) || restarted)) cut();
    // The rates are over half an interval at least: a reading just after the last sample of the server's history would else have
    // a rate over a moment, which is mostly noise.
    const before = recent.findLast((entry) => time - entry.time >= interval / 2 - JOIN_GAP) ?? recent.at(-1) ?? null;
    const wide = recent.find((entry) => time - entry.time <= WIDE + interval / 2 && time - entry.time >= WIDE_LEAST) ?? null;
    energy.add(now);
    const values = {...derive({now, before: before?.sample ?? null, seconds: before ? time - before.time : 0,
      wide: wide?.sample ?? null, wideSeconds: wide ? time - wide.time : 0}), ...energy.totals()};
    recent = [...recent.filter((entry) => time - entry.time <= WIDE + interval), {sample: now, time, interval}];
    const read = now.all("gravel_gpu_sampled_timestamp_seconds").map(({value}) => value).join();
    if (read !== stamp || !before) { stamp = read; stampAt = time; }
    points.push({time, values});
    // Whole groups of COARSE seconds that are older than FINE become one point each.
    const edge = Math.floor((time - FINE) / COARSE) * COARSE, at = points.findIndex((point) => point.time >= edge);
    if (at !== 0) {
      older = [...older, ...thin(points.slice(0, at < 0 ? points.length : at), COARSE)];
      points = at < 0 ? [] : points.slice(at);
    }
    older = older.filter((point) => point.time >= time - KEPT).slice(-MOST_COARSE);
    points = points.slice(-MOST_FINE);
  };
  return {
    add,
    // Takes the samples of the server's history that came after those that the view has, as if it had asked for them.
    // `time` is when the history arrived. A history of another process of the server is not joined to what came before.
    join(loaded: Loaded, time: number) {
      const offset = time - loaded.now;
      if (server && server.start !== loaded.start) cut();
      const last = recent.at(-1)?.time ?? points.at(-1)?.time ?? -Infinity;
      // The server keeps one sample for every COARSE seconds, so only a longer gap is one.
      for (const {at, sample} of loaded.samples) {
        if (at + offset > last + JOIN_GAP && at + offset <= time) add(sample, at + offset, COARSE);
      }
      server = {start: loaded.start, offset};
    },
    // Where the server's history is needed from, in seconds since its start: after the last sample, if the view knows the
    // process. Else all of it.
    needsFrom(): number {
      const last = recent.at(-1);
      return server && last ? Math.max(0, Math.floor((last.time - server.offset) * 1000) / 1000) : 0;
    },
    // The start of the process that the samples came from, if it is known.
    serverStart: () => server?.start ?? null,
    // The points of the last so many seconds.
    since: (time: number) => [...older, ...points].filter((point) => point.time >= time),
    latest: (): Values => points.at(-1)?.values ?? {},
    sample: () => recent.at(-1)?.sample ?? null,
    // For how long the cards were not read again.
    readingAge: (time: number) => time - stampAt,
  };
}

// One point for the points in each `step` seconds, at the time of the last of them, with the average of each value. The steps are counted
// from 0, so that they stay where they are when points are added. A point without values, which ends the lines, stays as it is. With
// `keys`, the points that are made have only these values.
export function thin(points: Point[], step: number, keys?: string[]): Point[] {
  const out: Point[] = [];
  let group: Point[] = [], at = NaN;
  const close = () => { if (group.length) out.push(merge(group, keys)); group = []; };
  for (const point of points) {
    const empty = Object.keys(point.values).length === 0, next = Math.floor(point.time / step);
    if (empty || next !== at) close();
    if (empty) { out.push(point); at = NaN; continue; }
    at = next;
    group.push(point);
  }
  close();
  return out;
}

function merge(group: Point[], keys?: string[]): Point {
  if (group.length === 1) return group[0];
  const values: Values = {};
  for (const key of keys ?? new Set(group.flatMap((point) => Object.keys(point.values)))) {
    const found = group.map((point) => point.values[key]).filter((value) => typeof value === "number");
    values[key] = found.length ? found.reduce((a, b) => a + b, 0) / found.length : null;
  }
  return {time: group.at(-1)!.time, values};
}

// The parts of a line: from one point without a value to the next.
export function runs(points: Point[], key: string): [number, number][][] {
  const out: [number, number][][] = [];
  let run: [number, number][] | null = null;
  for (const {time, values} of points) {
    const value = values[key];
    if (typeof value !== "number") { run = null; continue; }
    if (!run) out.push(run = []);
    run.push([time, value]);
  }
  return out;
}

// The lowest, the highest and the average of one series.
export function summary(points: Point[], key: string): {low: number; high: number; average: number} | null {
  const values = points.map((point) => point.values[key]).filter((value) => typeof value === "number");
  if (!values.length) return null;
  return {low: Math.min(...values), high: Math.max(...values), average: values.reduce((a, b) => a + b, 0) / values.length};
}

// ---------------------------------------------------------------- numbers as text

const digits = (value: number) => (value < 10 ? 1 : 0);
const number = (value: number, places: number) => value.toLocaleString("en", {minimumFractionDigits: 0, maximumFractionDigits: places});
const scaled = (value: number, base: number, units: string[]) => {
  let at = 0;
  while (Math.abs(value) >= base && at < units.length - 1) { value /= base; at++; }
  return `${number(value, at ? digits(value) : 0)} ${units[at]}`;
};

const formats = {
  count: (value: number) => number(value, value < 10 && value % 1 ? 1 : 0),
  speed: (value: number) => `${number(value, value < 100 ? 1 : 0)} tok/s`,
  perSecond: (value: number) => `${number(value, value < 10 ? 1 : 0)}/s`,
  percent: (value: number) => `${number(value, value < 10 || value > 99 ? 1 : 0)}%`,
  watts: (value: number) => `${number(value, digits(value))} W`,
  celsius: (value: number) => `${number(value, 0)} °C`,
  megahertz: (value: number) => `${number(value, 0)} MHz`,
  gigahertz: (value: number) => `${number(value / 1000, 2)} GHz`,
  bytes: (value: number) => scaled(value, 1024, ["B", "KiB", "MiB", "GiB", "TiB"]),
  bytesPerSecond: (value: number) => scaled(value, 1000, ["B/s", "kB/s", "MB/s", "GB/s"]),
  // In kilowatt-hours, the unit of an electricity bill, with three significant digits however small.
  energy: (joules: number) => `${(joules / 3.6e6).toLocaleString("en", {maximumSignificantDigits: 3})} kWh`,
  duration(seconds: number) {
    if (seconds === 0) return "0 s";
    if (seconds < 0.001) return `${number(seconds * 1e6, 0)} µs`;
    if (seconds < 1) return `${number(seconds * 1000, seconds < 0.1 ? 1 : 0)} ms`;
    if (seconds < 90) return `${number(seconds, digits(seconds))} s`;
    return seconds < 5400 ? `${number(seconds / 60, 0)} min` : `${number(seconds / 3600, 1)} h`;
  },
};

// Each of them shows what was not measured as a dash, so that nobody has to think of it.
export type Format = (value: number | null | undefined) => string;
export const format = Object.fromEntries(Object.entries(formats).map(([name, how]) => (
  [name, (value: unknown) => (Number.isFinite(value) ? how(value as number) : "–")]))) as Record<keyof typeof formats, Format>;

// Room between a value on the axis and the plot, and the widest a left margin may grow, in pixels.
export const TICK_GAP = 8;
const LEAST_LEFT = 66, MOST_LEFT = 140;

// How wide a value on the axis is drawn, so that the left margin fits the widest one. Where there is no canvas (tests), a
// generous width per character stands in.
let measurer: CanvasRenderingContext2D | null | undefined;
function tickWidth(text: string): number {
  if (measurer === undefined) {
    measurer = typeof document === "undefined" ? null : document.createElement("canvas").getContext("2d");
    if (measurer) measurer.font = `12px ${getComputedStyle(document.body).fontFamily}`;
  }

  return measurer ? measurer.measureText(text).width : text.length * 7.5;
}

/** The left margin that shows the widest value on the axis whole: never less than before, and never more than a third of a
 *  narrow chart. */
export function leftMargin({labels, width}: {labels: string[]; width: number}): number {
  const widest = Math.max(0, ...labels.map(tickWidth));
  return Math.round(Math.min(Math.max(LEAST_LEFT, widest + TICK_GAP + 4), MOST_LEFT, Math.max(LEAST_LEFT, width / 3)));
}

// Round values for an axis from 0 to at least `top`.
export function ticks(top: number, {most = 4, whole = false} = {}): number[] {
  const rough = (top > 0 ? top : 1) / most, power = 10 ** Math.floor(Math.log10(rough));
  let step = [1, 2, 2.5, 5, 10].map((factor) => factor * power).find((value) => value >= rough * 0.9999) ?? 10 * power;
  if (whole) step = Math.max(1, Math.ceil(step));
  const out = [0];
  while (out.at(-1)! < top * 0.9999 && out.length < 12) out.push(Number((out.length * step).toPrecision(6)));
  return out.length > 1 ? out : [0, step];
}
