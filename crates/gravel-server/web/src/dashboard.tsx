// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// The metrics view. Which panels there are was decided after the Monitor of Strata's web UI, see docs/spec/web-ui.md. The code is
// Gravel's. Everything comes from /metrics, which is public and holds nothing of any conversation. It is only asked for while the
// view can be seen. The server keeps the last hour of what the charts need (/metrics/history), which the view takes when it opens,
// and when it was away, so that a reload starts where it was.

import {useEffect, useState} from "react";
import type {ReactNode} from "react";

import {KeyFill, Meter, StackedBar, TimeChart} from "./charts.tsx";
import type {Line, Part} from "./charts.tsx";
import {INTERVAL, INTERVALS, MOST_HISTORY_TEXT, MOST_TEXT, PREDICTED, PREDICTED_USED, cardsOf, createHistory, draftersOf, energyOver, format,
  isPositive, parseMetrics, predictionOver, readHistory, readInterval, summary, tiersOf} from "./metrics.ts";
import {EXPERTS_TOTAL, PREFETCHES, PREFETCH_HITS, RAM_EXPERTS, RAM_LOOKUPS, SSD_BYTES, SSD_READS, prefetchOver, ssdInUse} from "./metrics.ts";
import {Select} from "./parts.tsx";
import {values as kept} from "./store.ts";
import type {Card, Drafter, Format, History, Labels, Point, Sample, Tier, Value, Values} from "./metrics.ts";

const TIERS: Record<Tier, {label: string; look: string}> = {
  main: {label: "Main card", look: "s1"},
  peer: {label: "Second card", look: "s2"},
  ram: {label: "RAM, on the CPU", look: "s3"},
};
const PURPOSES = [["experts", "Experts", "s1"], ["dense", "Other weights", "s2"], ["kv", "Context (KV)", "s3"], ["scratch", "Work buffers", "s4"],
  ["drafter", "Drafter", "s5"]];
const DRAFTERS: Record<Drafter, {label: string; look: string}> = {dflash2: {label: "DFlash 2", look: "s1"}, mtp: {label: "MTP", look: "s2"}};
const OUTCOMES = [["ok", "Completed"], ["cancelled", "Stopped by the client"], ["invalid", "Invalid"], ["unauthorized", "Not allowed"],
  ["too_large", "Too large"], ["overloaded", "Refused, too busy"], ["tool_call_aborted", "Broken tool call"], ["error", "Failed"]];
const RANGES: [number, string][] = [[300, "Last 5 minutes"], [900, "Last 15 minutes"], [3600, "Last hour"]];
const EVERY: Record<number, string> = {0.25: "250 ms", 0.5: "500 ms", 1: "second", 2: "2 s", 5: "5 s"};
// Where the browser keeps the interval.
const KEPT_INTERVAL = "metricsInterval";

// After so many seconds without a new reading of the cards, the view says so.
const OLD_READING = 16;

const clock = () => performance.now() / 1000;
const total = (values: number[]) => values.reduce((a, b) => a + b, 0);
const one = (key: string, label: string) => (): Line[] => [{key, label, look: "s1"}];
const cardName = ({gpu, main}: Card, cards: Card[]) => (cards.length > 1 ? `Card ${gpu}, ${main ? "main" : "second"}` : `Card ${gpu}`);
const cardLook = (index: number) => `s${Math.min(index + 1, 3)}`;
const forTiers = (name: string, leftOut?: Tier) => (sample: Sample): Line[] => tiersOf(sample).filter((tier) => tier !== leftOut)
  .map((tier) => ({key: `${name}/${tier}`, ...TIERS[tier]}));
const forCards = (name: string) => (sample: Sample): Line[] => cardsOf(sample).map((card, index, cards) => (
  {key: `${name}/${card.gpu}`, label: cardName(card, cards), look: cardLook(index)}));

interface Spec {
  title: string;
  note: string;
  format: Format;
  /** The lines depend on what the server has. */
  series: (sample: Sample) => Line[];
  max?: (sample: Sample) => number | null;
  dots?: boolean;
  whole?: boolean;
  /** Whether the chart has anything to say with what the server has. Without it, always. */
  isThere?: (sample: Sample) => boolean;
}
type SectionName = "speed" | "cards" | "experts" | "ngram" | "drafts" | "memory";

const hundred = () => 100;
const CHARTS: Record<SectionName, Spec[]> = {
  speed: [
    {title: "Generated tokens per second", note: "All requests together, between two readings", format: format.speed, series: one("decode", "Generated")},
    {title: "Prompt tokens per second", note: "Only those that had to run, between two readings", format: format.speed, series: one("prefill", "Prompt")},
    {title: "Time to the first token", note: "A point where an answer started. Streams only", format: format.duration, dots: true,
      series: one("ttft", "Average")},
    {title: "Time between tokens", note: "Within one answer, averaged between two readings. Streams only", format: format.duration, series: one("gap", "Average")},
    {title: "Requests", note: "Those beyond the slots wait", format: format.count, whole: true, series: (sample) => [
      {key: "inFlight", label: "Being served or waiting", look: "s1"},
      ...(sample.get("gravel_slots_total") ? [{key: "slots", label: "In a slot", look: "s2"}] : [])]},
  ],
  cards: [
    {title: "Power", note: "Read every 250 ms by the server, which the card averages over up to a second", format: format.watts, series: forCards("power"),
      max: (sample) => Math.max(0, ...cardsOf(sample).map(({gpu}) => sample.get("gravel_gpu_power_limit_watts", {gpu}) ?? 0)) || null},
    {title: "Busy", note: "Share of the time with any work, not of the compute in use", format: format.percent, max: hundred, series: forCards("busy")},
    {title: "Graphics clock", note: "The memory clock hardly changes and is above", format: format.gigahertz, series: forCards("clock")},
    {title: "Temperature", note: "Of the chip", format: format.celsius, series: forCards("heat")},
    {title: "PCIe, to the card", note: "Over 20 ms, read every 5 s", format: format.bytesPerSecond, series: forCards("rx")},
    {title: "PCIe, from the card", note: "Over 20 ms, read every 5 s", format: format.bytesPerSecond, series: forCards("tx")},
  ],
  experts: [
    {title: "Where experts ran", note: "Share of all that were needed, over 10 s each", format: format.percent, max: hundred, series: forTiers("hits")},
    {title: "Experts moved to a card", note: "Bytes per second, over 10 s each", format: format.bytesPerSecond, series: forTiers("moved", "ram")},
    {title: "Predicted experts used", note: "Share of the copies that prediction started that their window used, over 10 s each. Main card only",
      format: format.percent, max: hundred, series: one("predictedUsed", "Used"), isThere: (sample) => isPositive(sample.sum(PREDICTED))},
    // Only while some experts are on the SSD (docs/spec/ssd-experts.md).
    {title: "Where experts came from", note: "Est. share of all that were needed, over 10 s each. Those that the CPU ran are split by the RAM cache's hits",
      format: format.percent, max: hundred, isThere: ssdInUse, series: () => [
        {key: "from/vram", label: "Memory of a card", look: "s1"}, {key: "from/ram", label: "RAM", look: "s2"}, {key: "from/ssd", label: "SSD", look: "s3"}]},
    {title: "Experts read from the SSD", note: "Per second, over 10 s each, into the RAM cache or straight for a copy to a card", format: format.perSecond,
      isThere: ssdInUse, series: one("ssdReads", "Read")},
    {title: "Bytes read from the SSD", note: "Per second, over 10 s each", format: format.bytesPerSecond, isThere: ssdInUse, series: one("ssdBytes", "Read")},
    {title: "Prefetched experts used", note: "Share of the experts read ahead that were asked for while still in RAM, over 10 s each",
      format: format.percent, max: hundred, series: one("prefetchUsed", "Used"), isThere: (sample) => ssdInUse(sample) && isPositive(sample.sum(PREFETCHES))},
  ],
  ngram: [
    {title: "Found in the row cache", note: "Share of the lookups, over 10 s each. The rest is read from the SSD", format: format.percent, max: hundred,
      series: one("cacheHits", "Found")},
    {title: "Time of an SSD read", note: "Over 10 s each, at most that long. The 99% line is estimated", format: format.duration, series: () => [
      {key: "readAverage", label: "Average", look: "s1"}, {key: "readSlow", label: "99% are faster", look: "s2"}]},
  ],
  drafts: [
    {title: "Accepted drafts", note: "Share of the proposed tokens, over 10 s each", format: format.percent, max: hundred,
      series: (sample) => draftersOf(sample).map((drafter) => ({key: `accepted/${drafter}`, ...DRAFTERS[drafter]}))},
  ],
  memory: [],
};
const TITLES: Record<SectionName, string> = {speed: "Speed", cards: "Cards", experts: "Experts", ngram: "N-gram table", drafts: "Drafting", memory: "Memory and requests"};
const SECTIONS = Object.keys(TITLES) as SectionName[];

function Tile({label, value, hint, children}: {label: string; value: string; hint?: string; children: ReactNode}) {
  return <div className="tile card" title={hint}><div className="note">{label}</div><div className="tile-value">{value}</div><div className="note">{children}</div></div>;
}

// The share of the predicted copies that were used, over the time shown. Only if the server counts them.
function PredictionTile({sample, points}: {sample: Sample; points: Point[]}) {
  const {counted, off, predicted, used, share} = predictionOver(points, sample);
  if (!counted) return null;
  const hint = "Experts that the main card copied ahead because a window was predicted to use them, and the share of them that the window used. "
    + "The server turns prediction on with --expert-prediction token-id or router";
  const note = off ? "Nothing was predicted since the start. It is off by default"
    : predicted === null ? "Needs two readings"
      : !predicted ? "Nothing predicted in the time shown"
        : `${format.count(Math.round(used ?? 0))} of ${format.count(Math.round(predicted))} predicted, in the time shown`;
  return <Tile label="Predicted experts used" value={off ? "Off" : format.percent(share)} hint={hint}>{note}</Tile>;
}

// How many experts the RAM holds, of all of them, and how fast the others are read from the SSD. Only while some are on the SSD.
function SsdTiles({sample, values, points}: {sample: Sample; values: Values; points: Point[]}) {
  if (!ssdInUse(sample)) return null;
  const held = sample.get(RAM_EXPERTS), {off, predicted, used, share} = prefetchOver(points, sample);
  const prefetched = off ? "Nothing was read ahead since the start. Expert prediction does it"
    : predicted === null ? "Needs two readings"
      : !predicted ? "Nothing read ahead in the time shown"
        : `${format.count(Math.round(used ?? 0))} of ${format.count(Math.round(predicted))} read ahead, in the time shown`;
  return (
    <>
      <Tile label="Experts in RAM" value={format.percent((100 * (held ?? NaN)) / EXPERTS_TOTAL)}
        hint="The RAM keeps a cache of so many experts, as --expert-ram allows. The others are read from the SSD when they are needed">
        {`${format.count(held)} of ${format.count(EXPERTS_TOTAL)}, the rest on the SSD`}</Tile>
      <Tile label="Read from the SSD" value={format.bytesPerSecond(values.ssdBytes)}>
        {values.ssdReads === null ? "Needs readings over 4 s" : `${format.perSecond(values.ssdReads)} experts, over 10 s`}</Tile>
      <Tile label="Prefetched experts used" value={off ? "Off" : format.percent(share)}
        hint="Experts read from the SSD ahead of time because they were predicted, and the share of them asked for while still in RAM">{prefetched}</Tile>
    </>
  );
}

type Row = [name: string, value: string];
const FactList = ({rows}: {rows: Row[]}) => <dl className="facts">{rows.flatMap(([name, value]) => [<dt key={name}>{name}</dt>, <dd key={`${name} value`}>{value}</dd>])}</dl>;
const Facts = ({title, rows}: {title: string; rows: Row[]}) => <div className="card"><strong>{title}</strong><FactList rows={rows}/></div>;

interface View {
  sample: Sample;
  values: Values;
  points: Point[];
  history: History;
}

function Tiles({sample, values, points}: View) {
  const cards = cardsOf(sample), {joules, seconds, perToken} = energyOver(points);
  const powers = cards.map(({gpu}) => values[`power/${gpu}`]).filter((value) => value !== null);
  const limits = cards.map(({gpu}) => sample.get("gravel_gpu_power_limit_watts", {gpu})).filter(isPositive);
  const fastest = summary(points, "decode"), first = points.findLast(({values: {ttft}}) => typeof ttft === "number");
  const slots = sample.get("gravel_slots_total"), {inFlight, slots: used} = values;
  return (
    <div className="tiles">
      <Tile label="Generating" value={format.speed(values.decode)}>{fastest?.high ? `Highest ${format.speed(fastest.high)}` : "Nothing generated yet"}</Tile>
      <Tile label={cards.length > 1 ? "Power of the cards" : "Power of the card"} value={cards.length && powers.length === cards.length ? format.watts(total(powers)) : "–"}>
        {!cards.length ? "Not read yet" : limits.length === cards.length ? `of a limit of ${format.watts(total(limits))}` : "The limit is not known"}</Tile>
      <Tile label="Energy used, est." value={format.energy(joules)}>{joules === null ? "Needs two readings" : `In ${format.duration(seconds)} of the time shown`}</Tile>
      <Tile label="Energy per million tokens, est." value={format.energy(perToken === null ? null : perToken * 1e6)}>{perToken === null ? "Nothing generated in the time shown" : "With prompts, without idle time"}</Tile>
      <Tile label="Requests" value={format.count(inFlight)}>
        {slots ? `${format.count(used)} of ${format.count(slots)} slots, ${format.count(Math.max(0, (inFlight ?? 0) - (used ?? 0)))} waiting` : "The slots are not known"}</Tile>
      <Tile label="First token" value={format.duration(first?.values.ttft)}>{first ? "The latest measured" : "No stream started yet"}</Tile>
      <PredictionTile sample={sample} points={points}/>
      <SsdTiles sample={sample} values={values} points={points}/>
    </div>
  );
}

function CardPanel({sample, card, cards, old}: {sample: Sample; card: Card; cards: Card[]; old: boolean}) {
  const {gpu} = card, get = (name: string, labels: Labels = {}) => sample.get(`gravel_gpu_${name}`, {gpu, ...labels});
  const used = get("memory_used_bytes"), whole = get("memory_total_bytes");
  const parts: Part[] = PURPOSES.map(([purpose, label, look]) => ({label, look, value: sample.get("gravel_vram_bytes", {gpu, purpose}) ?? 0}));
  const planned = total(parts.map(({value}) => value));
  if (used !== null && used > planned) parts.push({label: "Other, and other programs", look: "other", value: used - planned});
  return (
    <div className="card gpu">
      <div className="card-title"><KeyFill look={cardLook(cards.indexOf(card))}/><strong>{cardName(card, cards)}</strong></div>
      {old && <p className="remark">The server could not read this card for a while, so these values are old.</p>}
      <Meter label="Power" value={get("power_watts")} limit={get("power_limit_watts")} format={format.watts}/>
      <Meter label="Busy" value={get("utilization_percent")} limit={100} isShare format={format.percent}/>
      <Meter label="Memory" value={used} limit={whole} format={format.bytes}/>
      {planned > 0 && <StackedBar parts={parts} whole={whole ?? planned} format={format.bytes} label="What the memory holds"/>}
      <FactList rows={[["Temperature", format.celsius(get("temperature_celsius"))], ["Graphics clock", format.megahertz(get("graphics_clock_mhz"))],
        ["Memory clock", format.megahertz(get("memory_clock_mhz"))],
        ["PCIe to the card", format.bytesPerSecond(get("pcie_throughput_bytes_per_second", {direction: "rx"}))],
        ["PCIe from the card", format.bytesPerSecond(get("pcie_throughput_bytes_per_second", {direction: "tx"}))]]}/>
    </div>
  );
}

const START = "Since the server's start";

function ExpertPanels({sample}: {sample: Sample}) {
  const tiers = tiersOf(sample), get = (name: string, tier: Tier) => sample.get(name, {tier});
  const parts = (name: string) => tiers.map((tier) => ({...TIERS[tier], value: get(name, tier) ?? 0}));
  const shares = (label: string, name: string) => {
    const all = parts(name), whole = total(all.map(({value}) => value));
    return whole ? <StackedBar parts={all} whole={whole} label={label} format={(value) => format.percent((100 * (value ?? NaN)) / whole)}/> : <p className="note">None has run yet.</p>;
  };
  const lower = (tier: Tier) => TIERS[tier].label.replace(/^[MS]/, (letter) => letter.toLowerCase());
  const rows: Row[] = [
    ...tiers.map((tier): Row => [`Experts: ${lower(tier)}`,
      `${format.count(get("gravel_tier_allocation_experts", tier))} (${format.bytes(get("gravel_tier_allocation_bytes", tier))})`]),
    ["Swaps", format.count(sample.get("gravel_expert_swaps_total"))],
    ...tiers.filter((tier) => tier !== "ram").map((tier): Row => [`Moved to the ${lower(tier)}`, format.bytes(get("gravel_expert_bytes_moved_total", tier))]),
  ];
  const predicted = sample.sum(PREDICTED);
  if (predicted !== null) {
    rows.push(["Predicted copies used", predicted
      ? `${format.count(sample.sum(PREDICTED_USED))} of ${format.count(predicted)} (${ratio(sample.sum(PREDICTED_USED), predicted)})` : "None, prediction is off"]);
  }
  if (ssdInUse(sample)) {
    const prefetches = sample.get(PREFETCHES), lookups = sample.sum(RAM_LOOKUPS);
    rows.push(["Experts in RAM", `${format.count(sample.get(RAM_EXPERTS))} of ${format.count(EXPERTS_TOTAL)}`],
      ["Found in the RAM cache", lookups ? `${ratio(sample.get(RAM_LOOKUPS, {result: "hit"}), lookups)} of ${format.count(lookups)}` : "–"],
      ["Read from the SSD", `${format.count(sample.get(SSD_READS))} (${format.bytes(sample.get(SSD_BYTES))})`],
      ["Prefetched used", prefetches ? `${format.count(sample.get(PREFETCH_HITS))} of ${format.count(prefetches)} (${ratio(sample.get(PREFETCH_HITS), prefetches)})`
        : "None read ahead"]);
  }
  // Only the second card has a deadline.
  if (tiers.includes("peer")) {
    rows.push(["Missed deadlines", format.count(sample.get("gravel_expert_deadline_misses_total"))],
      ["Round trip to the second card", average(sample, "gravel_peer_round_trip_seconds")]);
  }
  return (
    <>
      <div className="card">{shares("Where the experts are", "gravel_tier_allocation_experts")}
        {shares("Where they ran since the server's start", "gravel_expert_hits_total")}</div>
      <Facts title={START} rows={rows}/>
    </>
  );
}

// The average of all observations of a histogram.
const average = (sample: Sample, name: string) => format.duration((sample.get(`${name}_sum`) ?? NaN) / (sample.get(`${name}_count`) || NaN));
const ratio = (part: Value, whole: Value) => format.percent((100 * (part ?? NaN)) / (whole || NaN));

const PANELS: Record<SectionName, (view: View) => ReactNode> = {
  speed({sample}) {
    const kind = (name: string) => format.count(sample.sum("gravel_tokens_total", {kind: name}));
    return <Facts title="Finished requests since the start" rows={[["Prompt tokens", kind("prompt")], ["Of them from the prefix cache", kind("cached_prompt")],
      ["Generated tokens", kind("completion")], ["Of them reasoning", kind("reasoning")], ["Average wait for a slot", average(sample, "gravel_request_queue_seconds")]]}/>;
  },
  cards({sample, history}) {
    const old = history.readingAge(clock()) > OLD_READING;
    return cardsOf(sample).map((card, _, cards) => <CardPanel key={card.gpu} sample={sample} card={card} cards={cards} old={old}/>);
  },
  experts: ({sample}) => <ExpertPanels sample={sample}/>,
  ngram({sample}) {
    const lookups = sample.sum("gravel_ngram_cache_lookups_total");
    return <Facts title={START} rows={[["Lookups", format.count(lookups)],
      ["Found in the row cache", ratio(sample.get("gravel_ngram_cache_lookups_total", {result: "hit"}), lookups)], ["SSD reads", format.count(sample.get("gravel_ngram_reads_total"))]]}/>;
  },
  drafts: ({sample}) => draftersOf(sample).map((drafter) => {
    const sum = (what: string) => sample.sum(`gravel_draft_${what}_total`, {drafter});
    return <Facts key={drafter} title={`${DRAFTERS[drafter].label} since the start`} rows={[["Proposed tokens", format.count(sum("proposed_tokens"))],
      ["Accepted tokens", format.count(sum("accepted_tokens"))], ["Accepted per window", format.count((sum("accepted_tokens") ?? NaN) / (sum("windows") || NaN))]]}/>;
  }),
  memory({sample}) {
    const {get, sum} = sample, cells = get("gravel_kv_cells_total"), prefix = sum("gravel_prefix_cache_lookups_total");
    const requests = OUTCOMES.map(([name, label]): [...Row, number] => {
      const count = sum("gravel_requests_total", {outcome: name}) ?? 0;
      return [label, format.count(count), count];
    });
    return (
      <>
        <div className="card">
          <Meter label="Context held, in tokens (KV cells)" value={cells ? get("gravel_kv_cells_used") : null} limit={cells} format={format.count}/>
          <p className="note">Of all slots. It stays after an answer, for the next turn.</p>
          <Meter label="Pinned RAM" value={get("gravel_pinned_ram_bytes") || null} format={format.bytes}/></div>
        <Facts title="Prefix cache since the start" rows={[
          ["Prompts that continued earlier ones", prefix ? `${format.count(get("gravel_prefix_cache_lookups_total", {result: "hit"}))} of ${format.count(prefix)}` : "–"],
          ["Prompt tokens that did not have to run", format.count(prefix ? get("gravel_prefix_cache_tokens_total") : null)]]}/>
        <Facts title="Requests to the APIs since the start" rows={requests.filter(([, , count], index) => index === 0 || count > 0).map(([label, text]) => [label, text])}/>
      </>
    );
  },
};
const IS_THERE: Record<SectionName, (sample: Sample) => boolean> = {
  speed: () => true,
  cards: (sample) => cardsOf(sample).length > 0,
  experts: (sample) => tiersOf(sample).length > 0,
  ngram: (sample) => sample.sum("gravel_ngram_cache_lookups_total") !== null,
  drafts: (sample) => draftersOf(sample).length > 0,
  memory: () => true,
};

// The charts as numbers, for those who cannot or do not want to read them.
function Numbers({sample, values, points, shown}: View & {shown: SectionName[]}) {
  const [open, setOpen] = useState(false);
  return (
    <details className="card numbers" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}><summary>The charts as a table</summary>
      {open && <div className="table-frame"><table>
        <thead><tr>{["", "Now", "Lowest", "Average", "Highest"].map((name) => <th key={name}>{name}</th>)}</tr></thead>
        <tbody>{shown.flatMap((name) => CHARTS[name]).filter(({isThere}) => isThere?.(sample) ?? true).flatMap((spec) => spec.series(sample).map(({key, label}, _, lines) => {
          const found = summary(points, key);
          return (
            <tr key={key}><th>{lines.length > 1 ? `${spec.title}, ${label}` : spec.title}</th>
              {[values[key], found?.low, found?.average, found?.high].map((value, index) => <td key={index}>{spec.format(value)}</td>)}</tr>);
        }))}</tbody></table></div>}
    </details>
  );
}

// The text at a path of the server, and when its answer began, by `clock`.
async function load(path: string, {most, seconds}: {most: number; seconds: number}): Promise<{text: string; arrived: number}> {
  const gone = () => { throw new Error("The server cannot be reached."); };
  const response = await fetch(path, {cache: "no-store", credentials: "omit", signal: AbortSignal.timeout(seconds * 1000)}).catch(gone);
  const arrived = clock();
  if (!response.ok) throw new Error(`The server answered with HTTP ${response.status}.`);
  const reader = response.body!.getReader(), decoder = new TextDecoder();
  let text = "";
  for (;;) {
    const {value, done} = await reader.read().catch(gone);
    if (done) return {text: text + decoder.decode(), arrived};
    text += decoder.decode(value, {stream: true});
    if (text.length > most) { void reader.cancel(); throw new Error("The server's metrics are too long."); }
  }
}

// Takes what the server kept since the last sample of the view, or all of it from a process that the view does not know. A server
// without a history, or one that cannot be read, leaves the view as it was, and so does a view that was closed meanwhile.
async function catchUp(history: History, isOpen: () => boolean): Promise<void> {
  const from = history.needsFrom();
  for (const since of from ? [from, 0] : [0]) {
    const found = await load(`metrics/history?since=${since}`, {most: MOST_HISTORY_TEXT, seconds: 10})
      .then(({text, arrived}) => ({loaded: readHistory(text), arrived})).catch(() => null);
    if (!found || !isOpen()) return;
    // Another process: all of its history, not only what came after a time of the last one.
    if (since && found.loaded.start !== history.serverStart()) continue;
    history.join(found.loaded, found.arrived);
    return;
  }
}

/** The view. `visible` says whether it can be seen. What it collected stays while it cannot. */
export function Dashboard({visible}: {visible: boolean}) {
  const [history] = useState(createHistory), [span, setSpan] = useState(RANGES[0][0]);
  const [interval, setEvery] = useState(() => readInterval(kept.get<unknown>(KEPT_INTERVAL, INTERVAL)));
  const [reading, setReading] = useState<{time: number; text: string} | null>(null), [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    if (!visible) return undefined;
    // Whether the view may have missed samples: when it opens, and after the server was away.
    let timer: ReturnType<typeof setTimeout> | undefined, stopped = false, behind = true;
    const poll = async () => {
      const began = performance.now();
      try {
        if (behind) await catchUp(history, () => !stopped);
        const {text, arrived} = await load("metrics", {most: MOST_TEXT, seconds: 5});
        const sample = parseMetrics(text);
        if (stopped) return;
        history.add(sample, arrived, interval);
        behind = false;
        setReading({time: arrived, text: new Date().toLocaleTimeString("en-GB")});
        setProblem(null);
      } catch (error) {
        if (stopped) return;
        behind = true;
        setProblem((error as Error).message);
      }
      // A slow answer still leaves the server some time.
      timer = setTimeout(poll, Math.max(250 * interval, 1000 * interval - (performance.now() - began)));
    };
    void poll();
    return () => { stopped = true; clearTimeout(timer); };
  }, [visible, history, interval]);

  const sample = history.sample(), now = reading?.time ?? 0;
  const view = sample && {sample, history, values: history.latest(), points: history.since(now - span)};
  const shown = view ? SECTIONS.filter((name) => IS_THERE[name](view.sample)) : [];
  return (
    <div className={`metrics-inner ${problem ? "stale" : ""}`}>
      <div className="metrics-bar">
        <Select aria-label="Time shown" value={span} onChange={(event) => setSpan(Number(event.currentTarget.value))}>
          {RANGES.map(([seconds, text]) => <option key={seconds} value={seconds}>{text}</option>)}</Select>
        <Select aria-label="How often to update" value={interval} onChange={(event) => {
          const chosen = readInterval(Number(event.currentTarget.value));
          kept.set(KEPT_INTERVAL, chosen);
          setEvery(chosen);
        }}>{INTERVALS.map((seconds) => <option key={seconds} value={seconds}>{`Update every ${EVERY[seconds]}`}</option>)}</Select>
        <span className="note">{reading && `Read at ${reading.text}`}</span></div>
      <p className="problem" hidden={!problem}>{problem && `No new figures. ${problem} Trying again.`}</p>
      {view && <>
        <Tiles {...view}/>
        {shown.map((name) => {
          const charts = CHARTS[name].filter(({isThere}) => isThere?.(view.sample) ?? true).map(({series, max, isThere: _, ...spec}) => (
            <TimeChart key={spec.title} {...spec} lines={series(view.sample)} max={max?.(view.sample)} points={view.points} from={now - span} now={now}/>));
          const panels = PANELS[name](view), apart = name === "cards" || name === "experts";
          return (
            <section className="metrics-section" key={name}><h2>{TITLES[name]}</h2>
              {apart && <div className="panels">{panels}</div>}
              <div className="charts">{charts}{!apart && panels}</div></section>);
        })}
        <Numbers {...view} shown={shown}/>
      </>}
      <p className="note">The server keeps these figures for the last hour while it runs, in memory and nowhere else. They hold nothing of your conversations.</p>
    </div>
  );
}
