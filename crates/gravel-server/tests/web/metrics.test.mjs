// The metrics view without a page: `node --test metrics.test.mjs`.

import assert from "node:assert/strict";
import {describe, it} from "node:test";

import {
  COARSE, FINE, INTERVAL, INTERVALS, KEPT, MOST_POINTS, MOST_TEXT, cardsOf, createHistory, derive, draftersOf, format, growth, longestGap, observed,
  parseMetrics, readInterval, summary, thin, ticks, tiersOf, wasRestarted,
} from "../../web/src/metrics.ts";
import {PREDICTED, PREDICTED_USED, grewOver, leftMargin, predictionOver, runs} from "../../web/src/metrics.ts";
import {JOIN_GAP, MOST_HISTORY_TEXT, energyOver, readHistory} from "../../web/src/metrics.ts";
import {EXPERTS_TOTAL, PREFETCHES, PREFETCH_HITS, RAM_EXPERTS, RAM_LOOKUPS, SSD_BYTES, SSD_READS, prefetchOver, ssdInUse} from "../../web/src/metrics.ts";

const ANY = "# TYPE gravel_requests_in_flight gauge\ngravel_requests_in_flight 0\n";
const counter = (name, ...lines) => `# TYPE ${name} counter\n${lines.map((line) => `${name}${line}\n`).join("")}`;
const histogram = (name, {sum, count, buckets}) => `# TYPE ${name} histogram\n${
  buckets.map(([le, n]) => `${name}_bucket{le="${le}"} ${n}\n`).join("")}${name}_sum ${sum}\n${name}_count ${count}\n`;
const card = (gpu, {power, read, limit = 200}) => `gravel_gpu_power_watts{gpu="${gpu}"} ${power}
gravel_gpu_power_limit_watts{gpu="${gpu}"} ${limit}
gravel_gpu_sampled_timestamp_seconds{gpu="${gpu}"} ${read}\n`;
const parse = (text) => parseMetrics(ANY + text);

describe("parseMetrics", () => {
  it("reads names, labels in any order, and every kind of number", () => {
    const now = parse('gravel_a{x="1",y="2"} 3\ngravel_b 1e3\ngravel_c -1.5\ngravel_d{x="1",} .5\ngravel_e 7 1700000000000\n');
    assert.equal(now.get("gravel_a", {y: "2", x: "1"}), 3);
    assert.deepEqual(["gravel_b", "gravel_c", "gravel_e"].map((name) => now.get(name)), [1000, -1.5, 7]);
    assert.equal(now.get("gravel_d", {x: "1"}), 0.5);
  });
  it("reads escapes in labels", () => {
    assert.equal(parse(String.raw`gravel_a{x="a\"b\\c\nd} 9"} 1`).all("gravel_a")[0].labels.x, 'a"b\\c\nd} 9');
  });
  it("has null for what is missing, and for what is not a number", () => {
    const now = parse("gravel_nan NaN\ngravel_inf +Inf\ngravel_text abc\ngravel_empty\ngravel_hex 0x10\ngravel_huge 1e308\n");
    for (const name of ["gravel_huge", "gravel_nan", "gravel_inf", "gravel_text", "gravel_empty", "gravel_hex", "gravel_missing"]) assert.equal(now.get(name), null, name);
    assert.equal(now.sum("gravel_missing"), null);
  });
  it("adds series up by some of their labels", () => {
    const now = parse('gravel_a{x="1",y="1"} 1\ngravel_a{x="1",y="2"} 2\ngravel_a{x="2",y="1"} 4\n');
    assert.deepEqual([now.sum("gravel_a"), now.sum("gravel_a", {x: "1"}), now.sum("gravel_a", {x: "3"})], [7, 3, null]);
  });
  it("is not confused by names that objects have", () => {
    const now = parse('gravel_a{__proto__="x",constructor="y"} 1\n');
    assert.equal({}.x, undefined);
    assert.equal(now.all("gravel_a")[0].labels.constructor, "y");
    assert.equal(now.get("constructor"), null);
  });
  it("refuses what is not from Gravel and what is too much", () => {
    for (const text of ["", "<html>hello</html>", "node_cpu 1\n", "{}"]) assert.throws(() => parseMetrics(text), /no metrics/);
    assert.throws(() => parseMetrics(" ".repeat(MOST_TEXT + 1)), /too long/);
    assert.throws(() => parse(Array.from({length: 30000}, (_, i) => `gravel_a{x="${i}"} 1`).join("\n")), /too many/);
  });
  it("takes no time to speak of for text made to take long", () => {
    const n = 500000;
    for (const text of [`gravel_a{x="${"\\".repeat(n)}`, `gravel_a{${'x="",'.repeat(n / 5)}`, `gravel_a ${"1".repeat(n)}x`, `gravel_a${" ".repeat(n)}x`,
      "gravel_".repeat(n / 7), "{".repeat(n), "#\n".repeat(n / 2), `gravel_a ${"1e".repeat(n / 2)}`]) {
      const start = performance.now();
      parse(text);
      assert.ok(performance.now() - start < 1000, text.slice(0, 20));
    }
  });
});

describe("counters", () => {
  const total = (value) => parse(counter("gravel_decode_tokens_total", ` ${value}`));
  it("grow, and are null without an earlier sample", () => {
    assert.equal(growth(total(10), total(25), "gravel_decode_tokens_total"), 15);
    assert.equal(growth(null, total(25), "gravel_decode_tokens_total"), null);
    assert.equal(growth(total(10), parse(""), "gravel_decode_tokens_total"), null);
  });
  it("show a restart by going back, and gauges do not", () => {
    assert.equal(wasRestarted(total(10), total(9)), true);
    assert.equal(wasRestarted(total(10), total(10)), false);
    assert.equal(wasRestarted(parse("gravel_gauge 5\n"), parse("gravel_gauge 1\n")), false);
  });
  it("tell an average and a quantile of a histogram", () => {
    const of = (count, sum, buckets) => parse(histogram("gravel_ngram_read_seconds", {count, sum, buckets}));
    const before = of(10, 100, [["0.1", 0], ["0.2", 0], ["+Inf", 10]]), now = of(20, 101, [["0.1", 5], ["0.2", 10], ["+Inf", 20]]);
    const found = observed(before, now, "gravel_ngram_read_seconds");
    assert.deepEqual([found.count, found.average], [10, 0.1]);
    assert.ok(Math.abs(found.quantile(0.5) - 0.1) < 1e-9);
    assert.ok(Math.abs(found.quantile(0.75) - 0.15) < 1e-9);
    assert.equal(observed(now, now, "gravel_ngram_read_seconds").average, null);
    // Beyond the last bound there is nothing to tell.
    assert.equal(observed(now, of(30, 200, [["0.1", 5], ["0.2", 10], ["+Inf", 30]]), "gravel_ngram_read_seconds").quantile(0.99), null);
  });
});

describe("derive", () => {
  const sample = (text) => ({now: parse(text), before: null, seconds: 0, wide: null, wideSeconds: 0});
  it("never makes up a number", () => {
    const {inFlight, ...rest} = derive(sample(""));
    assert.equal(inFlight, 0);
    for (const [key, value] of Object.entries(rest)) assert.equal(value, null, key);
    // Zeros that the server exports for what it does not have or has not done yet.
    const zeros = derive(sample('gravel_slots_total 0\ngravel_slots_active 0\ngravel_tier_allocation_experts{tier="peer"} 0\n'));
    assert.equal(zeros.slots, null);
    assert.ok(!("hits/peer" in zeros));
  });
  it("has rates and shares from differences", () => {
    const at = (n) => parse(`${counter("gravel_decode_tokens_total", ` ${100 * n}`)}${
      counter("gravel_expert_hits_total", `{tier="main"} ${30 * n}`, `{tier="ram"} ${10 * n}`, '{tier="peer"} 0')}${
      'gravel_tier_allocation_experts{tier="main"} 4\ngravel_tier_allocation_experts{tier="ram"} 6\n'}`);
    const values = derive({now: at(3), before: at(2), seconds: 2, wide: at(1), wideSeconds: 10});
    assert.deepEqual([values.decode, values["hits/main"], values["hits/ram"]], [50, 75, 25]);
    assert.equal(derive({now: at(3), before: at(3), seconds: 2, wide: at(3), wideSeconds: 10})["hits/main"], null);
    assert.deepEqual(tiersOf(at(1)), ["main", "ram"]);
  });
  it("has both cards, the main one first", () => {
    const now = parse(`${card(0, {power: 50, read: 1})}${card(1, {power: 90, read: 1})}gravel_vram_bytes{gpu="1",purpose="dense"} 5\n`);
    assert.deepEqual(cardsOf(now), [{gpu: "1", main: true}, {gpu: "0", main: false}]);
    const values = derive({now, before: null, seconds: 0, wide: null, wideSeconds: 0});
    assert.deepEqual([values["power/0"], values["power/1"], values["busy/0"]], [50, 90, null]);
  });
  it("has drafters only once they proposed something", () => {
    const at = (n) => parse(counter("gravel_draft_proposed_tokens_total", `{drafter="mtp",position="1"} ${n}`, '{drafter="dflash2",position="1"} 0'));
    assert.deepEqual(draftersOf(at(0)), []);
    assert.deepEqual(draftersOf(at(5)), ["mtp"]);
  });
});

describe("the history", () => {
  const at = ({tokens, power = 100, read, cards = 1}) => parse(counter("gravel_decode_tokens_total", ` ${tokens}`)
    + Array.from({length: cards}, (_, gpu) => card(gpu, {power, read})).join(""));
  it("has rates from the second sample on, and none over a restart", () => {
    const history = createHistory();
    [0, 100, 200, 5, 25].forEach((tokens, i) => history.add(at({tokens, read: 1}), i * 2));
    const decode = history.since(0).map(({values}) => values.decode ?? null);
    assert.deepEqual(decode, [null, 50, 50, null, null, 10]);
    assert.ok(decode.every((value) => value === null || value >= 0));
  });
  it("breaks the lines where nobody looked", () => {
    const history = createHistory();
    for (const time of [0, 2, 4, 60, 62]) history.add(at({tokens: time, read: time}), time);
    assert.deepEqual(runs(history.since(0), "power/0").map((run) => run.length), [3, 2]);
    assert.deepEqual(runs(history.since(0), "decode").map((run) => run.length), [2, 1]);
  });
  it("stays bounded at the fastest interval, and keeps an hour with every point of the last minutes", () => {
    const history = createHistory(), fast = INTERVALS[0], end = 2 * KEPT;
    for (let i = 0; i * fast <= end; i++) history.add(at({tokens: i, read: i}), i * fast);
    const all = history.since(0), fine = history.since(end - FINE + COARSE);
    assert.ok(all.length <= MOST_POINTS, `${all.length}`);
    assert.ok(all[0].time >= end - KEPT && all[0].time <= end - KEPT + COARSE, `${all[0].time}`);
    assert.equal(fine.length, (FINE - COARSE) / fast + 1);
    const older = all.filter((point) => point.time < end - FINE - COARSE);
    assert.ok(older.every((point, i) => i === 0 || point.time - older[i - 1].time === COARSE));
    // A coarse point has the average rate of its time: 4 tokens a step.
    assert.ok(older.every((point) => point.values.decode === 1 / fast));
    assert.equal(all.filter((point) => !Object.keys(point.values).length).length, 0);
  });
  it("keeps the same time for every interval", () => {
    for (const interval of INTERVALS) {
      const history = createHistory();
      for (let time = 0; time <= 2 * KEPT; time += interval) history.add(at({tokens: time, read: time}), time);
      assert.ok(history.since(0)[0].time <= KEPT + COARSE + interval, `${interval}`);
      assert.ok(history.since(0).length <= MOST_POINTS);
    }
  });
  it("does not break the lines when the interval changes", () => {
    const history = createHistory();
    let time = 0;
    for (const [interval, steps] of [[5, 4], [0.25, 20], [2, 3], [5, 3], [0.25, 4]]) {
      for (let i = 0; i < steps; i++) history.add(at({tokens: time, read: time}), time += interval, interval);
    }
    assert.equal(runs(history.since(0), "decode").length, 1);
  });
  it("breaks the lines after three intervals, and at least 2 s", () => {
    const breaks = (interval, gap) => {
      const history = createHistory();
      for (const time of [0, interval, interval + gap]) history.add(at({tokens: time, read: time}), time, interval);
      return runs(history.since(0), "power/0").length - 1;
    };
    assert.deepEqual([breaks(0.25, 1.9), breaks(0.25, 2.1), breaks(5, 14), breaks(5, 16)], [0, 1, 0, 1]);
  });
  it("adds up the energy between readings, for all cards", () => {
    const history = createHistory();
    // 100 W and then 200 W, read every 5 s and asked for more often.
    const steps = [[0, 100, 0, 0], [2, 100, 0, 40], [4, 100, 0, 80], [6, 200, 5, 100], [8, 200, 5, 100], [10, 200, 10, 100]];
    for (const [time, power, read, tokens] of steps) history.add(at({tokens, power, read: 1000 + read, cards: 2}), time);
    const {joules, seconds, perToken} = energyOver(history.since(0));
    assert.deepEqual([joules, seconds], [2 * (750 + 1000), 10]);
    // The second part made no tokens, so it is idle time.
    assert.equal(perToken, (2 * 750) / 100);
  });
  it("has no energy for the time that nobody watched", () => {
    const history = createHistory();
    for (const time of [0, 5, 600, 605]) history.add(at({tokens: 1, read: time}), time, 5);
    const {joules, seconds, perToken} = energyOver(history.since(0));
    assert.deepEqual([joules, seconds, perToken], [1000, 10, null]);
    assert.equal(energyOver([]).joules, null);
  });
  it("has no energy without a time of the reading", () => {
    const history = createHistory();
    for (const time of [0, 2, 4]) history.add(parse('gravel_gpu_power_watts{gpu="0"} 100\n'), time);
    assert.equal(energyOver(history.since(0)).joules, null);
  });
  it("has the energy of the time shown only", () => {
    const history = createHistory();
    for (let time = 0; time <= 20; time += 2) history.add(at({tokens: time, power: time < 10 ? 100 : 300, read: time}), time);
    assert.deepEqual(energyOver(history.since(12)), {joules: 8 * 300, seconds: 8, perToken: (8 * 300) / 8});
  });
  it("notices that a card is not read any more", () => {
    const history = createHistory();
    for (let time = 0; time <= 30; time += 2) history.add(at({tokens: 1, read: Math.min(time, 10)}), time);
    assert.equal(history.readingAge(30), 20);
  });
  it("sums a series up, without the gaps", () => {
    const points = [1, null, 3, 8].map((decode, time) => ({time, values: {decode}}));
    assert.deepEqual(summary(points, "decode"), {low: 1, high: 8, average: 4});
    assert.equal(summary(points, "other"), null);
  });
});

// A made-up server: a second of its work makes 50 tokens and 4 predicted copies, of which 2 are used, and its card is read at
// once. Its power changes, so that the energy depends on which readings are taken.
const SERIES = ["gravel_decode_tokens_total", 'gravel_gpu_power_watts{gpu="0"}', 'gravel_gpu_power_limit_watts{gpu="0"}',
  'gravel_gpu_sampled_timestamp_seconds{gpu="0"}', `${PREDICTED}{gpu="0"}`, `${PREDICTED_USED}{gpu="0"}`];
const COUNTERS = ["gravel_decode_tokens_total", PREDICTED, PREDICTED_USED];
const serverAt = (time, {from = 0, tokens = 0} = {}) => [tokens + 50 * (time - from), 100 + 20 * (time % 7), 250, 1e9 + time,
  4 * (time - from), 2 * (time - from)];
const textAt = (time, options) => ANY + COUNTERS.map((name) => `# TYPE ${name} counter\n`).join("")
  + serverAt(time, options).map((value, i) => `${SERIES[i]} ${value}\n`).join("");
// What the server keeps: every second of the last 5 minutes, and before them the last second of every 2.
const kept = (end, {from = 0, ...options} = {}) => {
  const samples = [];
  for (let time = Math.max(from, end - 3600); time <= end; time++) {
    if (time > end - 300 || time % 2 === 1) samples.push([time, ...serverAt(time, {from, ...options})]);
  }
  return samples;
};
const historyText = ({start = 1797000000, now, samples, series = SERIES, counters = COUNTERS}) => JSON.stringify({start, now, step: 1, series, counters, samples});
// What a view shows of the time from `span` seconds before its last reading.
const shown = (history, span) => {
  const points = history.since(history.since(0).at(-1).time - span);
  return {energy: energyOver(points), prediction: predictionOver(points, history.sample()), decode: summary(points, "decode"), power: summary(points, "power/0")};
};
const near = (found, expected, share, what) => assert.ok(Math.abs(found - expected) <= Math.abs(expected) * share, `${what}: ${found} and ${expected}`);

describe("the server's history", () => {
  it("is read as if the view had asked for each sample", () => {
    const loaded = readHistory(historyText({now: 3.5, samples: [[1, ...serverAt(1)], [2, ...serverAt(2)], [3, ...serverAt(3)]]}));
    assert.deepEqual([loaded.start, loaded.now, loaded.samples.map(({at}) => at)], [1797000000, 3.5, [1, 2, 3]]);
    const [first, second] = loaded.samples.map(({sample}) => sample);
    assert.equal(second.get("gravel_decode_tokens_total"), 100);
    assert.equal(second.get("gravel_gpu_power_watts", {gpu: "0"}), 140);
    assert.equal(growth(first, second, PREDICTED), 4);
    // The counters are counters, so that a restart shows.
    assert.equal(wasRestarted(second, first), true);
    assert.deepEqual(cardsOf(second), [{gpu: "0", main: false}]);
  });
  it("leaves out what cannot be read, and refuses what is no history", () => {
    const loaded = readHistory(historyText({now: 10, series: [...SERIES, 7, "not a series"], samples: [[1, 1, "x", null], [1, 5], [0.5, 5],
      "row", [null, 1], [2, 2, 1e300], [3, 3, 50, 250, 1, 2, 3, 4, 5, 6, 7], [11, 11]]}));
    assert.deepEqual(loaded.samples.map(({at, sample}) => [at, sample.get("gravel_decode_tokens_total"), sample.get("gravel_gpu_power_watts", {gpu: "0"})]),
      [[1, 1, null], [2, 2, null], [3, 3, 50]]);
    for (const text of ["", "<html>", "null", "{}", "[]", JSON.stringify({start: 1, now: 1, series: [], counters: []}),
      JSON.stringify({start: "1", now: 1, series: [], counters: [], samples: []})]) {
      assert.throws(() => readHistory(text), /cannot be read/, text);
    }
    assert.throws(() => readHistory(" ".repeat(MOST_HISTORY_TEXT + 1)), /too long/);
  });
  it("gives the same figures over the time shown after a reload, up to the thinning", () => {
    // A view that was open for 20 minutes, asking every second, and one that opens then and takes the history.
    const end = 1200, before = createHistory(), after = createHistory();
    for (let time = 0; time <= end; time++) before.add(parseMetrics(textAt(time)), 100 + time, 1);
    after.join(readHistory(historyText({now: end + 0.3, samples: kept(end)})), 3800 + end + 0.3);
    for (let time = end + 1; time <= end + 3; time++) {
      before.add(parseMetrics(textAt(time)), 100 + time, 1);
      after.add(parseMetrics(textAt(time)), 3800 + time, 1);
    }
    // The last 5 minutes have the same samples, at the same distances.
    const [a, b] = [before, after].map((history) => shown(history, 300));
    assert.deepEqual([b.prediction.predicted, b.prediction.used], [a.prediction.predicted, a.prediction.used]);
    assert.equal(b.decode.high, 50);
    assert.equal(a.decode.high, 50);
    near(b.energy.joules, a.energy.joules, 0.01, "energy");
    near(b.energy.seconds, a.energy.seconds, 0.01, "seconds");
    near(b.energy.perToken, a.energy.perToken, 0.01, "per token");
    // Before them the server kept one sample for every 2 s, and the view averages its points over 2 s.
    for (const span of [900, 3600]) {
      const [a, b] = [before, after].map((history) => shown(history, span));
      near(b.prediction.predicted, a.prediction.predicted, 0.01, `predicted in ${span} s`);
      near(b.prediction.share, a.prediction.share, 0.01, `share in ${span} s`);
      near(b.energy.joules, a.energy.joules, 0.02, `energy in ${span} s`);
      near(b.energy.perToken, a.energy.perToken, 0.02, `energy per token in ${span} s`);
      near(b.power.average, a.power.average, 0.02, `power in ${span} s`);
      assert.equal(b.decode.high, 50);
      assert.ok(Math.abs(b.decode.average - 50) < 1e-9, `${b.decode.average}`);
    }
    assert.deepEqual(after.latest().decode, 50);
  });
  it("joins the live readings without a jump, a break or a duplicate", () => {
    const history = createHistory();
    history.join(readHistory(historyText({now: 60.4, samples: kept(60)})), 1000.4);
    // The same history again, and a reading at once, add nothing twice.
    history.join(readHistory(historyText({now: 60.5, samples: kept(60)})), 1000.5);
    for (const time of [61, 62, 62.25, 62.5]) history.add(parseMetrics(textAt(time)), 940 + time, 0.25);
    const points = history.since(0), times = points.map(({time}) => time);
    assert.equal(runs(points, "decode").length, 1);
    assert.ok(times.every((time, i) => i === 0 || time - times[i - 1] > JOIN_GAP), times.join());
    assert.ok(points.slice(1).every(({values}) => Math.abs(values.decode - 50) < 1e-9));
    assert.equal(history.serverStart(), 1797000000);
  });
  it("has no rate over a moment for the first reading after it", () => {
    // Tokens that are counted in steps of 50 every half second, and a reading 0.1 s after the last sample of the history.
    const stepped = (time) => parseMetrics(ANY + counter("gravel_decode_tokens_total", ` ${50 * Math.floor(2 * time)}`));
    const history = createHistory();
    history.join({start: 1, now: 10.05, samples: [9, 10].map((at) => ({at, sample: stepped(at)}))}, 100.05);
    history.add(stepped(10.1), 100.1, 1);
    near(history.latest().decode, 100 / 1.1, 1e-9, "the first reading");
    history.add(stepped(11.1), 101.1, 1);
    near(history.latest().decode, 100, 1e-9, "the next one");
  });
  it("fills the time that the view missed from the same process", () => {
    const history = createHistory();
    for (let time = 0; time <= 30; time++) history.add(parseMetrics(textAt(time)), 200 + time, 1);
    history.join(readHistory(historyText({now: 30.2, samples: kept(30)})), 230.2);
    // The server was away for the view for a minute, and kept its samples.
    const from = history.needsFrom();
    assert.equal(from, 30);
    history.join(readHistory(historyText({now: 90.5, samples: kept(90).filter(([at]) => at > from)})), 290.5);
    history.add(parseMetrics(textAt(91)), 291, 1);
    const points = history.since(0);
    assert.equal(runs(points, "decode").length, 1);
    assert.equal(energyOver(points).seconds, 91);
    assert.equal(predictionOver(points, history.sample()).predicted, 4 * 91);
  });
  it("is not joined across a restart of the server, even when no counter went back", () => {
    const history = createHistory();
    history.join(readHistory(historyText({now: 100.1, samples: kept(100)})), 500.1);
    // Another process, whose counters began higher than the first one's ended.
    const options = {from: 0, tokens: 1e6};
    history.join(readHistory(historyText({start: 1797000500, now: 20.1, samples: kept(20, options)})), 530.1);
    history.add(parseMetrics(textAt(21, options)), 531, 1);
    const points = history.since(0);
    assert.equal(runs(points, "decode").length, 2);
    assert.ok(points.every(({values}) => values.decode === undefined || values.decode === null || Math.abs(values.decode - 50) < 1e-9));
    // Nothing is added for the time between the processes.
    assert.equal(predictionOver(points, history.sample()).predicted, 4 * (100 + 21));
    assert.equal(energyOver(points).seconds, 100 + 21);
    assert.equal(history.serverStart(), 1797000500);
    assert.ok(Math.abs(history.needsFrom() - 21) < 0.002, `${history.needsFrom()}`);
  });
  it("is asked for whole when a counter went back, because the process is not known then", () => {
    const history = createHistory();
    history.join(readHistory(historyText({now: 10.1, samples: kept(10)})), 100.1);
    assert.ok(history.needsFrom() > 0);
    history.add(parseMetrics(textAt(1)), 101, 1);
    assert.deepEqual([history.serverStart(), history.needsFrom()], [null, 0]);
    // The whole history of the new process then adds only what came after the view's last sample.
    history.join(readHistory(historyText({start: 1797000500, now: 2.1, samples: kept(2)})), 101.6);
    history.add(parseMetrics(textAt(3)), 102.6, 1);
    assert.deepEqual(history.since(100.5).filter(({values}) => typeof values.decode === "number").map(({time}) => time), [101.5, 102.6]);
  });
});

describe("predicted experts", () => {
  const at = (predicted, used) => parse(counter(PREDICTED, `{gpu="0"} ${predicted}`) + counter(PREDICTED_USED, `{gpu="0"} ${used}`));
  const watch = (steps, from = 0) => {
    const history = createHistory();
    steps.forEach(([predicted, used], i) => history.add(at(predicted, used), from + 2 * i));
    return history;
  };
  it("are a share of what was predicted in the time shown, with the counts", () => {
    // 1,000 copies were predicted before the view opened, and do not count.
    const history = watch([[1000, 400], [1010, 404], [1030, 410], [1040, 420]]);
    assert.deepEqual(predictionOver(history.since(0), history.sample()), {counted: true, off: false, predicted: 40, used: 20, share: 50});
    // Only the last two readings are in the time shown.
    assert.deepEqual(predictionOver(history.since(4), history.sample()), {counted: true, off: false, predicted: 10, used: 10, share: 100});
    // The chart takes the share over the readings of the last 4 to 10 s.
    assert.equal(history.latest().predictedUsed, 50);
  });
  it("say that prediction is off when nothing was ever predicted", () => {
    const history = watch([[0, 0], [0, 0], [0, 0]]);
    assert.deepEqual(predictionOver(history.since(0), history.sample()), {counted: true, off: true, predicted: 0, used: 0, share: null});
  });
  it("are not a share of nothing when no copy was predicted in the time shown", () => {
    const history = watch([[50, 20], [50, 20], [50, 20]]);
    assert.deepEqual(predictionOver(history.since(0), history.sample()), {counted: true, off: false, predicted: 0, used: 0, share: null});
  });
  it("need two readings", () => {
    const history = watch([[50, 20]]);
    assert.deepEqual(predictionOver(history.since(0), history.sample()), {counted: true, off: false, predicted: null, used: null, share: null});
  });
  it("are not counted by a server without the series", () => {
    const history = createHistory();
    for (const time of [0, 2, 4]) history.add(parse(""), time);
    assert.deepEqual(predictionOver(history.since(0), history.sample()), {counted: false, off: false, predicted: null, used: null, share: null});
  });
  it("add nothing over a restart, and nothing for the time that nobody looked", () => {
    const history = watch([[100, 50], [110, 55], [5, 1], [9, 3]]);
    history.add(at(29, 3), 60);
    history.add(at(39, 13), 62);
    assert.deepEqual(predictionOver(history.since(0), history.sample()), {counted: true, off: false, predicted: 24, used: 17, share: 100 * 17 / 24});
  });
  it("have a share over 10 s for the chart", () => {
    const values = derive({now: at(130, 52), before: at(120, 48), seconds: 2, wide: at(100, 40), wideSeconds: 10});
    assert.deepEqual([values.predictedCopies, values.predictedCopiesUsed, values.predictedUsed], [130, 52, 40]);
    assert.equal(derive({now: at(0, 0), before: at(0, 0), seconds: 2, wide: at(0, 0), wideSeconds: 10}).predictedUsed, null);
  });
  it("grow within each line, and not without two points", () => {
    const points = [[0, 1], [1, 3], [2, null], [3, 10], [4, 4], [5, 6]].map(([time, total]) => ({time, values: {total}}));
    assert.equal(grewOver(points, "total"), 2);
    assert.equal(grewOver(points.slice(0, 1), "total"), null);
    assert.equal(grewOver(points, "other"), null);
  });
});

describe("the experts on the SSD", () => {
  const MIB = 1024 * 1024;
  // A server with 2,421 experts in RAM. `n` seconds of its work: 800 experts on the main card and 200 on the CPU, 400 lookups of the
  // cache of which 100 missed, 100 reads of 1.69 MiB, 20 prefetched of which 15 were asked for.
  const at = (n) => parse(`gravel_tier_allocation_experts{tier="main"} 4\ngravel_tier_allocation_experts{tier="ram"} 6\n${RAM_EXPERTS} 2421\n${
    counter("gravel_expert_hits_total", `{tier="main"} ${800 * n}`, `{tier="ram"} ${200 * n}`)}${
    counter(RAM_LOOKUPS, `{result="hit"} ${300 * n}`, `{result="miss"} ${100 * n}`)}${counter(SSD_READS, ` ${100 * n}`)}${
    counter(SSD_BYTES, ` ${Math.round(169 * MIB * n)}`)}${counter(PREFETCHES, ` ${20 * n}`)}${counter(PREFETCH_HITS, ` ${15 * n}`)}`);
  // What a server with all experts in RAM exports.
  const allInRam = (n) => parse(`${RAM_EXPERTS} ${EXPERTS_TOTAL}\n${counter("gravel_expert_hits_total", `{tier="main"} ${n}`, `{tier="ram"} ${n}`)}${
    counter(RAM_LOOKUPS, '{result="hit"} 0', '{result="miss"} 0')}${counter(SSD_READS, " 0")}${counter(SSD_BYTES, " 0")}${
    counter(PREFETCHES, " 0")}${counter(PREFETCH_HITS, " 0")}`);
  it("are in use with fewer than all experts in RAM, or lookups of the cache", () => {
    assert.equal(ssdInUse(at(0)), true);
    assert.equal(ssdInUse(parse(`${RAM_EXPERTS} 2421\n`)), true);
    assert.equal(ssdInUse(parse(counter(RAM_LOOKUPS, '{result="hit"} 3'))), true);
  });
  it("are not in use with all experts in RAM, or a server that does not say", () => {
    assert.equal(ssdInUse(allInRam(5)), false);
    assert.equal(ssdInUse(parse(counter(RAM_LOOKUPS, '{result="hit"} 0'))), false);
    // The gauge is 0 before the engine has loaded, and in the CPU mode.
    assert.equal(ssdInUse(parse(`${RAM_EXPERTS} 0\n`)), false);
    assert.equal(ssdInUse(parse("")), false);
  });
  it("have the reads per second and where the experts came from over 10 s", () => {
    const values = derive({now: at(12), before: at(11), seconds: 1, wide: at(2), wideSeconds: 10});
    assert.equal(values.ssdReads, 100);
    assert.equal(Math.round(values.ssdBytes), Math.round(169 * MIB));
    assert.equal(values.prefetchUsed, 75);
    assert.deepEqual([values.prefetches, values.prefetchHits], [240, 180]);
    // The CPU's 20% split by the cache's misses, a quarter.
    assert.deepEqual([values["from/vram"], values["from/ram"], values["from/ssd"]], [80, 15, 5]);
  });
  it("have nothing from the SSD when the cache missed nothing, and nothing of nothing", () => {
    const still = derive({now: at(3), before: at(3), seconds: 1, wide: at(3), wideSeconds: 10});
    for (const key of ["from/vram", "from/ram", "from/ssd", "prefetchUsed"]) assert.equal(still[key], null, key);
    assert.equal(still.ssdReads, 0);
    const hits = (n, ram) => parse(`${RAM_EXPERTS} 2421\n${counter("gravel_expert_hits_total", `{tier="main"} ${n}`, `{tier="ram"} ${ram}`)}${
      counter(RAM_LOOKUPS, `{result="hit"} ${ram}`, '{result="miss"} 0')}`);
    const values = derive({now: hits(100, 50), before: null, seconds: 0, wide: hits(50, 0), wideSeconds: 10});
    assert.deepEqual([values["from/vram"], values["from/ram"], values["from/ssd"]], [50, 50, 0]);
  });
  it("have no shares from a server without the series, or with all experts in RAM", () => {
    const all = (n) => parse(counter("gravel_expert_hits_total", `{tier="main"} ${n}`, `{tier="ram"} ${n}`));
    const values = derive({now: all(20), before: all(10), seconds: 1, wide: all(0), wideSeconds: 10});
    for (const key of ["from/vram", "from/ram", "from/ssd", "ssdReads", "ssdBytes", "prefetchUsed", "prefetches"]) assert.equal(values[key], null, key);
    const inRam = derive({now: allInRam(20), before: allInRam(10), seconds: 1, wide: allInRam(0), wideSeconds: 10});
    for (const key of ["from/vram", "from/ram", "from/ssd", "prefetchUsed"]) assert.equal(inRam[key], null, key);
  });
  it("have the prefetched experts used over the time shown, and say when nothing was read ahead", () => {
    const history = createHistory();
    for (const n of [10, 11, 12, 13]) history.add(at(n), 2 * n);
    assert.deepEqual(prefetchOver(history.since(0), history.sample()), {counted: true, off: false, predicted: 60, used: 45, share: 75});
    const none = createHistory();
    for (const time of [0, 2]) none.add(parse(counter(PREFETCHES, " 0") + counter(PREFETCH_HITS, " 0")), time);
    assert.deepEqual(prefetchOver(none.since(0), none.sample()), {counted: true, off: true, predicted: 0, used: 0, share: null});
  });
});

describe("the interval", () => {
  it("is one of the choices, and the first is faster than the 2 s of before", () => {
    assert.deepEqual(INTERVALS, [0.25, 0.5, 1, 2, 5]);
    for (const interval of INTERVALS) assert.equal(readInterval(interval), interval);
    assert.ok(INTERVAL < 2 && INTERVALS.includes(INTERVAL));
  });
  it("is the first one for what was kept wrongly or not at all", () => {
    for (const kept of [null, undefined, "1", 0, 0.3, -1, NaN, Infinity, {}, [1], true]) assert.equal(readInterval(kept), INTERVAL, String(kept));
  });
  it("lets lines break after three of them, and never sooner than 2 s", () => {
    assert.deepEqual(INTERVALS.map(longestGap), [2, 2, 3, 6, 15]);
  });
});

describe("thin", () => {
  const point = (time, values) => ({time, values});
  it("averages each value over its step, at the time of the last point", () => {
    const points = [point(0, {a: 1, b: 4}), point(0.5, {a: 3, b: null}), point(1, {a: 10, b: null}), point(1.5, {a: 20, b: null})];
    assert.deepEqual(thin(points, 1), [point(0.5, {a: 2, b: 4}), point(1.5, {a: 15, b: null})]);
  });
  it("keeps its steps where they are when points are added", () => {
    const points = Array.from({length: 9}, (_, i) => point(i * 0.25, {a: i}));
    const before = thin(points.slice(0, 6), 1), after = thin(points, 1);
    assert.deepEqual(after.slice(0, 1), before.slice(0, 1));
    assert.deepEqual(after.map(({time}) => time), [0.75, 1.75, 2]);
  });
  it("keeps what ends a line, and nothing across it", () => {
    const points = [point(0, {a: 1}), point(0.2, {}), point(0.4, {a: 3}), point(0.6, {a: 5})];
    assert.deepEqual(thin(points, 1), [point(0, {a: 1}), point(0.2, {}), point(0.6, {a: 4})]);
  });
  it("averages only the values that it was asked for", () => {
    assert.deepEqual(thin([point(0, {a: 1, b: 2}), point(0.5, {a: 3, b: 4})], 1, ["a"]), [point(0.5, {a: 2})]);
  });
  it("leaves points that are further apart than a step as they are", () => {
    const points = [point(0, {a: 1}), point(2, {a: 2}), point(4, {a: 3})];
    assert.deepEqual(thin(points, 1), points);
  });
});

describe("numbers", () => {
  it("are short and have units", () => {
    assert.deepEqual([format.watts(7.84), format.watts(183.4), format.bytes(11 * 2 ** 30), format.bytesPerSecond(1.4e9), format.duration(0.00012),
      format.duration(0.0123), format.duration(0.5), format.duration(90), format.energy(500), format.energy(7200), format.energy(3.6e9), format.energy(0), format.percent(99.95), format.speed(88.25)],
    ["7.8 W", "183 W", "11 GiB", "1.4 GB/s", "120 µs", "12.3 ms", "500 ms", "2 min", "0.000139 kWh", "0.002 kWh", "1,000 kWh", "0 kWh", "100%", "88.3 tok/s"]);
  });
  it("make round axes", () => {
    assert.deepEqual(ticks(100), [0, 25, 50, 75, 100]);
    assert.deepEqual(ticks(250), [0, 100, 200, 300]);
    assert.deepEqual(ticks(1, {whole: true}), [0, 1]);
    for (const top of [0, 1e-6, 0.003, 7, 1234, 9e12]) {
      const lines = ticks(top);
      assert.ok(lines.length >= 2 && lines.length <= 6 && lines.at(-1) >= top * 0.999, `${top}: ${lines}`);
    }
  });
});

describe("the left margin of a chart", () => {
  it("is never less than before, so short values look as they did", () => {
    assert.equal(leftMargin({labels: ["0", "50", "100"], width: 800}), 66);
  });

  it("grows to fit the widest value on the axis, so no digit is cut off", () => {
    const margin = leftMargin({labels: ["0", "2,000 tok/s", "4,000 tok/s", "8,000 tok/s"], width: 800});
    assert.ok(margin >= "8,000 tok/s".length * 7.5 + 8, `margin ${margin}`);
  });

  it("stays within a third of a narrow chart and a fixed most", () => {
    assert.ok(leftMargin({labels: ["123,456,789,000 tok/s"], width: 300}) <= 100);
    assert.ok(leftMargin({labels: ["123,456,789,000 tok/s"], width: 2000}) <= 140);
  });
});
