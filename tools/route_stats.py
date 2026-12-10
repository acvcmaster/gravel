#!/usr/bin/env python3
"""Summarizes a routing trace from `cargo run --example route_trace`.

Usage: route_stats.py models/reference-logits/routing-trace/routing.jsonl

Prints distinct experts per layer and rows per expert for windows of W tokens, and the hit rate of a
tier of N experts under LRU and heat, in the order the trace would touch them. Standard library only.
"""

import collections
import json
import statistics
import sys

LAYERS = 40
TIERS = (1000, 2000, 3000, 4000, 5400, 6000, 8000)


def load(path):
    sequences = collections.defaultdict(list)
    for line in open(path):
        row = json.loads(line)
        sequences[row["sequence"]].append(row)
    return sequences


def key(layer, expert):
    return layer * 256 + expert


def windows(rows, width):
    """Consecutive non-overlapping windows, as decoding takes them."""
    return [rows[start:start + width] for start in range(0, len(rows) - width + 1, width)]


def per_window(rows):
    print("| W | windows | distinct experts per layer: mean | min | max | of possible | sharing gain |"
          " rows/expert 1 | 2 | 3 | 4 | 5+ | largest layer's D, mean |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for width in range(1, 9):
        distinct = []
        histogram = collections.Counter()
        largest = []
        for window in windows(rows, width):
            per_layer = []
            for layer in range(LAYERS):
                counts = collections.Counter()
                for row in window:
                    for expert, _ in row["routing"][layer]:
                        counts[expert] += 1
                per_layer.append(len(counts))
                histogram.update(counts.values())
            distinct.extend(per_layer)
            largest.append(max(per_layer))
        total = sum(histogram.values())
        cells = [histogram[n] / total for n in (1, 2, 3, 4)]
        cells.append(sum(v for n, v in histogram.items() if n >= 5) / total)
        mean = statistics.mean(distinct)
        print(f"| {width} | {len(windows(rows, width))} | {mean:.2f} | {min(distinct)} | {max(distinct)} | {8 * width} |"
              f" {8 * width / mean:.2f} | " + " | ".join(f"{cell:.1%}" for cell in cells) +
              f" | {statistics.mean(largest):.1f} |")


def accesses(rows, width):
    """The tier accesses of decoding in windows of W: each distinct expert of a layer once."""
    for window in windows(rows, width):
        for layer in range(LAYERS):
            experts = {expert for row in window for expert, _ in row["routing"][layer]}
            for expert in sorted(experts):
                yield key(layer, expert)


def lru_hits(stream, capacity, warmup):
    cache = collections.OrderedDict()
    hits = total = 0
    for index, item in enumerate(stream):
        hit = item in cache
        if hit:
            cache.move_to_end(item)
        else:
            cache[item] = True
            if len(cache) > capacity:
                cache.popitem(last=False)
        if index >= warmup:
            hits += hit
            total += 1
    return hits / total if total else float("nan")


def heat_hits(stream, resident):
    hits = sum(item in resident for item in stream)
    return hits / len(stream) if stream else float("nan")


def tiers(sequences):
    print("\n| trace | accesses | distinct | tier N | LRU, second half | heat, same trace (oracle) | heat, learned on the other trace |")
    print("|---|---|---|---|---|---|---|")
    names = list(sequences)
    heats = {name: collections.Counter(accesses(rows, 1)) for name, rows in sequences.items()}
    for name in names:
        stream = list(accesses(sequences[name], 1))
        others = [other for other in names if other != name]
        other_heat = sum((heats[other] for other in others), collections.Counter())
        for capacity in TIERS:
            oracle = {item for item, _ in heats[name].most_common(capacity)}
            learned = {item for item, _ in other_heat.most_common(capacity)}
            print(f"| {name} | {len(stream)} | {len(set(stream))} | {capacity} |"
                  f" {lru_hits(stream, capacity, len(stream) // 2):.1%} |"
                  f" {heat_hits(stream, oracle):.1%} |"
                  f" {heat_hits(stream, learned):.1%} |")


def main():
    sequences = load(sys.argv[1])
    for name, rows in sequences.items():
        print(f"\n### {name}: {len(rows)} tokens; next token predicted by the model equals the text at "
              f"{sum(a['top1'] == b['token'] for a, b in zip(rows, rows[1:])) / max(1, len(rows) - 1):.0%} of positions")
        per_window(rows)
    tiers(sequences)
    together = collections.Counter(key(layer, e[0]) for rows in sequences.values() for row in rows
                                   for layer in range(LAYERS) for e in row["routing"][layer])
    print(f"\nall traces: {sum(together.values())} accesses, {len(together)} distinct of 10240; "
          f"top 3000 hold {sum(c for _, c in together.most_common(3000)) / sum(together.values()):.1%}, "
          f"top 5400 hold {sum(c for _, c in together.most_common(5400)) / sum(together.values()):.1%}")


if __name__ == "__main__":
    main()
