#!/usr/bin/env python3
"""CALCULATED (not measured) upper bounds on decode speed from expert execution alone.

Usage: expert_limit_calc.py ROUTING_JSONL TILED_OUTPUT EXCHANGE_OUTPUT

Inputs are measurements: the routing trace (`route_trace`), and the `tiled` and `exchange` output of
the `cold_limit` example. The model: every layer runs one grouped launch pair over the window's
distinct experts, at the measured microseconds per group (8-token rows, linear between sizes). In peer
mode a layer costs max(main's group, round trip + peer's group). Ignored, so the true speed is lower:
dense layers, attention, routing, drafting, sampling, misses to RAM, sync between the two cards.
"""

import collections
import json
import random
import re
import sys

LAYERS = 40
ACCEPTED = 4.35
TARGETS = {"prose": 268, "code": 350, "structured": 630}


def group_times(path):
    """{card: [(experts, us per group)]} for 8-token rows."""
    times, card = collections.defaultdict(list), None
    for line in open(path):
        if line.startswith("### Whole expert"):
            card = line.strip().split(", ")[-1].replace("NVIDIA GeForce ", "")
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) == 8 and cells[1] == "8" and cells[2].isdigit():
            times[card].append((int(cells[2]), float(cells[6])))
    return times


def round_trips(path):
    """{main card: {tokens: us}} for 8 KB back per token, mapped memory, both cards busy."""
    trips, card = collections.defaultdict(dict), None
    for line in open(path):
        found = re.search(r"main = NVIDIA GeForce (.*)$", line)
        if found:
            card = found.group(1).strip()
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) == 8 and cells[2] == "8 KB":
            trips[card][int(cells[1])] = float(cells[4].split()[0])
    return trips


def at(table, count):
    if count == 0:
        return 0.0
    if count <= table[0][0]:
        return table[0][1]
    for (low, low_us), (high, high_us) in zip(table, table[1:]):
        if count <= high:
            return low_us + (high_us - low_us) * (count - low) / (high - low)
    return table[-1][1] * count / table[-1][0]


def layer_sets(rows, width):
    for start in range(0, len(rows) - width + 1, width):
        window = rows[start:start + width]
        yield [{expert for row in window for expert, _ in row["routing"][layer]} for layer in range(LAYERS)]


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def main():
    sequences = collections.defaultdict(list)
    for line in open(sys.argv[1]):
        row = json.loads(line)
        sequences[row["sequence"]].append(row)
    times, trips = group_times(sys.argv[2]), round_trips(sys.argv[3])
    cards = list(times)
    print(f"CALCULATED. {ACCEPTED} tokens accepted per 8-token window; 1 per 1-token window. Targets {TARGETS}.")
    print("\n| trace | window | card | us/window, experts only | tok/s bound | serial launches (measured 25 us each) tok/s |")
    print("|---|---|---|---|---|---|")
    for name, rows in sequences.items():
        for width, accepted in ((1, 1.0), (8, ACCEPTED)):
            windows = list(layer_sets(rows, width))
            serial = mean(sum(len(layer) for layer in window) for window in windows) * 25
            for card in cards:
                us = mean(sum(at(times[card], len(layer)) for layer in window) for window in windows)
                print(f"| {name} | {width} | {card}, all experts resident | {us:.0f} | {accepted / us * 1e6:.0f} | {accepted / serial * 1e6:.0f} |")
    print("\n| trace | window | main | main share of experts | placement | us/window | tok/s bound | of which round trips us |")
    print("|---|---|---|---|---|---|---|---|")
    for name, rows in sequences.items():
        heat = collections.Counter((layer, e) for row in rows for layer in range(LAYERS) for e, _ in row["routing"][layer])
        for width, accepted in ((1, 1.0), (8, ACCEPTED)):
            windows = list(layer_sets(rows, width))
            for main_card in cards:
                peer = next(card for card in cards if card != main_card)
                for share in (0.2, 0.35, 0.5, 0.65):
                    rng = random.Random(7)
                    everything = [(layer, e) for layer in range(LAYERS) for e in range(256)]
                    rng.shuffle(everything)
                    count = int(len(everything) * share)
                    hottest = [item for item, _ in heat.most_common(count)]
                    filler = [item for item in everything if item not in heat][: count - len(hottest)]
                    for label, home in (("random", set(everything[:count])), ("hottest on main (oracle heat)", set(hottest + filler))):
                        total, waits = 0.0, 0.0
                        for window in windows:
                            for layer, experts in enumerate(window):
                                mine = sum((layer, e) in home for e in experts)
                                theirs = len(experts) - mine
                                trip = trips[main_card][width] if theirs else 0.0
                                total += max(at(times[main_card], mine), trip + at(times[peer], theirs))
                                waits += trip
                        us = total / len(windows)
                        print(f"| {name} | {width} | {main_card} | {share:.0%} | {label} | {us:.0f} | {accepted / us * 1e6:.0f} | {waits / len(windows):.0f} |")


if __name__ == "__main__":
    main()
