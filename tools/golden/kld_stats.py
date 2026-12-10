#!/usr/bin/env python3
"""Summarizes `kld_baseline` results: `kld_stats.py OUTPUT_DIR TOKENS`.

Pools the seeds of each variation and text. Intervals are 95% bootstrap intervals that resample whole
seeds and blocks of 16 consecutive positions, because neighbouring tokens share recurrent state. They
cover this text only: one prose and one code sample cannot show how texts differ.
"""

import collections
import json
import pathlib
import sys

import numpy

BLOCK = 16
DRAWS = 2000
MARGINS = [0.0, 0.125, 0.25, 0.5, 1.0, 2.0, float("inf")]


def load(directory: pathlib.Path, tokens: int):
    """Returns {(variation, text): [rows of one seed, ...]}."""
    runs = collections.defaultdict(list)
    for path in sorted(directory.glob(f"*-{tokens}.jsonl")):
        name, seed, text, _ = path.stem.split("-")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == tokens, path
        runs[(name, text)].append(rows)
    return runs


def interval(values: numpy.ndarray, statistic) -> tuple[float, float]:
    """The bootstrap interval of a statistic of a [seeds, positions] array."""
    generator = numpy.random.default_rng(1)
    seeds, positions = values.shape
    starts = numpy.arange(0, positions, BLOCK)
    draws = []
    for _ in range(DRAWS):
        chosen = generator.choice(starts, len(starts))
        index = numpy.concatenate([numpy.arange(s, min(s + BLOCK, positions)) for s in chosen])
        draws.append(statistic(values[generator.integers(0, seeds, seeds)][:, index]))
    return float(numpy.quantile(draws, 0.025)), float(numpy.quantile(draws, 0.975))


def print_drift(runs, count: int) -> None:
    """Prints each layer's relative stream error and expert-set changes over the first tokens."""
    for (name, text), seeds in sorted(runs.items(), key=lambda item: (item[0][1], item[0][0])):
        if "drift" not in seeds[0][0]:
            continue

        drift = numpy.array([[row["drift"] for row in rows[:count]] for rows in seeds])
        changed = numpy.array([[row["experts_changed"] for row in rows[:count]] for rows in seeds])
        drift, changed = (values.reshape(-1, values.shape[-1]) for values in (drift, changed))
        print(f"\n{text}, {name}: first {count} tokens, {len(seeds)} seeds, {len(drift)} token steps")
        print("| Layer | Median drift | p90 | Max | Steps with another expert set |")
        print("|---|---|---|---|---|")
        for layer in range(drift.shape[1]):
            values = drift[:, layer]
            print(f"| {layer} | {numpy.median(values):.2e} | {numpy.quantile(values, 0.9):.2e} |"
                  f" {values.max():.2e} | {int(changed[:, layer].sum())} ({changed[:, layer].mean():.1%}) |")


def main() -> None:
    runs = load(pathlib.Path(sys.argv[1]), int(sys.argv[2]))
    array = lambda seeds, field: numpy.array([[row[field] for row in rows] for rows in seeds], float)

    print("| Text | Variation | Seeds | Mean KLD (95%) | Median | p99 (95%) | Worst |"
          " Worst run's mean | Top-1 agreement (95%) | Largest logit difference |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (name, text), seeds in sorted(runs.items(), key=lambda item: (item[0][1], item[0][0])):
        kld = array(seeds, "kld")
        agree = array(seeds, "top1") == array(seeds, "varied_top1")
        p99 = lambda values: numpy.quantile(values, 0.99)
        low, high = interval(kld, numpy.mean)
        low99, high99 = interval(kld, p99)
        low1, high1 = interval(agree, numpy.mean)
        print(f"| {text} | {name} | {len(seeds)} | {kld.mean():.2e} ({low:.1e}–{high:.1e}) |"
              f" {numpy.median(kld):.2e} | {p99(kld):.2e} ({low99:.1e}–{high99:.1e}) | {kld.max():.2e} |"
              f" {kld.mean(axis=1).max():.2e} | {agree.mean():.2%} ({low1:.1%}–{high1:.1%}) |"
              f" {array(seeds, 'largest_difference').max():.3f} |")

    print("\nTop-1 changes by the reference's margin between its two first tokens: changed / all")
    heads = [f"{low}" if low == high else f"({low}, {high}]" for low, high in
             [(0.0, 0.0), *zip(MARGINS[:-1], MARGINS[1:])]]
    print("| Text | Variation | " + " | ".join(heads) + " |")
    print("|---|---|" + "---|" * len(heads))
    for (name, text), seeds in sorted(runs.items(), key=lambda item: (item[0][1], item[0][0])):
        margin = array(seeds, "margin")
        changed = array(seeds, "top1") != array(seeds, "varied_top1")
        bins = [margin == 0.0] + [
            (margin > low) & (margin <= high) for low, high in zip(MARGINS[:-1], MARGINS[1:])
        ]
        cells = [f"{int(changed[inside].sum())} / {int(inside.sum())}" for inside in bins]
        print(f"| {text} | {name} | " + " | ".join(cells) + " |")

    parts = 4 if int(sys.argv[2]) < 512 else 8
    print(f"\nMean KLD by position, in {parts} equal parts")
    print("| Text | Variation | " + " | ".join(str(i + 1) for i in range(parts)) + " | Spearman with position |")
    print("|---|---|" + "---|" * (parts + 1))
    for (name, text), seeds in sorted(runs.items(), key=lambda item: (item[0][1], item[0][0])):
        kld = array(seeds, "kld")
        mean = kld.mean(axis=0)
        ranks = mean.argsort().argsort()
        correlation = numpy.corrcoef(ranks, numpy.arange(len(ranks)))[0, 1] if mean.any() else float("nan")
        cells = [f"{part.mean():.2e}" for part in numpy.array_split(kld, parts, axis=1)]
        print(f"| {text} | {name} | " + " | ".join(cells) + f" | {correlation:+.2f} |")

    for count in sorted({min(16, int(sys.argv[2])), int(sys.argv[2])}):
        print_drift(runs, count)


if __name__ == "__main__":
    main()
