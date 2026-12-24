"""Measure every one-swap comparison in complete P81 practice blocks."""

import argparse
import time
from itertools import permutations
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic, revision
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p80 import BLOCKS, FIELD, check_batch, check_field
from pokemon.p81 import indices, signature
from pokemon.scale_audit import verify

EARLY = 64
SWAPS = ((0, 1), (0, 2), (1, 2))
ORDERS = list(permutations(range(3)))


def edges(a, b):
    result = []
    for i, order in enumerate(ORDERS):
        other = list(order)
        other[a], other[b] = other[b], other[a]
        j = ORDERS.index(tuple(other))
        if i < j:
            result.append((i, j))
    return result


def inputs(prior, out):
    meta = read(out / "manifest.json")
    verify(
        meta["order"] == digest(prior / "trios.bin")
        and meta["presets"] == digest(prior / "presets.json"),
        "Changed field",
    )
    verify(
        meta["files"]["results/p80.json"] == digest(HERE / "results/p80.json"), "Different study"
    )
    verify(read(prior / "result.json")["compiled"] == meta["engine"], "Different engines")
    packed = (prior / "trios.bin").read_bytes()
    check_field(packed, 209)
    return np.frombuffer(packed, dtype=np.uint8).reshape(FIELD, 3).astype(np.int64)


def scores_for(prior, out, i):
    ids = list(indices(i))
    panel = read(prior / f"screen-{i}-schedule.json")
    key = signature(["screen", i, ids, panel])
    columns = []
    for k in range(6):
        path = out / f"screen-{i}-{k}.json" if k else prior / f"screen-{i}.json"
        chunk = read(path)
        verify(
            chunk["key"] == (signature([key, k]) if k else key)
            and chunk["sha"] == signature(chunk["rows"]),
            "Checkpoint mismatch",
        )
        check_batch(chunk["rows"], len(ids), 1)
        columns.append([r["lengths"][0] for r in chunk["rows"]])
    return np.asarray(columns, dtype=np.int64).T


def sample_blocks(prior, out, limit):
    verify(0 < limit <= BLOCKS, "Block count")
    ids = inputs(prior, out)
    for i in range(limit):
        span = indices(i)
        yield ids[span.start : span.stop], scores_for(prior, out, i)


def archived_blocks():
    with np.load(HERE / "results/p83-inputs.npz", allow_pickle=False) as rows:
        ids = rows["species"]
        scores = rows["scores"]
    verify(len(ids) == len(scores) == indices(EARLY - 1).stop, "Truncated P83 data")
    for i in range(EARLY):
        span = indices(i)
        yield ids[span.start : span.stop], scores[span.start : span.stop]


def thresholds(x):
    return np.bincount(x.ravel(), minlength=71)[::-1].cumsum()[::-1][1:]


def aggregate(y):
    y = np.asarray(y)
    verify(
        y.ndim == 2
        and y.shape[1] == 6
        and len(y) > 0
        and y.dtype.kind in "iu"
        and y.min() >= 0
        and y.max() <= 70,
        "Streak matrix",
    )
    y = y.astype(np.int64)
    counts = []
    curves = []
    for a, b in SWAPS:
        left, right = zip(*edges(a, b), strict=True)
        x, z = y[:, left], y[:, right]
        diff = np.abs(x - z)
        either = thresholds(np.maximum(x, z))
        flips = either - thresholds(np.minimum(x, z))
        verify(flips.sum() == diff.sum(), "Discrete area identity")
        counts.append(
            [
                int((diff > 0).sum()),
                int(diff.sum()),
                int(flips[6]),
                int((diff > 0).any(axis=1).sum()),
            ]
        )
        curves.append(np.stack([flips, either]))
    # Six times the centered sums of squares keeps every value integral.
    total = int((6 * (y * y).sum(axis=1) - y.sum(axis=1) ** 2).sum())
    residual = int(3 * ((y[:, ::2] - y[:, 1::2]) ** 2).sum())
    span = np.bincount(np.ptp(y, axis=1), minlength=71)
    return dict(
        n=len(y),
        swaps=counts,
        span=span.tolist(),
        lead=(curves[0] + curves[1]).tolist(),
        reserve=curves[2].tolist(),
        ss6=[total - residual, residual],
    )


def combine(blocks, interval=True):
    n = sum(b["n"] for b in blocks)
    swaps = np.asarray([b["swaps"] for b in blocks], dtype=np.int64)
    sizes = np.array([b["n"] for b in blocks], dtype=np.int64)
    delta = swaps[:, 0, 0] + swaps[:, 1, 0] - 2 * swaps[:, 2, 0]
    gaps = delta * 100 / (6 * sizes)
    q = len(gaps) // 4
    report = dict(
        trios=n,
        orders=n * 6,
        swap_counts=swaps.sum(axis=0).tolist(),
        gap=float(100 * delta.sum() / (6 * n)),
        middle=float(np.sort(gaps)[q : len(gaps) - q].mean()),
        directions=[int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum())],
    )
    for k in ("span", "lead", "reserve", "ss6"):
        report[k] = np.sum([b[k] for b in blocks], axis=0).tolist()
    if interval:
        rng = np.random.default_rng(83)
        draws = []
        for _ in range(100):
            ids = rng.integers(0, len(blocks), size=(100, len(blocks)))
            draws.extend(100 * delta[ids].sum(axis=1) / (6 * sizes[ids].sum(axis=1)))
        report["interval"] = np.quantile(draws, [0.025, 0.975]).tolist()
    return report


def trend(blocks, updated):
    result = combine(blocks, False)
    a, b, c = result["swap_counts"]
    totals = [
        *result["span"],
        *result["lead"][0],
        *result["lead"][1],
        *result["reserve"][0],
        *result["reserve"][1],
        a[1] + b[1],
        c[1],
        c[3],
        *result["ss6"],
        a[0],
        b[0],
        a[1],
        b[1],
    ]
    verify(len(totals) == 360, "Trend schema")
    points = [[r["n"], r["swaps"][0][0] + r["swaps"][1][0], r["swaps"][2][0]] for r in blocks]
    return dict(blocks=points, totals=totals, updated=updated)


def report(blocks, source):
    verify(len(blocks) in (EARLY, BLOCKS), "Unexpected cutoff")
    rows = [dict(n=b["n"], swaps=b["swaps"]) for b in blocks]
    return dict(
        revision=source, seed=83, blocks=rows, summary=combine(blocks), trend=trend(blocks, 0)
    )


def watch(prior, out):
    from pokemon.gallery_login import STORE

    meta = read(out / "manifest.json")
    inputs(prior, out)
    blocks = []
    while True:
        before = len(blocks)
        while len(blocks) < BLOCKS and all(
            (out / f"screen-{len(blocks)}-{k}.json").exists() for k in range(1, 6)
        ):
            blocks.append(aggregate(scores_for(prior, out, len(blocks))))
        if len(blocks) > before:
            atomic(STORE / "order-trends.json", trend(blocks, int(time.time())))
        if len(blocks) == BLOCKS:
            atomic(HERE / "results/p83-full.json", report(blocks, revision(HERE)))
            return
        if (
            read(out / "status.json")["stage"] in ("failed", "stopped", "complete")
            or time.time() > meta["started"] + 72 * 3600 + 180
        ):
            raise RuntimeError("Incomplete or stopped screen")
        time.sleep(30)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true")
    modes.add_argument("--watch", action="store_true")
    args = cli.parse_args()
    if args.watch:
        watch(args.prior, args.out)
    else:
        sample = sample_blocks(args.prior, args.out, BLOCKS if args.full else EARLY)
        if args.full:
            blocks = [aggregate(y) for _, y in sample]
        else:
            parts = list(sample)
            ids, scores = zip(*parts, strict=True)
            np.savez_compressed(
                HERE / "results/p83-inputs.npz",
                species=np.vstack(ids).astype(np.uint8),
                scores=np.vstack(scores).astype(np.uint8),
            )
            blocks = [aggregate(y) for _, y in archived_blocks()]
        data = report(blocks, revision(HERE))
        atomic(HERE / "results" / ("p83-full.json" if args.full else "p83.json"), data)
