"""Evaluate a single recommended swap against leaving the starting order alone."""

import argparse
import gzip
import json
import re
import signal
from fractions import Fraction
from pathlib import Path

import numpy as np

from pokemon.emerald_pool import PRET_COMMIT, name
from pokemon.overnight import HERE, atomic, revision
from pokemon.p55 import digest
from pokemon.p80 import ITEMS
from pokemon.p81 import indices
from pokemon.p83 import ORDERS, inputs, scores_for
from pokemon.stat_goals import stat_value
from pokemon.tower_catalog import clean

RESULTS = HERE / "results"
ARCHIVE = RESULTS / "p87-inputs.npz"
BLOCKS = range(64, 144)
SEED = 87


def target_order(start, preferred):
    lineup = list(start)
    pos = lineup.index(preferred)
    lineup[0], lineup[pos] = lineup[pos], lineup[0]
    return ORDERS.index(tuple(lineup))


TARGET = np.array([[target_order(o, k) for o in ORDERS] for k in range(3)])
SWAPPED = TARGET != np.arange(6)


def capture(prior, out, root):
    if revision(root) != PRET_COMMIT:
        raise ValueError("Unexpected Emerald revision")
    ids = inputs(prior, out)
    source = clean(root / "src/data/pokemon/species_info.h")
    speeds = {
        name(k): int(v)
        for k, v in re.findall(r"\[SPECIES_(\w+)\]\s*=\s*\{[^}]*?\.baseSpeed\s*=\s*(\d+)", source)
    }
    names = sorted(json.loads((prior / "presets.json").read_bytes()))
    y = np.vstack([scores_for(prior, out, i) for i in BLOCKS])
    rows = ids[indices(BLOCKS.start).start : indices(BLOCKS.stop - 1).stop]
    np.savez_compressed(
        ARCHIVE,
        ids=rows.astype(np.uint8),
        scores=y.astype(np.uint8),
        base=np.array([speeds[n] for n in names]),
        names=np.array(names),
    )


def contributions(scores, ranks):
    """Six units per starting order let one, two or three choices split exactly."""
    scores = scores.astype(np.int64, copy=False)
    winners = ranks == ranks.max(axis=1, keepdims=True)
    weight = winners * (6 // winners.sum(axis=1, keepdims=True))
    chosen = scores[:, TARGET]
    delta = chosen - scores[:, None, :]
    # A given lead has two possible orders, equally likely after the swap.
    gains = (
        weight * (scores.reshape(-1, 3, 2).sum(axis=2) * 3 - scores.sum(axis=1)[:, None])
    ).sum()
    weighted = weight[:, :, None] * np.ones(6, dtype=int)
    hist = np.bincount((delta + 70).ravel(), weights=weighted.ravel(), minlength=141).astype(
        np.int64
    )
    if gains != hist @ np.arange(-70, 71) or hist.sum() != 36 * len(scores):
        raise ValueError("Random-order expectation disagrees with explicit swaps")
    before = scores[:, None, :] >= 7
    after = chosen >= 7
    return dict(
        hist=hist,
        gain=int(gains),
        tie=int((winners.sum(axis=1) > 1).sum()),
        clear=int(weighted[after & ~before].sum()),
        miss=int(weighted[before & ~after].sum()),
    )


def summarize(records, n):
    hist = np.sum([r["hist"] for r in records], axis=0)
    total = int(hist.sum())
    if total != n * 36:
        raise ValueError("Incomplete comparison")
    positive = int(hist[71:] @ np.arange(1, 71))
    negative = int(hist[:70] @ np.arange(70, 0, -1))
    return dict(
        hist=hist.tolist(),
        units=total,
        tied_picks=sum(r["tie"] for r in records),
        longer=int(hist[71:].sum()),
        equal=int(hist[70]),
        shorter=int(hist[:70].sum()),
        no_swap=total // 3,
        gained=positive,
        lost=negative,
        gain=(positive - negative) / total,
        clear=sum(r["clear"] for r in records),
        miss=sum(r["miss"] for r in records),
    )


def paired(gains, sizes):
    """Resample the crossed training fits and test lists, preserving their pairing."""
    rng = np.random.default_rng(SEED)
    fits, lists = gains.shape
    rows = rng.integers(fits, size=(10000, fits))
    cols = rng.integers(lists, size=(10000, lists))
    boot = gains[rows[:, :, None], cols[:, None, :]].mean(axis=1).sum(axis=1) / sizes[cols].sum(
        axis=1
    )
    by_list = gains.mean(axis=0) / sizes
    q = lists // 4
    return dict(
        mean=float(gains.mean(axis=0).sum() / sizes.sum()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        middle=float(np.sort(by_list)[q:-q].mean()),
        by_fit=(gains.sum(axis=1) / sizes.sum()).tolist(),
        slices=[
            float(gains[:, i : i + 20].mean(axis=0).sum() / sizes[i : i + 20].sum())
            for i in range(0, lists, 20)
        ],
        by_list=by_list.tolist(),
    )


def examples(ids, y, ranks, names, speed):
    chosen = ranks.argmax(axis=1)
    after = TARGET[chosen]
    gaps = np.take_along_axis(y, after, axis=1) - y

    def row(i, j):
        return dict(
            index=int(i),
            start=int(j),
            end=int(after[i, j]),
            scores=y[i].tolist(),
            choices=np.flatnonzero(ranks[i] == ranks[i].max()).tolist(),
            members=[
                dict(name=names[k], speed=int(speed[k]), item=ITEMS[m])
                for m, k in enumerate(ids[i])
            ],
        )

    rows = {f"first{i}": row(i, 0) for i in range(3)}
    for key, flag in (("longer", gaps > 0), ("shorter", gaps < 0), ("equal", gaps == 0)):
        points = np.argwhere(
            flag
            & SWAPPED[chosen]
            & ((ranks == ranks.max(axis=1, keepdims=True)).sum(axis=1) == 1)[:, None]
        )
        if len(points):
            rows[key] = row(*points[0])
    return rows


def analyze():
    preset_file = RESULTS / "p81-screen.json.gz"
    with gzip.open(preset_file) as stream:
        presets = json.load(stream)["presets"]
    names = sorted(presets)
    with np.load(ARCHIVE, allow_pickle=False) as data:
        if names != data["names"].tolist():
            raise ValueError("Species order mismatch")
        base = data["base"]
        ids = data["ids"].astype(int)
        y = data["scores"].astype(int)
    sizes = np.array([len(indices(i)) for i in BLOCKS])
    if (
        ids.shape != (sizes.sum(), 3)
        or y.shape != (len(ids), 6)
        or ids.min() < 0
        or ids.max() >= len(names)
        or y.min() < 0
        or y.max() > 70
        or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)
    ):
        raise ValueError("Invalid trio or streak")
    with np.load(RESULTS / "p83-inputs.npz", allow_pickle=False) as data:
        all_ids = np.vstack([data["species"], ids])
    if len(np.unique(np.sort(all_ids, axis=1), axis=0)) != len(all_ids):
        raise ValueError("Duplicated trio across samples")
    speed = np.array(
        [
            stat_value("spe", int(b), m["ivs"]["spe"], m["evs"]["spe"], m["level"], m["nature"])
            for b, m in zip(base, (presets[n] for n in names), strict=True)
        ]
    )
    source = RESULTS / "p84.json"
    fit = json.loads(source.read_bytes())
    if len(fit["rules"]) != 5 or fit["training_blocks"] != 40:
        raise ValueError("Unexpected training split")
    rules = []
    for r in fit["rules"]:
        values = [Fraction(*r.get(str(i), [0, 1])) for i in range(len(names))]
        ranks = {v: k for k, v in enumerate(sorted(set(values)))}
        rules.append(np.array([ranks[v] for v in values]))
    result = dict(
        trios=len(y),
        lists=len(BLOCKS),
        first_block=BLOCKS.start,
        fits=len(rules),
        random=float(y.mean()),
        random_seven=float((y >= 7).mean()),
        orders=[list(o) for o in ORDERS],
        source={
            p.name: digest(p) for p in (ARCHIVE, source, preset_file, RESULTS / "p83-inputs.npz")
        },
        emerald=PRET_COMMIT,
        seed=SEED,
    )
    contrasts = []
    for label, predictors in (("fastest", [speed]), ("learned", rules)):
        records = []
        for rule in predictors:
            for x, z in zip(
                np.split(ids, sizes.cumsum()[:-1]), np.split(y, sizes.cumsum()[:-1]), strict=True
            ):
                records.append(contributions(z, rule[x]))
        gains = np.array([r["gain"] for r in records]).reshape(-1, len(sizes)) / 36
        contrasts.append(gains)
        result[label] = dict(
            **summarize(records, len(y) * len(predictors)),
            comparison=paired(gains, sizes),
            examples=examples(ids, y, predictors[0][ids], names, speed),
        )
    result["primary"] = paired(contrasts[1] - contrasts[0], sizes)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("prior", "out", "root"):
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    signal.alarm(180)
    if any(vars(args).values()):
        if not all(vars(args).values()):
            parser.error("Provide all three input paths or none to replay")
        capture(args.prior, args.out, args.root)
    result = analyze()
    if args.prior:
        atomic(RESULTS / "p87.json", dict(revision=revision(HERE), **result))
    elif result != {
        k: v for k, v in json.loads((RESULTS / "p87.json").read_bytes()).items() if k != "revision"
    }:
        raise ValueError("P87 did not reproduce")
    print(result["trios"], result["primary"]["mean"], result["primary"]["interval"])
