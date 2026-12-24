"""Verify every P81 order checkpoint before publishing completed results."""

import argparse
import hashlib
import time
from itertools import permutations
from pathlib import Path

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.overnight import HERE, atomic, dump
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p80 import BLOCKS, FIELD, ITEMS, check_batch, check_field, stamp
from pokemon.p81 import BUDGET
from pokemon.p81_analysis import summarize
from pokemon.scale_audit import verify


def signature(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def recount(prior, out, root):
    result = read(out / "result.json")
    manifest = read(out / "manifest.json")
    verify(all(result[k] == v for k, v in manifest.items()), "Manifest mismatch")
    verify(all(digest(HERE / f) == v for f, v in manifest["files"].items()), "Source drift")
    reference = read(prior / "result.json")
    verify(reference == read(HERE / "results/p80.json"), "Reference mismatch")
    verify(digest(prior / "trios.bin") == manifest["order"], "Field changed")
    verify(digest(prior / "presets.json") == manifest["presets"], "Presets changed")
    packed = (prior / "trios.bin").read_bytes()
    presets = read(prior / "presets.json")
    names = sorted(presets)
    verify(len(names) == 209, "Species count")
    check_field(packed, len(names))
    tower = Streak(root)
    orders = tuple(permutations(range(3)))

    def team(i):
        return [
            dict(presets[names[v]], item=item)
            for v, item in zip(packed[3 * i : 3 * i + 3], ITEMS, strict=True)
        ]

    def variants(t):
        return [[t[j] for j in order] for order in orders]

    totals = {}

    def accumulate(stage, rows, count, width):
        check_batch(rows, count, width)
        counter = totals.setdefault(stage, dict(starts=0, games=0, caps=0))
        counter["starts"] += count * width
        for k in ("games", "caps"):
            counter[k] += sum(r[k] for r in rows)
        return [r["lengths"] for r in rows]

    def chunk(label, key, count, width):
        data = read(out / (label + ".json"))
        verify(
            data["key"] == key and data["sha"] == signature(data["rows"]),
            "Checkpoint mismatch " + label,
        )
        return accumulate(label.split("-")[0], data["rows"], count, width)

    example = read(out / "orders.json")
    verify(example == read(HERE / "results/p81-orders.json"), "Demonstration mismatch")
    verify(example["teams"] == variants(reference["teams"][0]), "Demonstration teams")
    example_scores = [[] for _ in orders]
    for i in range(256):
        panels = [schedule(tower, f"P81-orders-{i}", 70, True)]
        verify(read(out / f"orders-{i}-schedule.json") == panels, "Demonstration sequence")
        rows = accumulate("orders", read(out / f"orders-{i}.json"), 6, 1)
        for row, target in zip(rows, example_scores, strict=True):
            target.extend(row)
    verify(
        example_scores == example["scores"]
        and totals["orders"]["games"] == example["games"]
        and totals["orders"]["caps"] == example["caps"],
        "Demonstration scores",
    )

    promoted = []
    for i in range(BLOCKS):
        ids = list(range(i * FIELD // BLOCKS, (i + 1) * FIELD // BLOCKS))
        panels = [schedule(tower, f"P80-screen-{i}", 70, True)]
        verify(read(prior / f"screen-{i}-schedule.json") == panels, "P80 sequence")
        base = read(prior / f"screen-{i}.json")
        verify(
            base["key"] == signature(["screen", i, ids, panels])
            and base["sha"] == signature(base["rows"]),
            "P80 checkpoint",
        )
        check_batch(base["rows"], len(ids), 1)
        columns = [[r["lengths"][0] for r in base["rows"]]]
        for k in range(1, 6):
            columns.append(
                [r[0] for r in chunk(f"screen-{i}-{k}", signature([base["key"], k]), len(ids), 1)]
            )
        screen_best = [max(v) for v in zip(*columns, strict=True)]
        chosen = sorted(range(len(ids)), key=lambda j: (-screen_best[j], ids[j]))[:8]
        promoted.extend(ids[j] for j in chosen)
    verify(
        promoted == read(out / "promoted.json") and len(set(promoted)) == BLOCKS * 8,
        "Promoted identities",
    )
    panels = [schedule(tower, f"P81-retest-{i}", 70, True) for i in range(16)]
    verify(panels == read(out / "retest-panels.json"), "Retest sequences")
    candidates = []
    for i in range(0, len(promoted), 8):
        ids = promoted[i : i + 8]
        rows = chunk(f"retest-{i}", signature([signature(panels), ids]), len(ids) * 6, 16)
        for j, trio in enumerate(ids):
            values = [sum(r) for r in rows[j * 6 : j * 6 + 6]]
            order = max(range(6), key=values.__getitem__)
            candidates.append((values[order], trio, order))
    best = sorted(candidates, key=lambda x: (-x[0], x[1]))[:128]
    originals = [team(i) for _, i, _ in best] + [reference["teams"][0]]
    picks = [k for _, _, k in best]
    verify(
        read(out / "frozen.json") == dict(best=[[i, k] for _, i, k in best], originals=originals),
        "Frozen selection",
    )
    verify(result["originals"] == originals and result["picks"] == picks, "Finalist order")
    teams = [t for original in originals for t in variants(original)]
    frozen_key = signature(teams)
    scores = [[] for _ in teams]
    for i in range(1024):
        panels = [schedule(tower, f"P81-test-{i}", 70, True)]
        verify(read(out / f"test-{i}-schedule.json") == panels, "Test sequence")
        rows = chunk(f"test-{i}", signature([frozen_key, i, panels]), len(teams), 1)
        for row, target in zip(rows, scores, strict=True):
            target.extend(row)
    verify(scores == result["scores"], "Final score identities")
    verify(
        totals == result["totals"] and sum(t["starts"] for t in totals.values()) == BUDGET,
        "Accounting",
    )
    verify(sum(t["games"] for t in totals.values()) <= BUDGET * 70, "Battle budget")
    verify(summarize(scores, picks) == result["summary"], "Summary mismatch")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "out", "root"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--gallery", type=Path)
    cli.add_argument("--watch", action="store_true")
    args = cli.parse_args()
    if args.watch:
        deadline = read(args.out / "manifest.json")["started"] + 72 * 3600 + 120
        while not (args.out / "result.json").exists():
            verify(time.time() < deadline, "Watch deadline")
            verify(
                read(args.out / "status.json")["stage"] not in ("failed", "stopped"), "Run stopped"
            )
            time.sleep(30)
    report = recount(args.prior, args.out, args.root)
    stamp(HERE / "results/p81.json", report)
    atomic(HERE / "results/p81-verified.json", dict(sha256=digest(HERE / "results/p81.json")))
    if args.gallery:
        from pokemon.scale_publish import publish

        publish(args.gallery, args.root)
