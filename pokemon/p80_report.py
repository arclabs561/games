"""Recheck the completed census and rebuild the private results page."""

import argparse
import hashlib
import time
from pathlib import Path

from pokemon.overnight import HERE, atomic, dump
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p80 import BLOCKS, FIELD, ITEMS, check_batch, check_field, leaders, stamp
from pokemon.p80_analysis import summarize
from pokemon.scale_audit import verify


def recount(folder):
    verify((folder / "result.json").is_file(), "No completed trial")
    result = read(folder / "result.json")
    verify(
        all(result[k] == v for k, v in read(folder / "manifest.json").items()), "Manifest mismatch"
    )
    packed = (folder / "trios.bin").read_bytes()
    field = read(folder / "field.json")
    check_field(packed, len(field["names"]))
    verify(
        digest(folder / "trios.bin") == field["sha256"] and field["total"] == FIELD, "Changed field"
    )
    presets = read(folder / "presets.json")
    verify(sorted(presets) == field["names"], "Catalog mismatch")
    totals = {}

    def batch(stage, index, entries, panels=None):
        chunk = read(folder / f"{stage}-{index}.json")
        if panels is None:
            panels = read(folder / f"{stage}-{index}-schedule.json")
        key = hashlib.sha256(dump([stage, index, entries, panels]).encode()).hexdigest()
        rows = chunk["rows"]
        check_batch(rows, len(entries), len(panels))
        verify(
            chunk["key"] == key and hashlib.sha256(dump(rows).encode()).hexdigest() == chunk["sha"],
            "Batch mismatch",
        )
        counts = totals.setdefault(stage, dict(starts=0, caps=0, games=0))
        counts["starts"] += len(entries) * len(panels)
        for name in ("caps", "games"):
            counts[name] += sum(r[name] for r in rows)
        return [r["lengths"] for r in rows]

    promoted = []
    for i in range(BLOCKS):
        ids = list(range(i * FIELD // BLOCKS, (i + 1) * FIELD // BLOCKS))
        ranks = leaders(batch("screen", i, ids), 8)
        promoted.extend(ids[j] for j in ranks)
    verify(promoted == read(folder / "promoted.json"), "Screen mismatch")
    panels = read(folder / "retest-panels.json")
    scores = [
        v
        for i in range(0, len(promoted), 16)
        for v in batch("retest", i, promoted[i : i + 16], panels)
    ]
    frozen = read(folder / "frozen.json")
    ids = [promoted[i] for i in leaders(scores, 128)]
    verify(ids == frozen["ids"] and frozen["teams"] == result["teams"], "Finalist mismatch")
    for i, team in zip(ids, result["teams"][:-1], strict=True):
        expected = [
            dict(presets[field["names"][x]], item=item)
            for x, item in zip(packed[3 * i : 3 * i + 3], ITEMS, strict=True)
        ]
        verify(team == expected, "Wrong team")
    for source in ("results/p76.json", "results/p78.json"):
        verify(digest(HERE / source) == result["files"][source], "Reference changed")
    prior = read(HERE / "results/p76.json")["finalists"]
    replay = read(HERE / "results/p78.json")["rows"]
    baseline = max(range(len(prior)), key=lambda i: sum(row["scores"][i] for row in replay))
    verify(prior[baseline]["team"] == result["teams"][-1], "Reference mismatch")
    for i in range(1024):
        column = batch("test", i, result["teams"])
        verify(column == [[row[i]] for row in result["scores"]], "Score mismatch")
    verify(totals == result["totals"], "Counts mismatch")
    verify(result["summary"] == summarize(result["teams"], result["scores"]), "Analysis drift")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--watch", action="store_true")
    cli.add_argument("--gallery", type=Path)
    cli.add_argument("--root", type=Path)
    args = cli.parse_args()
    if args.watch:
        until = read(args.folder / "manifest.json")["started"] + 72 * 3600 + 120
        while time.time() < until:
            if (args.folder / "result.json").is_file() or read(args.folder / "status.json")[
                "stage"
            ] in ("failed", "stopped"):
                break
            time.sleep(30)
    report = recount(args.folder)
    stamp(HERE / "results/p80.json", report)
    if read(args.folder / "status.json")["stage"] != "complete":
        # The final result is atomic. A crash may have prevented the next status write.
        total = report["totals"]["test"]["starts"]
        counts = dict(
            stage="complete",
            total=total,
            done=total,
            screened=FIELD,
            field=FIELD,
            games=sum(row["games"] for row in report["totals"].values()),
            updated=int(time.time()),
        )
        atomic(args.folder / "status.json", counts)
        if args.gallery:
            from pokemon.gallery_login import STORE

            atomic(STORE / "census-progress.json", counts)
    if args.gallery:
        from pokemon.scale_publish import publish

        publish(args.gallery, args.root)
