"""Pack and restore the original screening scores reused for ordered trios."""

import argparse
import gzip
import json
from pathlib import Path

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.overnight import HERE, atomic, dump
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p80 import BLOCKS, FIELD, check_batch, check_field, field
from pokemon.p81 import indices, signature
from pokemon.scale_audit import verify

ARCHIVE = HERE / "results/p81-screen.json.gz"


def pack(prior):
    reference = read(HERE / "results/p80.json")
    verify(reference == read(prior / "result.json"), "Different P80 run")
    verify(read(prior / "status.json")["stage"] == "complete", "Incomplete P80")
    blocks = []
    for i in range(BLOCKS):
        record = read(prior / f"screen-{i}.json")
        rows = record["rows"]
        check_batch(rows, len(indices(i)), 1)
        verify(signature(rows) == record["sha"], "Changed screen rows")
        blocks.append(
            dict(
                key=record["key"],
                sha=record["sha"],
                streaks=[r["lengths"][0] for r in rows],
                capped=[j for j, r in enumerate(rows) if r["caps"]],
            )
        )
    return dict(
        reference=digest(HERE / "results/p80.json"),
        presets=read(prior / "presets.json"),
        preset_hash=digest(prior / "presets.json"),
        order_hash=digest(prior / "trios.bin"),
        blocks=blocks,
    )


def restore(root, out):
    data = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    verify(data["reference"] == digest(HERE / "results/p80.json"), "Wrong reference")
    verify(len(data["blocks"]) == BLOCKS, "Missing blocks")
    out.mkdir()
    packed = field(len(data["presets"]))
    check_field(packed, 209)
    (out / "trios.bin").write_bytes(packed)
    atomic(out / "presets.json", data["presets"])
    verify(
        digest(out / "presets.json") == data["preset_hash"]
        and digest(out / "trios.bin") == data["order_hash"],
        "Field drift",
    )
    tower = Streak(root)
    games = caps = 0
    for i, b in enumerate(data["blocks"]):
        panels = [schedule(tower, f"P80-screen-{i}", 70, True)]
        key = signature(["screen", i, list(indices(i)), panels])
        capped = set(b["capped"])
        rows: list[dict] = [
            dict(games=min(v + 1, 70), caps=int(j in capped), lengths=[v])
            for j, v in enumerate(b["streaks"])
        ]
        check_batch(rows, len(indices(i)), 1)
        verify(key == b["key"] and signature(rows) == b["sha"], "Restored checkpoint mismatch")
        games += sum(r["games"] for r in rows)
        caps += sum(r["caps"] for r in rows)
        atomic(out / f"screen-{i}-schedule.json", panels)
        atomic(out / f"screen-{i}.json", dict(key=key, sha=b["sha"], rows=rows))
    reference = read(HERE / "results/p80.json")
    verify(
        reference["totals"]["screen"] == dict(starts=FIELD, games=games, caps=caps), "P80 totals"
    )
    atomic(out / "result.json", reference)
    atomic(
        out / "status.json",
        dict(stage="complete", source="verified P80 screen archive", screened=FIELD, games=games),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pack", type=Path)
    mode.add_argument("--restore", type=Path)
    cli.add_argument("--root", type=Path)
    args = cli.parse_args()
    if args.pack:
        data = pack(args.pack)
        body = gzip.compress(dump(data).encode(), compresslevel=6, mtime=0)
        if ARCHIVE.exists():
            verify(json.loads(gzip.decompress(ARCHIVE.read_bytes())) == data, "Archive drift")
        else:
            with ARCHIVE.open("xb") as f:
                f.write(body)
    elif args.root:
        restore(args.root, args.restore)
    else:
        cli.error("Restoring the deterministic schedules requires --root")
