"""Compare corrected trainer behavior on identical P20 and P22 inputs."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from pokemon.p18_verify import audit_ladder
from pokemon.p20 import streak
from pokemon.scale_audit import verify


def compare(old, new):
    a, b = np.array(old), np.array(new)
    verify(a.shape == b.shape, "size")
    return dict(
        attempts=a.size,
        changed=int((a != b).sum()),
        silver_changed=int(((a >= 35) != (b >= 35)).sum()),
        before=float(a.mean()),
        after=float(b.mean()),
    )


def audit(base):
    changes = {}
    for slot, prior in [("ladder", 20), ("players", 22)]:
        new = base / ("p23-" + slot)
        old = base / f"p{prior}-run"
        with gzip.open(old / "panels.json.gz") as f, gzip.open(new / "panels.json.gz") as g:
            verify(json.load(f) == json.load(g), "Different panels")
        a, b = [json.loads((path / "results.json").read_bytes()) for path in (old, new)]
        verify(
            a == json.loads((Path(__file__).parent / f"results/p{prior}.json").read_bytes()),
            "Wrong source",
        )
        if slot == "ladder":
            verify(
                a["engine"] == b["engine"] and len(a["rows"]) == len(b["rows"]),
                "Engine or team count",
            )
            audit_ladder(new)
            for x, y in zip(a["rows"], b["rows"], strict=True):
                verify(
                    {k: v for k, v in x.items() if k != "lengths"}
                    == {k: v for k, v in y.items() if k != "lengths"},
                    "Different players",
                )
            stats = compare([r["lengths"] for r in a["rows"]], [r["lengths"] for r in b["rows"]])
        else:
            for k in ("teams", "weights", "compiled"):
                verify(a[k] == b[k], "Different player or engine")
            paths = np.full((6, 15, 16), -1)
            for path in new.glob("paths-*.jsonl.gz"):
                with gzip.open(path) as f:
                    for line in f:
                        s, j, k, played = json.loads(line)
                        verify(paths[s, j, k] == -1, "Duplicate")
                        paths[s, j, k] = streak(played)
            verify(paths.tolist() == b["paths"] and paths.min() >= 0, "Bad path record")
            stats = compare(a["paths"], b["paths"])
        changes[slot] = dict(delta=stats, results=b)
    return changes


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    print(json.dumps(audit(cli.parse_args().base), separators=(",", ":")))
