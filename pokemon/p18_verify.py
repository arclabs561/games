"""Verify tournament receipts independently of search ranking and publication."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from pokemon.p18 import ARMS, STAGES
from pokemon.scale_audit import verify


def audit_search(path):
    result = json.loads((path / "results.json").read_bytes())
    frozen = json.loads((path / "frozen.json").read_bytes())
    runs = result["runs"]
    verify(
        len(runs) == 15
        and all(
            all(r[k] == v for k, v in f.items()) for r, f in zip(runs, frozen["runs"], strict=True)
        ),
        "changed finalists",
    )
    panels = {}
    counts = Counter()
    caps = 0
    best = {}
    aggregates = {}
    seen = set()
    with gzip.open(path / "races.jsonl.gz", "rt") as log:
        for line in log:
            b = json.loads(line)
            label = tuple(b["label"])
            verify(label not in seen, "duplicate batch")
            seen.add(label)
            rows = b["rows"]
            panel = b["panel"]
            n = len(panel)
            verify(
                len(b["entries"]) == len(rows) and all(len(row) == n for row in rows),
                "incomplete batch",
            )
            caps += sum(v[2] for row in rows for v in row)
            scores = [sum(v[0] for v in row) for row in rows]
            if len(label) == 4:
                s, a, g, stage = label
                verify(n == STAGES[stage] and len(rows) == 64 >> stage, "stage budget")
                verify(panels.setdefault((s, g, stage), panel) == panel, "unpaired selection")
                counts[a] += len(rows) * n
                if stage == 0:
                    totals = Counter()
                for entry, score in zip(b["entries"], scores, strict=True):
                    key = json.dumps(entry, sort_keys=True)
                    if stage:
                        verify(key in totals, "new qualifier")
                    totals[key] += score
                if stage == 3:
                    score = max(totals.values())
                    aggregates[s, a, g] = score
                    if (s, a) not in best or score > best[s, a][0]:
                        best[s, a] = (score, g, {k for k, v in totals.items() if v == score})
            else:
                tag, i = label
                r = runs[i]
                verify(panels.setdefault(tag, panel) == panel, "unpaired validation")
                counts[tag] += len(rows) * n
                verify(all(e[0] == r["team"] for e in b["entries"]), "changed test team")
                if tag == "test":
                    expected = [t["program"] for t in runs if t["seed"] == r["seed"]] + [[]]
                    verify([e[1] for e in b["entries"]] == expected, "wrong player")
                    verify(
                        scores == [r["cross"][a] for a in ARMS] + [r["base"]]
                        and scores[ARMS.index(r["arm"])] == r["wins"],
                        "wrong test score",
                    )
                elif tag == "blocks":
                    verify(
                        [
                            sum(all(v[0] for v in row[j : j + 7]) for j in range(0, 224, 7))
                            for row in rows
                        ]
                        == [r["blocks"], r["base_blocks"]],
                        "wrong block score",
                    )
                else:
                    verify(tag == "hard" and scores == [r["stress"]], "wrong stress score")
    for r in runs:
        score, g, options = best[r["seed"], r["arm"]]
        verify(
            score == r["score"]
            and g == r["generation"]
            and json.dumps([r["team"], r["program"]], sort_keys=True) in options,
            "wrong champion",
        )
        verify(
            [aggregates[r["seed"], r["arm"], k] for k in range(1, 9)]
            == [h["score"] for h in r["history"]],
            "wrong history",
        )
    verify(
        len(seen) == 525
        and all(counts[a] == 51200 for a in ARMS)
        and sum(counts.values()) == result["games"]
        and caps == result["caps"],
        "budget",
    )
    return dict(counts)


def audit_ladder(path):
    d = json.loads((path / "results.json").read_bytes())
    with gzip.open(path / "panels.json.gz") as f:
        panels = json.load(f)
    verify(len(panels) == 64, "start count")
    for p in panels:
        verify(
            len(p) == 70 and [i + 1 for i, e in enumerate(p) if e["trainer"] == 1022] == [35, 70],
            "Brain positions",
        )
        for j in range(0, 70, 7):
            verify(len({e["trainer"] for e in p[j : j + 7]}) == 7, "trainer repeated")
        for i, e in enumerate(p):
            t = e["trainer"]
            if t != 1022:
                lo, hi = d["ranges"][int(i % 7 == 6)][min(i // 7, 7)]
                verify(lo <= t <= hi, "trainer tier")
            verify(all(m["level"] == 100 for m in e["rival"]), "level")
    seen = set()
    games = caps = 0
    for shard in path.glob("shard-*.jsonl.gz"):
        with gzip.open(shard) as log:
            for line in log:
                j, k, battles = json.loads(line)
                verify((j, k) not in seen, "duplicate start")
                seen.add((j, k))
                wins = [b["winner"] == "p1" and not b["capped"] for b in battles]
                n = d["rows"][j]["lengths"][k]
                verify(wins == [True] * n + ([False] if n < 70 else []), "path differs")
                games += len(wins)
                caps += sum(b["capped"] for b in battles)
    verify(len(seen) == 2048 and games == d["games"] and caps == d["caps"], "ladder totals")
    return games


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["search", "ladder"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print((audit_search if args.kind == "search" else audit_ladder)(args.folder))
