"""Recount P53 and P54 from the saved paired outcomes and frozen candidates."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.overnight import atomic
from pokemon.p46 import legal
from pokemon.p49 import POINTS, lineup
from pokemon.p53 import methods, practice, proposals
from pokemon.scale_audit import verify


def scores(pairs):
    verify(
        isinstance(pairs, list)
        and len(pairs) == 64
        and all(isinstance(p, str) and len(p) == 2 and set(p) <= POINTS.keys() for p in pairs),
        "Invalid paired outcomes",
    )
    return sum(POINTS[x] for p in pairs for x in p)


def summary(rows, study=53):
    methods(study)
    verify([r.get("i") for r in rows] == list(range(64)), "Missing paired searches")
    verify(all(len(r["outcomes"]) == 4 for r in rows), "Missing method")
    a = np.array([[scores(pairs) for pairs in r["outcomes"]] for r in rows])
    verify(a.shape == (64, 4), "Missing method")
    draws = np.random.default_rng(study).integers(64, size=(10000, 64))

    def describe(z):
        d = z / 256
        return dict(
            mean=float(d.mean()),
            interval=np.quantile(d[draws].mean(axis=1), [0.025, 0.975]).tolist(),
            iqm=float(np.sort(d)[16:48].mean()),
            spread=[float(d.min()), float(d.max())],
            better=int((d > 0).sum()),
            tied=int((d == 0).sum()),
            worse=int((d < 0).sum()),
        )

    diff = a[:, 1 if study == 54 else 3] - a[:, 0]
    flips = np.random.default_rng(study * 10).choice([-1, 1], size=(49999, 64))
    p = (1 + int((np.abs(flips @ diff) >= abs(diff.sum())).sum())) / 50000
    main = describe(diff)
    return dict(
        methods=[describe(v) for v in a.T],
        changes=[describe(v - a[:, 0]) for v in a.T],
        interaction=describe(a[:, 3] - a[:, 2] - a[:, 1] + a[:, 0]),
        p=p,
        advance=main["mean"] >= 0.05 and main["interval"][0] > 0 and p < 0.05,
    )


def read(path):
    return json.loads(path.read_bytes())


def report(folder):
    verify(read(folder / "status.json")["phase"] == "complete", "Incomplete run")
    study = read(folder / "manifest.json").get("study", 53)
    rows = []
    counts = Counter()
    for i in range(64):
        train = read(folder / f"train-{i}.json")
        test = read(folder / f"test-{i}.json")
        verify(train["i"] == test["i"] == i, "Index drift")
        pool = train["pool"]
        if study == 54:
            verify(train["panels"] == practice(train["bank"], i, study), "Panel drift")
        diagnostics = []
        for j, key in enumerate(methods(study)):
            hist = train["arms"][key]
            verify(len(hist) == 8 and hist[0] == train["arms"]["uniform"][0], "Founder drift")
            best = []
            for k, h in enumerate(hist):
                verify(len(h["teams"]) == 6 and all(legal(t, pool) for t in h["teams"]), "Roster")
                verify(len(h["games"]) == 36 and all(len(v) == 2 for v in h["games"]), "Budget")
                counts.update("".join(h["games"]))
                points = np.array([sum(POINTS[x] for x in p) for p in h["games"]]).reshape(6, 6)
                totals = points.sum(axis=1).tolist()
                order = sorted(range(6), key=lambda idx: (-totals[idx], h["teams"][idx]))
                verify(
                    points.tolist() == h["matrix"]
                    and totals == h["totals"]
                    and order == h["order"],
                    "Scoring drift",
                )
                if k:
                    expected = proposals(hist[:k], pool, i, k - 1, key, study)
                    verify(expected == (h["teams"], h["edits"], h["chances"]), "Edit drift")
                best.append(max(totals) / 24)
            verify(
                lineup(pool, hist[-1]["teams"][hist[-1]["order"][0]]) == test["teams"][j],
                "Winner drift",
            )
            edits = [e for h in hist for e in h["edits"]]
            diagnostics.append(
                dict(
                    training=best,
                    attempts=sum(e["directed"] for e in edits),
                    used=sum(e["used"] for e in edits),
                    weights=hist[-1]["chances"],
                    slots=[sum(e["slot"] == k for e in edits) for k in range(3)],
                )
            )
            for prev in range(j):
                if test["teams"][j] == test["teams"][prev]:
                    verify(test["outcomes"][j] == test["outcomes"][prev], "Duplicate diverged")
        rows.append(dict(**test, diagnostics=diagnostics))
    verify(sum(counts.values()) == 147456, "Training count")
    tests = Counter(x for r in rows for arm in r["outcomes"] for pair in arm for x in pair)
    return dict(
        **read(folder / "manifest.json"),
        rows=rows,
        summary=summary(rows, study),
        training=dict(counts),
        test=dict(tests),
        games=sum(counts.values()) + sum(tests.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    atomic(args.out, report(args.folder))
