"""Check P40 against the frozen decisions and recount all battle outcomes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.p38 import orders
from pokemon.p39_analysis import stability
from pokemon.p40 import analyze, freeze, leads, prior
from pokemon.scale_audit import verify


def replay_scout(path, d):
    cases = d["cases"]
    stats = json.loads((path / "scout.json").read_bytes())
    delta = np.full((len(cases), 8), -2, dtype=int)
    caps = 0
    for file in path.glob("scout-*.gz"):
        with gzip.open(file) as f:
            for line in f:
                index, battles = json.loads(line)
                verify(
                    0 <= index < len(cases) and (delta[index] == -2).all() and len(battles) == 16,
                    "duplicate or malformed pair",
                )
                for k, b in enumerate(battles):
                    verify(b["winner"] in ("", "p1", "p2") and b["commands"], "missing outcome")
                    caps += int(b["capped"])
                    win = int(b["winner"] == "p1" and not b["capped"])
                    if k % 2:
                        delta[index, k // 2] += win
                    else:
                        delta[index, k // 2] = -win
    verify(
        caps == stats["caps"] and stats["games"] == 16 * len(cases) and delta.min() >= -1,
        "partial scout",
    )
    result = analyze(cases, delta)
    result["skippedRolls"] = []
    for keep in (False, True):
        subset = delta[[case[-1] == keep for case in cases]]
        result["skippedRolls"].append([int(np.sum(subset == x)) for x in (-1, 0, 1)])
    return dict(
        result,
        **stats,
        rolls=delta.tolist(),
        positions=[c[:2] for c in cases],
        margin=[c[-2] for c in cases],
    )


def verify_scout(d):
    delta = np.array(d["rolls"])
    keep = np.array(d["margin"]) >= 0.05
    verify(
        delta.shape == (d["changes"], 8) and len(set(map(tuple, d["positions"]))) == len(keep),
        "pair ids",
    )
    verify(d["kept"] == keep.sum() and d["n"] == 32768, "decisions")
    for v, key in [(delta, "full"), (delta[keep], "rule"), (-delta[~keep], "primary")]:
        verify(v.sum() / (8 * d["n"]) == d[key]["difference"], "wrong denominator")
    for i, subset in enumerate([delta[~keep], delta[keep]]):
        verify([int((subset == x).sum()) for x in (-1, 0, 1)] == d["skippedRolls"][i], "reversals")


def replay_leads(root, path):
    saved = json.loads((path / "results.json").read_bytes())
    tower = Tower(root, 100)
    with gzip.open(path / "panels.json.gz") as f:
        verify(
            json.load(f) == [ladder(tower, j, prefix="P40-streak") for j in range(32)],
            "panel drift",
        )
    old = prior(38)
    verify(
        [r["team"] for r in saved["rows"]]
        == [t for trio in old["teams"][::4] for t in orders(trio)],
        "team change",
    )
    lengths = np.full((192, 32), -1, dtype=int)
    caps = games = 0
    for file in path.glob("worker-*.jsonl.gz"):
        with gzip.open(file) as f:
            for line in f:
                i, j, played = json.loads(line)
                verify(0 <= i < 192 and 0 <= j < 32 and lengths[i, j] == -1, "duplicate streak")
                lengths[i, j] = streak(played)
                games += len(played)
                caps += int(played[-1]["capped"])
    verify(
        lengths.min() >= 0 and lengths.tolist() == [r["lengths"] for r in saved["rows"]],
        "incomplete leads",
    )
    verify(saved["caps"] == caps and saved["games"] == games, "lead budget")
    x = lengths.reshape(64, 3, 32)
    rows = leads(x)
    for r, z in zip(rows, stability(x), strict=True):
        r["newSupport"] = z["shares"]
    return dict(games=games, caps=caps, rows=rows, lengths=x.tolist())


def audit(folder, fit, root, sim, out):
    d = json.loads((out / "frozen.json").read_bytes())
    rebuilt = freeze(folder, fit, root, sim)
    for k, v in rebuilt.items():
        if k in ("practice", "scores"):
            np.testing.assert_allclose(v, d[k], atol=1e-10, rtol=0)
        else:
            verify(d[k] == v, "frozen " + k)
    trials = replay_scout(out, d)
    verify_scout(trials)
    fixed = replay_leads(root, out / "leads")
    finished = json.loads((out / "finished.json").read_bytes())
    verify(trials["games"] + fixed["games"] == finished["games"], "battle count")
    atomic(
        HERE / "results/p40.json", dict(finished, scout=trials, fixed=fixed, revision=d["revision"])
    )
    print(finished, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "fit", "root", "sim", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    audit(args.folder, args.fit, args.root, args.sim, args.out)
