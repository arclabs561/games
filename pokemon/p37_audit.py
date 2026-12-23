"""Recount every P37 attempt and check preselection against frozen files."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p18 import spread
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.p33 import load
from pokemon.p35 import choose, expected, panel
from pokemon.p35_model import Design
from pokemon.p36 import family
from pokemon.p37 import design
from pokemon.scale_audit import verify


def prior_trios():
    older = json.loads((HERE / "results/p35.json").read_bytes())
    disagreements = json.loads((HERE / "results/p36.json").read_bytes())
    return {family(r["team"]) for r in older["rows"]} | {
        family(t) for p in disagreements["picks"] for t in p["teams"]
    }


def check_scores(data):
    a = data["rows"]
    b = data["disagreement"]
    verify(len(a) == 256 and len(b["picks"]) == 64 and len(b["rows"]) == 128, "panel sizes")
    lengths = np.array([r["lengths"] for r in a])
    verify(lengths.shape == (256, 32), "main attempts")
    for mode, r in data["frozen"].items():
        verify(choose(np.array(r["predictions"])) == r["chosen"], "pick mismatch")
        selected = lengths[r["chosen"]]
        stats = data["metrics"][mode]
        verify(
            selected.mean() == stats["mean"] and (selected >= 35).sum() == stats["silver"],
            "mean or Silver",
        )
        verify(
            [lengths[p].mean() for p in r["individual"]] == stats["initializations"], "fit scores"
        )
        verify(
            np.isclose(
                stats["rmse"], np.sqrt(np.mean((lengths.mean(axis=1) - r["predictions"]) ** 2))
            ),
            "forecast error",
        )
    main = lengths[data["frozen"]["both"]["chosen"]] - lengths[data["frozen"]["additive"]["chosen"]]
    for i, p in enumerate(b["picks"]):
        verify(p["chosen"]["additive"] != p["chosen"]["both"], "agreement in follow-up")
        for j, k in enumerate(("additive", "both")):
            best = int(np.argmax(p["scores"][k]))
            verify(
                best == p["chosen"][k] and p["teams"][best] == b["rows"][i * 2 + j]["team"],
                "wrong recommendation",
            )
    extra = np.array([r["lengths"] for r in b["rows"]]).reshape(64, 2, 32)
    verify(extra.mean(axis=(0, 2)).tolist() == b["means"], "follow-up means")
    for delta, stats in [(main, data["primary"]), (extra[:, 1] - extra[:, 0], b["primary"])]:
        verify(all(stats[k] == v for k, v in spread(delta).items()), "paired summary")
        q = len(delta) // 4
        verify(np.sort(delta.mean(axis=1))[q:-q].mean() == stats["iqm"], "trimmed average")
    trios = [family(r["team"]) for r in a] + [family(t) for p in b["picks"] for t in p["teams"]]
    verify(len(set(trios)) == 512 and prior_trios().isdisjoint(trios), "repeat family")
    return set(trios)


def replay_models(folder, path, sim, tower, d):
    data, y, types, _ = design(folder, sim)
    teams = [row["team"] for row in d["rows"]]
    weights = {}
    for mode, stats in d["training"]["diagnostics"].items():
        weights[mode] = []
        for fit in stats:
            w = np.load(path / f"{mode}-{fit['seed']}.npy")
            loss, _ = data.compute(w, mode, y)
            np.testing.assert_allclose(loss, fit["loss"], rtol=1e-10)
            weights[mode].append(w)
    practice = panel(tower, "P37-forecast")
    rivals = [g["rival"] for j in range(32) for g in ladder(tower, j, prefix="P37-test")]
    # Recompute in small blocks so every probability is checked with
    # a different indexing layout from the original fit and evaluation.
    losses = {mode: [] for mode in weights}
    for offset in range(0, len(teams), 16):
        block = teams[offset : offset + 16]
        for training, opponents in [(True, practice), (False, rivals)]:
            ids = [(i, j, (j % 70) // 7) for i in range(len(block)) for j in range(len(opponents))]
            test = Design(block, opponents, types, ids, data.vec)
            for mode, ws in weights.items():
                p = np.mean([test.compute(w, mode) for w in ws], axis=0).reshape(len(block), -1, 70)
                if training:
                    np.testing.assert_allclose(
                        expected(p),
                        d["frozen"][mode]["predictions"][offset : offset + 16],
                        atol=1e-10,
                    )
                else:
                    for i, schedules in enumerate(p.clip(1e-12, 1 - 1e-12)):
                        for wins, probs in zip(
                            d["rows"][offset + i]["lengths"], schedules, strict=True
                        ):
                            losses[mode].extend(-np.log(probs[:wins]))
                            if wins < 70:
                                losses[mode].append(-np.log(1 - probs[wins]))
    for mode, values in losses.items():
        np.testing.assert_allclose(np.mean(values), d["metrics"][mode]["logLoss"], atol=1e-10)


def audit(root, folder, path, sim):
    d = json.loads((path / "results.json").read_bytes())
    trios = check_scores(d)
    verify(trios.isdisjoint(r["family"] for r in load(folder)), "training overlap")
    lock = json.loads((path / "frozen.json").read_bytes())
    b = d["disagreement"]
    verify(
        lock
        == dict(
            teams=[r["team"] for r in d["rows"]],
            frozen=d["frozen"],
            picks=b["picks"],
            groups=b["groups"],
        ),
        "freeze mismatch",
    )
    tower = Tower(root, 100)
    replay_models(folder, path, sim, tower, d)
    test = path / "test"
    rows = d["rows"] + b["rows"]
    with gzip.open(test / "panels.json.gz") as stream:
        verify(
            json.load(stream) == [ladder(tower, j, prefix="P37-test") for j in range(32)],
            "schedule mismatch",
        )
    verify(
        [r["team"] for r in rows]
        == [r["team"] for r in json.loads((test / "manifest.json").read_bytes())["rows"]],
        "manifest mismatch",
    )
    seen = set()
    games = caps = 0
    for log in test.glob("worker-*.jsonl.gz"):
        with gzip.open(log) as stream:
            for line in stream:
                i, j, played = json.loads(line)
                verify(
                    (i, j) not in seen
                    and 0 <= i < 384
                    and 0 <= j < 32
                    and rows[i]["lengths"][j] == streak(played),
                    "attempt mismatch",
                )
                games += len(played)
                caps += int(played[-1]["capped"])
                seen.add((i, j))
    verify(len(seen) == 384 * 32 and games == d["games"] and caps == d["caps"], "count mismatch")
    print(len(seen), games, caps)
    atomic(HERE / "results/p37.json", d)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "path", "sim"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    audit(args.root, args.folder, args.path, args.sim)
