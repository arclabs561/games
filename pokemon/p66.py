"""Team score variation under common opponents, measured again on a fresh panel."""

import argparse
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p46 import trio
from pokemon.p49 import lineup
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.scale_audit import verify
from pokemon.teams_showdown import seed
from pokemon.universal_net import REWARD

MODES = ("guided", "neural", "revised")
FILES = [
    "p66.py",
    "p66.js",
    "p46.js",
    "p46.py",
    "p64.js",
    "generation_policy_v2.js",
    "p61_worker.js",
    "universal_obs.js",
    "universal_worker.js",
    "results/p58-player.json",
    "results/p61.json",
]


def draw(proc, label, count, phase, seen):
    bank = ask(proc, dict(pool=True, gen=3, seed=label, phase=phase))
    rng = random.Random(f"P66-draw-{label}")
    result = []
    for _ in range(10000):
        team = lineup(bank, trio(rng, bank))
        key = tuple(m["species"] for m in team)
        if key in seen:
            continue
        seen.add(key)
        result.append(team)
        if len(result) == count:
            return result
    raise ValueError("Insufficient unique trios")


def scores(s):
    verify(
        isinstance(s, str) and len(s) == 64 and set(s) <= REWARD.keys(), "Invalid paired outcomes"
    )
    return np.array([REWARD[c] for c in s]).reshape(32, 2).mean(axis=1)


def groups(a):
    return np.argsort(a, kind="stable").reshape(3, 80)


def ranks(a):
    return np.array([(a < x).sum() + ((a == x).sum() + 1) / 2 for x in a])


def describe(a, b):
    x, y = a.mean(axis=1), b.mean(axis=1)
    tier = groups(x)
    retest = groups(y)
    difference = b[tier[2]].mean(axis=0) - b[tier[0]].mean(axis=0)
    bootstrap = np.random.default_rng(66).integers(32, size=(10000, 32))
    interval = np.quantile(difference[bootstrap].mean(axis=1), [0.025, 0.975]).tolist()
    signs = np.random.default_rng(660).choice([-1, 1], size=(49999, 32))
    p = (1 + int((abs(signs @ difference) >= abs(difference.sum())).sum())) / 50000
    null = np.random.default_rng(661).permuted(np.tile(y, (9999, 1)), axis=1)
    shuffled = null[:, tier[2]].mean(axis=1) - null[:, tier[0]].mean(axis=1)
    return dict(
        groups=tier.tolist(),
        rank=x.tolist(),
        test=y.tolist(),
        means=[[float(x[g].mean()), float(y[g].mean())] for g in tier],
        sd=[float(x.std()), float(y.std())],
        spearman=float(np.corrcoef(ranks(x), ranks(y))[0, 1]) if np.ptp(x) and np.ptp(y) else None,
        moved=[[len(set(g) & set(h)) for h in retest] for g in tier],
        gap=float(difference.mean()),
        middle=float(np.sort(difference)[8:24].mean()),
        interval=interval,
        p=p,
        shuffled=np.quantile(shuffled, [0.025, 0.975]).tolist(),
    )


def summarize(rows):
    verify([r["i"] for r in rows] == list(range(240)), "Missing team")
    verify(
        len({tuple(m["species"] for m in r["team"]) for r in rows}) == 240, "Duplicate species trio"
    )
    counts = Counter()
    summary = {}
    for mode in MODES:
        arrays = []
        for key in ("rank", "test"):
            texts = [r["scores"][mode][key] for r in rows]
            arrays.append(np.array([scores(s) for s in texts]))
            counts.update("".join(texts))
        summary[mode] = describe(*arrays)
    verify(sum(counts.values()) == 92160, "Battle budget")
    return dict(modes=summary, counts=dict(counts))


def run(deps, out):
    start = time.monotonic()
    out.mkdir()
    try:
        _, sim, compiled = verified_inputs(deps)
        hashes = {f: digest(HERE / f) for f in FILES}
        manifest = dict(revision=revision(HERE), compiled=compiled, files=hashes)
        atomic(out / "manifest.json", manifest)
        with ExitStack() as stack:

            def node(worker):
                return stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / worker), str(sim)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )

            gen = node("universal_worker.js")
            workers = [node("p66.js") for _ in range(8)]
            pool = stack.enter_context(ThreadPoolExecutor(8))
            guard = Guard([gen, *workers], out, max(1, 420 - (time.monotonic() - start)))
            stack.callback(guard.close)
            seen = set()
            teams = [team for j in range(8) for team in draw(gen, 64000 + j, 30, 1, seen)]
            rows: list[dict] = [
                dict(i=i, bank=i // 30, team=t, scores={k: {} for k in MODES})
                for i, t in enumerate(teams)
            ]
            panels = {}
            for key, base in (("rank", 64100), ("test", 64200)):
                atomic(out / "status.json", dict(phase=key))
                opponents = [draw(gen, base + j, 1, 2, seen)[0] for j in range(32)]
                panels[key] = opponents
                labels = [seed(f"P66-{key}-{j}") for j in range(32)]

                def lane(k, key=key, opponents=opponents, labels=labels):
                    for i in range(k, 240, 8):
                        guard.check()
                        result = ask(
                            workers[k], dict(team=teams[i], rivals=opponents, seeds=labels)
                        )
                        for mode in MODES:
                            scores(result[mode])
                            rows[i]["scores"][mode][key] = result[mode]

                list(pool.map(lane, range(8)))
                guard.check()
                atomic(out / f"{key}.json", dict(rows=rows, opponents=opponents))
                if key == "rank":
                    frozen = {
                        m: groups(
                            np.array([scores(r["scores"][m]["rank"]).mean() for r in rows])
                        ).tolist()
                        for m in MODES
                    }
                    atomic(out / "groups.json", frozen)
        summary = summarize(rows)
        verify(
            read(out / "groups.json") == {m: summary["modes"][m]["groups"] for m in MODES},
            "Group drift",
        )
        verify(all(digest(HERE / f) == v for f, v in hashes.items()), "Source drift")
        atomic(
            out / "p66.json",
            dict(
                **manifest,
                rows=rows,
                panels=panels,
                summary=summary,
                seconds=time.monotonic() - start,
            ),
        )
        atomic(out / "status.json", dict(phase="complete"))
    except BaseException as e:
        atomic(out / "status.json", dict(phase="failed", reason=str(e)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.deps, args.out)
