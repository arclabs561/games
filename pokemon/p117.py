"""P117: compare direct ranking with frozen relaxed and uniform proposals."""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon import p101
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p101_play import Judge

ARMS = ("uniform", "direct", "relaxed")
SOURCE_HASHES = {
    "options.json": "2426e5138f18445ea673ba49b478a2d03dc5a75cf4e6b65641535d946a86b35a",
    "rows.json": "0df8dd6389ef1dd562ad7a95a6ab9c3b64f036d4f0c151c285a2ce2f5d32848b",
    "manifest.json": "5511b62817c9039a51e4abf807601361f187d7184965f66bee7c437381fe5a25",
}


def proposals(pool, previous):
    """Reuse proposal indices only; previous practice and test scores are ignored."""
    result = {a: list(previous["arms"][a]["picks"]) for a in ("uniform", "relaxed")}
    result["direct"] = list(pool["direct_ranking"][:4])
    for picks in result.values():
        if (
            len(picks) != 4
            or len(set(picks)) != 4
            or any(type(i) is not int or not 0 <= i < 24 for i in picks)
        ):
            raise ValueError("Expected four unique indices in the frozen 24-option pool")
    return result


def interval(deltas):
    values = np.asarray(deltas)
    if values.shape != (12, 5):
        raise ValueError("Expected twelve groups and five paired seed blocks")
    means = values.mean(axis=1)
    rng = np.random.default_rng(117)
    boot = means[rng.integers(12, size=(10000, 12))].mean(axis=1)
    return dict(
        mean=float(means.mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        groups=means.tolist(),
        sd=float(means.std(ddof=1)),
        mde=2.8 * float(means.std(ddof=1)) / 12**0.5,
        iqm=float(np.sort(means)[3:9].mean()),
        seed_sd=float(values.std(axis=1, ddof=1).mean()),
    )


def verify_sources(files):
    changed = [f for f, h in files.items() if digest(HERE / f) != h]
    if changed:
        raise ValueError(f"Captured runtime files changed: {changed}")
    return dict(all_match=True, captured_files=len(files))


def run(deps, source, out):
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("Use a fresh run directory")
    (out / "matches").mkdir()
    for name, expected in SOURCE_HASHES.items():
        if digest(source / name) != expected:
            raise ValueError(f"P114 frozen source differs: {name}")
    pools = json.loads((source / "options.json").read_bytes())
    previous = json.loads((source / "rows.json").read_bytes())
    source_manifest = json.loads((source / "manifest.json").read_bytes())
    verify_sources(source_manifest["files"])
    root, _, engine = verified_inputs(deps)
    if engine != source_manifest["engine"]:
        raise ValueError("Simulator differs from the P114 legality/evaluation engine")
    files = {f: digest(HERE / f) for f in (*p101.SCRIPTS, "p117.py")}
    manifest = dict(
        revision=revision(HERE),
        files=files,
        engine=engine,
        plan_sha256=digest(HERE.parent / "experiments/plans/P117.md"),
        source_hashes=SOURCE_HASHES,
        workers=6,
        dollars=0,
        started=start,
        stop="Create STOP in this run directory.",
    )
    atomic(out / "manifest.json", manifest)
    try:
        tower = Streak(root)
        prior = [m for spot in schedule(tower, "P117-prior", 70, True) for m in spot["rival"]]
        frozen = []
        for old in previous:
            pool = pools[old["group"]]
            frozen.append(dict(group=old["group"], seed=old["seed"], picks=proposals(pool, old)))
        atomic(out / "proposals.json", frozen)
        with ExitStack() as stack:
            judges = [Judge(deps, prior) for _ in range(6)]
            for judge in judges:
                stack.callback(judge.close)
            executor = stack.enter_context(ThreadPoolExecutor(6))
            guard = Guard([j.process for j in judges], out, 1200 - (time.time() - start))
            stack.callback(guard.close)
            matches = p101.Matches(
                out / "matches", guard, judges, executor, p101.fingerprint([files, engine])
            )
            rows = []
            for block in frozen:
                group, seed = block["group"], block["seed"]
                tag = f"P117-{group}-{seed}"
                panels = [
                    schedule(tower, tag + suffix, 70, True)
                    for suffix in ("-practice", "-heldout-0", "-heldout-1")
                ]
                atomic(out / f"schedules-{group}-{seed}.json", panels)
                row: dict = dict(group=group, seed=seed, arms={})
                teams = {
                    a: [pools[group]["options"][i]["team"] for i in block["picks"][a]] for a in ARMS
                }
                work = [(t, panels[0], "p70") for a in ARMS for t in teams[a]]
                practice = [p101.streak(v) for v in matches.batch(work)]
                winners = {}
                for j, arm in enumerate(ARMS):
                    values = practice[j * 4 : (j + 1) * 4]
                    winner = random.Random(tag + "-tie").choice(
                        [i for i, v in enumerate(values) if v == max(values)]
                    )
                    winners[arm] = winner
                    row["arms"][arm] = dict(
                        picks=block["picks"][arm],
                        practice=values,
                        winner=block["picks"][arm][winner],
                        kind=pools[group]["options"][block["picks"][arm][winner]]["kind"],
                    )
                work = [(teams[a][winners[a]], panel, "p70") for a in ARMS for panel in panels[1:]]
                scores = [p101.streak(v) for v in matches.batch(work)]
                for j, arm in enumerate(ARMS):
                    row["arms"][arm]["test"] = scores[2 * j : 2 * j + 2]
                rows.append(row)
                atomic(
                    out / "status.json",
                    dict(
                        completed=len(rows),
                        requested=matches.requested,
                        unique=len(matches.jobs),
                        seconds=time.time() - start,
                    ),
                )
                atomic(out / "rows.json", rows)
            verification = verify_sources(files)
            raw = dict(
                **manifest,
                rows=rows,
                source_verification=verification,
                requested=matches.requested,
                unique=len(matches.jobs),
                wall=time.time() - start,
            )
            atomic(out / "raw.json", raw)
            result = report(raw)
            atomic(HERE / "results/p117.json", result)
            (HERE / "results/p117.md").write_text(markdown(result))
            return result
    except (ValueError, RuntimeError, OSError, InterruptedError) as error:
        atomic(out / "failure.json", dict(error=str(error), seconds=time.time() - start))
        raise


def report(raw):
    rows = raw["rows"]
    if len(rows) != 60 or {(r["group"], r["seed"]) for r in rows} != {
        (g, s) for g in range(12) for s in range(5)
    }:
        raise ValueError("Incomplete paired groups")

    def contrast(a, b):
        deltas = [[0.0] * 5 for _ in range(12)]
        for row in rows:
            deltas[row["group"]][row["seed"]] = float(
                np.mean(row["arms"][a]["test"]) - np.mean(row["arms"][b]["test"])
            )
        return interval(deltas)

    return dict(
        plan="P117",
        status="exploratory fresh-panel comparison on reused P114 groups",
        arms={a: dict(mean=float(np.mean([r["arms"][a]["test"] for r in rows]))) for a in ARMS},
        primary=contrast("relaxed", "direct"),
        secondary={
            "direct_minus_uniform": contrast("direct", "uniform"),
            "relaxed_minus_uniform": contrast("relaxed", "uniform"),
        },
        groups=12,
        proposal_seeds=5,
        requested=raw["requested"],
        unique=raw["unique"],
        wall=raw["wall"],
        dollars=0,
        workers=6,
        revision=raw["revision"],
        files=raw["files"],
        engine=raw["engine"],
        plan_sha256=raw["plan_sha256"],
        source_hashes=raw["source_hashes"],
        source_verification=raw["source_verification"],
        eligibility="Same 288 P114 validated single-edit options: eight move/item/species edits per group; frozen joint teaching-resource and simulator checks.",
        reuse="P114 pools and proposals reused after seeing its pilot; historical P101 model unchanged. Only P117 evaluation panels are new.",
        rows=rows,
    )


def markdown(r):
    p = r["primary"]
    text = f"""# Does relaxation beat direct utility ranking?

Relaxed minus direct held-out wins: {p["mean"]:+.2f}, 95% paired-group bootstrap
interval [{p["interval"][0]:+.2f}, {p["interval"][1]:+.2f}]. This exploratory follow-up
isolates the proposer while keeping the legal pool and fitted surrogate fixed.

| Arm | Held-out mean wins |
|---|---:|
"""
    for a in ARMS:
        text += f"| {a.title()} | {r['arms'][a]['mean']:.2f} |\n"
    text += "\nSecondary descriptive differences, without additional significance claims:\n"
    for name, c in r["secondary"].items():
        text += f"- {name.replace('_', ' ')}: {c['mean']:+.2f} [{c['interval'][0]:+.2f}, {c['interval'][1]:+.2f}].\n"
    text += f"""
Twelve groups with five paired proposal-seed blocks, four fresh practice streaks
per arm (one for each candidate), then two new held-out streaks per selected team.
The direct arm always uses the frozen four highest surrogate estimates. Uniform
and relaxed reuse their P114 candidate indices. Every arm receives new shared
P117 opponents and luck. Group means are the twelve bootstrap units; the five
nested seeds are not treated as independent groups. MDE {p["mde"]:.2f} wins,
group SD {p["sd"]:.2f}; no equivalence claim is made.

{r["requested"]} requested streaks; {r["unique"]} unique; {r["wall"]:.1f} seconds,
six CPU workers, $0. Captured runtime source hashes matched at completion.

P114 groups were reused after seeing its positive result, and the fixed ridge
model still uses historical P101 practice records. This is exploratory despite
fresh evaluation schedules. The result concerns single legal edits in these
pools, not differentiable full-team optimization or gradients through Showdown.
Eligibility remains P114's joint teaching-resource and simulator validation.

[Plan](../../experiments/plans/P117.md), [paired rows and counts](p117.json),
[P114](p114.md). Categorical relaxation: [Jang, Gu and Poole](https://arxiv.org/abs/1611.01144).
"""
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.deps, args.source, args.out)
