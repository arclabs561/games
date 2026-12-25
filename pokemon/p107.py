"""Matched whole-member mating on recorded P101 donor pairs."""

import argparse
import json
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon import p101, p105
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p69_analysis import identity
from pokemon.p69_pool import Pool
from pokemon.p76_analysis import contributions
from pokemon.p98 import restrict_routes
from pokemon.p101_play import Judge
from pokemon.p101_selection import rank

ARMS = ("positional", "expanded")


def choose(options, parent, tag):
    """Uniform over unique feasible genomes; identical pools share the choice."""
    ordered = sorted(options, key=lambda c: identity(c["team"]))
    return random.Random(tag).choice(ordered)["team"] if ordered else parent["team"]


def summarize(rows):
    groups = []
    for run in range(1, 9):
        pairs = [r for r in rows if r["run"] == run]
        if len(pairs) != 33:
            raise ValueError("Expected 33 donor-pair blocks per original run")
        groups.append(
            float(
                np.mean(
                    [
                        np.mean(r["expanded"]["test"]) - np.mean(r["positional"]["test"])
                        for r in pairs
                    ]
                )
            )
        )
    values = np.asarray(groups)
    rng = np.random.default_rng(107)
    boot = values[rng.integers(8, size=(10000, 8))].mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975]).tolist()
    return dict(
        mean=float(values.mean()),
        interval=ci,
        runs=groups,
        sd=float(values.std(ddof=1)),
        mde=2.8 * float(values.std(ddof=1)) / 8**0.5,
        run_range=[float(values.min()), float(values.max())],
        iqm=float(np.sort(values)[2:6].mean()),
        advance=bool(values.mean() > 1 and ci[0] > 0),
    )


def report(raw):
    rows = raw["rows"]
    primary = summarize(rows)
    means = {a: float(np.mean([r[a]["test"] for r in rows])) for a in ARMS}
    counts = {
        a: dict(
            empty=sum(r[a]["pool"] == 0 for r in rows),
            child_selected=sum(r[a]["winner"] == 2 for r in rows),
            real_child_selected=sum(r[a]["winner"] == 2 and r[a]["pool"] > 0 for r in rows),
            available=sum(r[a]["pool"] > 0 for r in rows),
            pool_total=sum(r[a]["pool"] for r in rows),
        )
        for a in ARMS
    }
    tie_sensitivity = {}
    for arm in ARMS:
        empty = [r for r in rows if r[arm]["pool"] == 0]
        tied = [r for r in empty if sum(r[arm]["practice"]["0"]) == sum(r[arm]["practice"]["1"])]
        changed = sum(
            rank([0, 1], r[arm]["practice"], f"P107-{r['run']}-{r['entry']}-tie")[0]
            != (0 if r[arm]["winner"] == 2 else r[arm]["winner"])
            for r in empty
        )
        tie_sensitivity[arm] = dict(
            empty=len(empty), tied=len(tied), changed_selected_genome=changed
        )
    result = dict(
        tie_sensitivity=tie_sensitivity,
        plan="P107",
        status="complete",
        primary=primary,
        arms=means,
        counts=counts,
        rows=rows,
        groups=8,
        pairs=len(rows),
        tests=4,
        requested=raw["requested"],
        unique=raw["unique"],
        wall=raw["wall"],
        dollars=0,
        revision=raw["revision"],
        files=raw["files"],
        engine=raw["engine"],
        shared_winners=raw["shared_winners"],
        invalid=raw["invalid"],
    )
    atomic(HERE / "results/p107.json", result)
    lo, hi = primary["interval"]
    text = f"""# P107: expanded mating and held-out streaks

Expanded whole-member mating changed selected champions' mean streak by
{primary["mean"]:.2f} wins (95% original-run cluster bootstrap {lo:.2f} to {hi:.2f}).
Positional: {means["positional"]:.2f}; expanded: {means["expanded"]:.2f}.
The preregistered advancement gate {"passed" if primary["advance"] else "did not pass"}.

All 264 historical donor-pair occurrences were tested, grouped into their eight
original P101 runs. Each arm screened both donors and one uniform feasible
child on two common practice streaks, then played four fresh held-out streaks.
This measures a single mating-and-selection step on selected historical donors,
not an independent new search. P70 was the only battle player.

| Arm | Pairs with child | Empty fallback | Real child selected | Sum of feasible pool sizes |
| --- | ---: | ---: | ---: | ---: |
"""
    for a, c in counts.items():
        text += f"| {a} | {c['available']} | {c['empty']} | {c['real_child_selected']} | {c['pool_total']} |\n"
    text += f"""
All proposed nonfallback children retained distinguishable contributions from
both parents and passed resource and simulator checks. Invalid proposals after
resource checks: {raw["invalid"]}. Shared selected genomes: {raw["shared_winners"]}/264.
Cluster SD: {primary["sd"]:.2f}; descriptive achieved MDE: {primary["mde"]:.2f} wins.
Middle-four interquartile mean: {primary["iqm"]:.2f}; group range: {primary["run_range"]}.
No equivalence claim is supported by a nonsignificant difference.

Requested attempts: {raw["requested"]}; unique executions: {raw["unique"]}.
Runtime: {raw["wall"]:.1f} seconds, six workers, $0. Empty pools use donor one;
identical pools share the same random choice and all ties use a common rule.
Fallback duplicates donor one in the three-way tie shuffle, giving donor one
two positions when donors tie. Stored-score deduplicated selection sensitivity:
{tie_sensitivity}. This diagnostic changes only the tie candidates; alternative
held-out outcomes were not simulated. It is not an alternative effect estimate.
See [plan](../../experiments/plans/P107.md) and [per-pair data](p107.json).
"""
    (HERE / "results/p107.md").write_text(text)


def run(deps, out):
    started = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.json").exists():
        raise ValueError("Expected a fresh output directory")
    (out / "matches").mkdir()
    root, sim, engine = verified_inputs(deps)
    files = {
        f: digest(HERE / f) for f in (*p101.SCRIPTS, "p105.py", "p107.py", "results/p101.json")
    }
    manifest = dict(
        revision=revision(HERE),
        files=files,
        engine=engine,
        started=started,
        plan_sha256=digest(HERE.parent / "experiments/plans/P107.md"),
    )
    atomic(out / "manifest.json", manifest)

    def status(stage):
        atomic(out / "status.json", dict(stage=stage, seconds=time.time() - started))

    try:
        data = json.loads((HERE / "results/p101.json").read_text())
        original = [r for r in data["rows"] if r["arm"] == "refined"]
        tower = Streak(root)
        prior = [m for game in schedule(tower, "P107-prior", 70, True) for m in game["rival"]]
        with ExitStack() as stack:
            validator = stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "p18_validate.js"), str(sim)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            judges = [Judge(deps, prior) for _ in range(6)]
            for judge in judges:
                stack.callback(judge.close)
            executor = stack.enter_context(ThreadPoolExecutor(6))
            guard = Guard(
                [validator, *[j.process for j in judges]], out, 1200 - (time.time() - started)
            )
            stack.callback(guard.close)
            matches = p101.Matches(
                out / "matches", guard, judges, executor, p101.fingerprint([files, engine])
            )
            names = {m["species"] for r in original for b in r["entries"] for m in b["team"]}
            pool = Pool(root, names)
            restrict_routes(pool)
            checked = {}

            def compatible(team):
                if not pool.valid(team):
                    return False
                key = identity(team)
                if key not in checked:
                    verdict = ask(validator, dict(teams=[team], level=50))
                    if len(verdict) != 1 or type(verdict[0]) is not bool:
                        raise ValueError("Invalid simulator legality response")
                    checked[key] = verdict[0]
                return checked[key]

            pairs: list[dict] = []
            for row in original:
                status(f"enumerating-{row['run']}")
                for entry, c in enumerate(row["entries"]):
                    if len(c["parents"]) != 2:
                        continue
                    a, b = [row["entries"][i] for i in c["parents"]]
                    if not compatible(a["team"]) or not compatible(b["team"]):
                        raise ValueError("Illegal recorded parent")
                    tag = f"P107-{row['run']}-{entry}"
                    record: dict = dict(run=row["run"], entry=entry, parents=c["parents"], tag=tag)
                    for arm, expanded in zip(ARMS, (False, True), strict=True):
                        options = p105.children(a, b, compatible, expanded=expanded)
                        assert all(contributions(v, [a, b]) == [0, 1] for v in options)
                        child = choose(options, a, tag + "-draw")
                        record[arm] = dict(pool=len(options), teams=[a["team"], b["team"], child])
                    pairs.append(record)
            assert len(pairs) == 264 and Counter(p["run"] for p in pairs) == dict.fromkeys(
                range(1, 9), 33
            )
            atomic(out / "candidates.json", pairs)
            status("practice")
            panels = {
                p["tag"]: [schedule(tower, p["tag"] + f"-practice-{j}", 70, True) for j in range(2)]
                for p in pairs
            }
            work = [
                (team, panel, "p70")
                for p in pairs
                for a in ARMS
                for team in p[a]["teams"]
                for panel in panels[p["tag"]]
            ]
            scores = iter(map(p101.streak, matches.batch(work)))
            for p in pairs:
                for arm in ARMS:
                    s = {str(i): [next(scores), next(scores)] for i in range(3)}
                    p[arm]["practice"] = s
                    p[arm]["winner"] = rank([0, 1, 2], s, p["tag"] + "-tie")[0]
            assert next(scores, None) is None
            atomic(out / "frozen.json", pairs)
            status("held-out")
            tests = {
                p["tag"]: [schedule(tower, p["tag"] + f"-heldout-{j}", 70, True) for j in range(4)]
                for p in pairs
            }
            atomic(out / "schedules.json", dict(practice=panels, test=tests))
            work = [
                (p[a]["teams"][p[a]["winner"]], panel, "p70")
                for p in pairs
                for a in ARMS
                for panel in tests[p["tag"]]
            ]
            values = iter(map(p101.streak, matches.batch(work)))
            rows = []
            for p in pairs:
                row = {k: p[k] for k in ("run", "entry", "parents")}
                for a in ARMS:
                    row[a] = {k: p[a][k] for k in ("pool", "practice", "winner")}
                    row[a]["test"] = [next(values) for _ in range(4)]
                rows.append(row)
            assert next(values, None) is None
            assert matches.requested == 5280
            assert all(digest(HERE / f) == h for f, h in files.items())
            shared = sum(
                identity(p["positional"]["teams"][p["positional"]["winner"]])
                == identity(p["expanded"]["teams"][p["expanded"]["winner"]])
                for p in pairs
            )
            raw = dict(
                **manifest,
                rows=rows,
                requested=matches.requested,
                unique=len(matches.jobs),
                wall=time.time() - started,
                shared_winners=shared,
                invalid=sum(not x for x in checked.values()),
            )
            atomic(out / "raw.json", raw)
            report(raw)
            status("complete")
    except BaseException:
        status("interrupted")
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.deps, args.out)
