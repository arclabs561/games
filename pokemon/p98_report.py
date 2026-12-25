"""Audit the frozen P98 trial, then produce the public score table and gene counts."""

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from math import comb, perm
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.ev_neighbors import next_stats
from pokemon.overnight import HERE, atomic
from pokemon.p55 import digest
from pokemon.p69_analysis import identity, lengths, verify_team
from pokemon.p71_builds import friendship
from pokemon.p98 import ARMS, ATTEMPTS, BUDGET, ROUNDS, RUNS, WIDTH, choose
from pokemon.scale_audit import verify
from pokemon.stat_goals import STATS, stat_value

RESULTS = HERE / "results"
SIZE = WIDTH + (ROUNDS - 1) * (WIDTH - 1)


def spaces(n):
    # Stars and bars with one slack variable. Two overflowing stats cannot fit.
    return dict(
        ordered_lineups=perm(n, 3),
        iv_vectors=32**6,
        ev_vectors=comb(510 + 6, 6) - 6 * comb(510 - 256 + 6, 6),
        effective_ev_vectors=comb(127 + 6, 6) - 6 * comb(127 - 64 + 6, 6),
    )


def stats(mon, details, evs):
    base = details[mon["species"]]["base"]
    return {s: stat_value(s, base[s], mon["ivs"][s], evs[s], 50, mon["nature"]) for s in STATS}


def audit(row, details):
    builds = row["candidates"]
    verify(
        len(builds) == len({identity(b["team"]) for b in builds}) == SIZE,
        "Duplicate or missing setup",
    )
    for b in builds:
        verify_team(b["team"], b["stats"])
        verify(b["program"] is None, "Player changed")
        for m, v in zip(b["team"], b["stats"], strict=True):
            verify(
                m["happiness"] == friendship(m["moves"]) and min(m["ivs"].values()) < 31,
                "Specimen or friendship",
            )
            verify(v == stats(m, details, m["evs"]), "Stat mismatch")
    rounds = row["rounds"]
    verify(len(rounds) == ROUNDS, "Round count")
    for g, record in enumerate([*rounds, row["selection"]]):
        label = f"round-{g}" if g < ROUNDS else "select"
        if not g:
            ids = list(range(WIDTH))
        elif g == ROUNDS:
            ids = [p["winner"] for p in rounds]
        else:
            start = 1 + g * (WIDTH - 1)
            ids = [rounds[g - 1]["winner"], *range(start, start + WIDTH - 1)]
            if row["arm"] != "random":
                for i in ids[1:]:
                    b = builds[i]
                    eligible = set(rounds[g - 1]["ids"])
                    verify(len(b["parents"]) == 2, "Parent count")
                    for drawn, parent in zip(b["draws"], b["parents"], strict=True):
                        scores = rounds[g - 1]["scores"]
                        verify(
                            len(drawn) == len(set(drawn)) == 3 and set(drawn) <= eligible,
                            "Parent draw",
                        )
                        verify(
                            parent in drawn
                            and sum(scores[str(parent)]) == max(sum(scores[str(k)]) for k in drawn),
                            "Selection",
                        )
                        eligible.remove(parent)
        verify(record["ids"] == ids and set(record["scores"]) == set(map(str, ids)), "Entrants")
        for v in record["scores"].values():
            lengths(v, 2 if g < ROUNDS else 6)
        rng = random.Random(f"P98-{row['run']}-{label}-tie")
        verify(
            choose(list(dict.fromkeys(ids)), record["scores"], rng) == record["winner"],
            "Selection tie",
        )


def coverage(populations, details):
    builds = [b for pool in populations for b in pool]
    mons = [m for b in builds for m in b["team"]]

    fields = ("ivs", "evs", "nature", "ability", "moves", "item", "gender")
    observed = defaultdict(lambda: defaultdict(set))
    for m in mons:
        seen = observed[m["species"]]
        seen["setups"].add(identity([m]))
        for k in fields:
            if k in ("ivs", "evs"):
                key = tuple(m[k][s] for s in STATS)
            else:
                key = tuple(sorted(m[k])) if k == "moves" else m[k]
            seen[k].add(key)
    per_species = {n: {k: len(v) for k, v in traits.items()} for n, traits in observed.items()}

    ops = Counter(b["op"] for b in builds)
    training = []
    local = []
    for pool in populations:
        for b in pool:
            if b["op"] not in ("ev_local", "training"):
                continue
            slot = b["slot"]
            src = b["inherited"][slot][3]
            member = slot if not src else b["second_slots"][slot]
            old = pool[b["parents"][src]]["team"][member]
            mon = b["team"][slot]
            verify(old["species"] == mon["species"], "Training source")
            # Keep the post-crossover nature and IVs. Only undo the EV edit.
            training.append(stats(mon, details, old["evs"]) != b["stats"][slot])
            if b["op"] == "ev_local":
                local.append(training[-1])
    return dict(
        entries=len(builds),
        distinct=len({identity(b["team"]) for b in builds}),
        ordered=len({tuple(m["species"] for m in b["team"]) for b in builds}),
        species=len({m["species"] for m in mons}),
        operations=dict(ops),
        appearances=dict(Counter(m["species"] for m in mons)),
        species_trait={k: sum(s[k] for s in per_species.values()) for k in fields},
        per_species=per_species,
        local_edits=len(local),
        local_stat_changes=sum(local),
        training_edits=len(training),
        changed_stats=sum(training),
    )


def contrast(table):
    delta = np.asarray(table, dtype=float)
    verify(delta.shape == (RUNS, ATTEMPTS), "Unpaired matrix")
    rng = np.random.default_rng(98)
    i = rng.integers(0, RUNS, (10000, RUNS))
    j = rng.integers(0, ATTEMPTS, (10000, ATTEMPTS))
    boot = delta[i[:, :, None], j[:, None, :]].mean(axis=(1, 2))
    lo, hi = np.quantile(boot, [0.025, 0.975]).tolist()
    runs = delta.mean(axis=1)
    return dict(
        mean=float(delta.mean()),
        interval=[lo, hi],
        positive=int((runs > 0).sum()),
        negative=int((runs < 0).sum()),
        middle=float(np.sort(runs)[RUNS // 4 : 3 * RUNS // 4].mean()),
        sd=float(runs.std(ddof=1)),
        advance=bool(delta.mean() > 1 and lo > 0),
    )


def check_schedules(folder, root):
    """Reconstruct all lists from the registered labels without resimulating any battle."""
    tower = Streak(root)
    hashes = {}
    phases = [(f"round-{g}", 2) for g in range(ROUNDS)] + [("select", 6)]
    jobs = [(f"P98-{i}-{label}", n) for i in range(1, RUNS + 1) for label, n in phases]
    for tag, n in [*jobs, ("P98-test", ATTEMPTS)]:
        path = folder / f"{tag}.json"
        panels = [schedule(tower, f"{tag}-{j}", 70, True) for j in range(n)]
        verify(json.loads(path.read_bytes()) == panels, f"Trainer schedule mismatch {tag}")
        hashes[tag] = digest(path)
    return hashes


def accounting(groups, tests, counts):
    """Independently reconstruct per-stage exact input reuse and games played."""
    stages = [*(f"round-{g}" for g in range(ROUNDS)), "select", "test"]
    verify(set(counts) == set(stages), "Missing or extra stages")
    for g, stage in enumerate(stages):
        actual = Counter()
        for group, held in zip(groups, tests, strict=True):
            entries = []
            if stage == "test":
                batch = group[0]["candidates"][:WIDTH] + [
                    r["candidates"][r["selection"]["winner"]] for r in group
                ]
                entries.extend(zip(batch, held, strict=True))
            else:
                for r in group:
                    p = r["selection"] if stage == "select" else r["rounds"][g]
                    entries.extend((r["candidates"][i], p["scores"][str(i)]) for i in p["ids"])
            used = {}
            for b, v in entries:
                key = json.dumps([b["team"], b["program"]], separators=(",", ":"))
                actual["requested"] += len(v)
                if key in used:
                    verify(used[key] == v, "Conflicting cached scores")
                    continue
                used[key] = v
                actual["starts"] += len(v)
                actual["games"] += sum(min(x + 1, 70) for x in v)
        verify(
            all(counts[stage][k] == actual[k] for k in ("requested", "games", "starts")),
            f"Accounting mismatch {stage}",
        )


def report(folder, root):
    def read(name):
        return json.loads((folder / name).read_bytes())

    raw = read("raw.json")
    manifest = read("manifest.json")
    verify(
        all(raw[k] == manifest[k] for k in ("revision", "files", "workers", "compiled")),
        "Manifest mismatch",
    )
    verify(
        all(digest(HERE / k) == v for k, v in manifest["files"].items()),
        "Use the recorded simulator revision",
    )
    verify(
        raw["compiled"] == json.loads((RESULTS / "p67.json").read_bytes())["engine"],
        "Engine mismatch",
    )
    verify(
        read("status.json")["stage"] == "complete" and raw["seconds"] <= 1200, "Incomplete or late"
    )
    verify(
        raw["frozen"] == digest(folder / "frozen.json")
        and raw["panel"] == digest(folder / "P98-test.json"),
        "Changed files",
    )
    panel = read("P98-test.json")
    verify(len(panel) == ATTEMPTS and all(len(p) == 70 for p in panel), "Test panel")
    groups = read("frozen.json")
    verify(len(groups) == RUNS, "Run count")
    schedules = check_schedules(folder, root)
    details = json.loads((RESULTS / "width.json").read_bytes())["details"]
    rows: list[dict] = []
    for i, (group, tests) in enumerate(zip(groups, raw["tests"], strict=True), 1):
        verify(
            [r["arm"] for r in group] == list(ARMS) and all(r["run"] == i for r in group),
            "Pair order",
        )
        base = group[0]["candidates"][:WIDTH]
        picks = [("start", j, b) for j, b in enumerate(base)]
        for r in group:
            verify(r["candidates"][:WIDTH] == base, "Different starters")
            audit(r, details)
            j = r["selection"]["winner"]
            picks.append((r["arm"], j, r["candidates"][j]))
        cache = {}
        for (arm, j, b), v in zip(picks, tests, strict=True):
            lengths(v, ATTEMPTS)
            key = json.dumps(b["team"], sort_keys=True)
            verify(cache.setdefault(key, v) == v, "Identical test entry scored differently")
            rows.append(
                dict(
                    run=i,
                    arm=arm,
                    id=j + 1,
                    origin=b["origin"],
                    team=b["team"],
                    stats=b["stats"],
                    training=[next_stats(m, details[m["species"]]["base"]) for m in b["team"]],
                    test=v,
                    mean=mean(v),
                )
            )
    accounting(groups, raw["tests"], raw["counts"])
    totals = {
        k: sum(c[k] for c in raw["counts"].values())
        for k in ("games", "caps", "requested", "starts")
    }
    verify(totals["requested"] == BUDGET and totals["games"] <= 70 * BUDGET, "Budget")
    summary = {}
    for arm in ("start", *ARMS):
        sample = [r for r in rows if r["arm"] == arm]
        scores = [mean(r["mean"] for r in sample if r["run"] == i) for i in range(1, RUNS + 1)]
        summary[arm] = dict(
            mean=mean(scores), sd=stdev(scores), origins=dict(Counter(r["origin"] for r in sample))
        )
    summary["gap"] = contrast(
        [[a - b for a, b in zip(test[-1], test[-2], strict=True)] for test in raw["tests"]]
    )
    summary["vs_draws"] = {
        key: contrast([[a - b for a, b in zip(t[j], t[-3], strict=True)] for t in raw["tests"]])
        for key, j in (("mixed", -1), ("standard", -2))
    }
    spans = {
        arm: coverage([group[i]["candidates"] for group in groups], details)
        for i, arm in enumerate(ARMS)
    }
    return dict(
        revision=raw["revision"],
        runs=RUNS,
        width=WIDTH,
        attempts=ATTEMPTS,
        rounds=ROUNDS,
        panel=raw["panel"],
        schedules=schedules,
        frozen=raw["frozen"],
        totals=totals,
        summary=summary,
        coverage=spans,
        spaces=spaces(len(details)),
        rows=rows,
    )


def article(data):
    s = data["summary"]
    t = data["totals"]
    d = s["gap"]
    lo, hi = d["interval"]
    verdict = (
        "Adopt the varied edits for this budget."
        if d["advance"]
        else "Keep the standard method for this budget."
    )
    rows = []
    for arm, label in (
        ("start", "Every starting team"),
        ("random", "Choose from fresh draws"),
        ("standard", "Combine and edit"),
        ("mixed", "Varied edits"),
    ):
        a = [r for r in data["rows"] if r["arm"] == arm]
        rows.append(f"| {label} | {len(a)} | {s[arm]['mean']:.2f} | {s[arm]['sd']:.2f} |")
    m = data["coverage"]["mixed"]
    a = data["coverage"]["standard"]
    initial = s["start"]["origins"]
    trained = [p for r in data["rows"] if r["arm"] == "mixed" for p in r["training"]]
    improvable = sum(bool(p["choices"]) for p in trained)
    origins = {
        k: mean(r["mean"] for r in data["rows"] if r["arm"] == "start" and r["origin"] == k)
        for k in ("draw", "preset")
    }
    draws = s["vs_draws"]["mixed"]
    space = data["spaces"]
    return f"""# How much can we improve a starting trio?

The [P98 plan](../../experiments/plans/P98.md) gave each of three methods
the same 16 starting trios in each of 24 runs. Each tried 61 setups.
All 384 starting teams and the 72 selected finalists then faced the same
16 new Tower lists. The fixed P70 player controlled each trio at level 50.
Each score counts consecutive wins up to 70. A loss, draw or timeout ends an attempt.

| Teams on the fresh test | Entries | Mean streak | SD of run means |
|---|---:|---:|---:|
{chr(10).join(rows)}

The first row includes every starting team. Each other row includes one winner per run.
Fresh draws measures the benefit of choosing among independent candidates.
Combine and edit uses P76 crossover with a required change. The varied method
also allows pure combinations, changes to one team alone, fresh replacements,
whole movesets and small training shifts.

The primary difference, varied minus standard, was **{d["mean"]:+.2f} wins**
per attempt. Its 95% interval was {lo:+.2f} to {hi:+.2f} on first use of these lists.
Varied edits led in {d["positive"]} runs and trailed in {d["negative"]}. The middle half
of run differences averaged {d["middle"]:+.2f} wins. The paired SD was {d["sd"]:.2f}.
{verdict} Adoption requires a gain above one win with the lower bound above zero.
The planned detectable gain was roughly 2.15 wins, so smaller effects can go unresolved.
We resampled runs and lists separately 10,000 times with seed 98 and kept methods paired.
This exploratory test compares the full procedures. It cannot isolate a single edit.

Varied edits minus fresh draws averaged {draws["mean"]:+.2f} wins
(descriptive 95% interval {draws["interval"][0]:+.2f} to {draws["interval"][1]:+.2f}).
Of the {data["runs"]} fresh-draw finalists, {s["random"]["origins"].get("preset", 0)} used presets.
Among untouched starts, presets averaged {origins["preset"]:.2f} wins and fresh builds
{origins["draw"]:.2f}. This comparison also changes which species appear, items and training.
It cannot tell us what switching to presets would do on a fixed trio.

## Which traits changed?

A fair coin chose the starting recipe before legality checks. Of the accepted teams,
{initial["draw"]} used fresh builds and {initial["preset"]} used presets. We counted
{a["ordered"]:,} different ordered species trios with standard edits and
{m["ordered"]:,} with varied edits. For moves, count each species and unordered
moveset together. The same methods tried {a["species_trait"]["moves"]:,} and
{m["species_trait"]["moves"]:,} such combinations. Open mating.html#gene-counts
for the counts by species. Repeated setups count once within a method.

Of {m["local_edits"]} small EV edits, {m["local_stat_changes"]} changed a displayed
stat at level 50 when we undid only that edit. For each tested Pokémon the
[threshold calculator](../ev_neighbors.py) also checks whether training can raise
one stat without lowering another. This was possible for {improvable} of the
{len(trained)} Pokémon slots in the varied method’s finalists, counting repeats.
Those alternatives received no extra battles. A stat gain need not change the outcome.

Three distinct species from 209 in battle order give {space["ordered_lineups"]:,}
lineups. Six IVs have {space["iv_vectors"]:,} numerical combinations before
specimen constraints. For EVs count six nonnegative integers and a slack
variable summing to 510. Subtract the six cases where a stat reaches at least
256. Two such stats cannot fit. This gives C(516,6) − 6 C(260,6) =
{space["ev_vectors"]:,} allocations. Dividing each stat by four and rounding down
leaves {space["effective_ev_vectors"]:,} input vectors before level and nature rounding.
These counts cannot be multiplied into a number of obtainable teams.

We assume repeatable resources, access to prior stages and Sketch.
Egg-only moves are excluded. Fresh specimens keep IVs, ability, gender and nature
together. The presets and generic draws lack complete capture histories.
The simulator approximates Emerald trainer choices and omits record mixing.

## Reproduction

From the repository root use the pinned dependencies from `just frontier-setup`.
The [record](p98.json) stores the run revision, scores, schedule hashes and counts.
The run requested {t["requested"]:,} attempts. Exact reuse reduced that to
{t["starts"]:,} simulated attempts and {t["games"]:,} battles. The number of
battles stopped by the turn limit was {t["caps"]}.
Keep the raw run in a new local directory.

```sh
uv run --locked --group pokemon python -m pokemon.p98 --deps "$deps" --out "$run"
uv run --locked --group pokemon python -m pokemon.p98_report "$run" --root "$deps/pokeemerald"
```
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--root", type=Path, default=os.getenv("POKEEMERALD_SOURCE"))
    args = parser.parse_args()
    if not args.root:
        parser.error("Set POKEEMERALD_SOURCE to the pinned pokeemerald checkout")
    result = report(args.run, args.root)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
    atomic(RESULTS / "p98.json", result)
    (RESULTS / "p98.md").write_text(article(result))
