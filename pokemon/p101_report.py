"""Report matched complete streaks and trace how P101 chose its finalists."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from pokemon.evolution_trace import battle_key, lineup
from pokemon.overnight import HERE, atomic
from pokemon.p76_analysis import contributions
from pokemon.p101 import ARMS, ATTEMPTS, PLAYERS, ROUNDS, RUNS, WIDTH, streak
from pokemon.scale_audit import verify

RESULTS = HERE / "results"
LABELS = ("Independent draws", "Standard evolution", "Revised evolution")


def contrast(values):
    """Resample the independent unit. Keep the two shared lists within a run together."""
    verify(len(values) == RUNS, "Missing run")
    rng = np.random.default_rng(101)
    v = np.asarray(values, float)
    bounds = np.quantile(v[rng.integers(RUNS, size=(10000, RUNS))].mean(axis=1), [0.025, 0.975])
    return dict(
        mean=mean(values),
        interval=bounds.tolist(),
        positive=sum(x > 0 for x in values),
        negative=sum(x < 0 for x in values),
        n=len(values),
        sd=stdev(values),
        middle=mean(sorted(values)[RUNS // 4 : -RUNS // 4]),
        by_run=values,
    )


def summarize(rows):
    expected = [(run, arm) for run in range(1, RUNS + 1) for arm in ARMS]
    verify([(r["run"], r["arm"]) for r in rows] == expected, "Incomplete or reordered comparison")
    scores = {}
    for r in rows:
        s = r["test"]
        verify(
            set(s) == set(PLAYERS)
            and all(
                len(v) == ATTEMPTS and all(type(x) is int and 0 <= x <= 70 for x in v)
                for v in s.values()
            ),
            "Invalid streaks",
        )
        scores[r["run"], r["arm"]] = {p: mean(v) for p, v in s.items()}
    runs = range(1, RUNS + 1)
    summary: dict = {}
    for a in ARMS:
        summary[a] = {p: mean(scores[j, a][p] for j in runs) for p in PLAYERS}

    def gap(a, b):
        return contrast([scores[j, a]["search"] - scores[j, b]["search"] for j in runs])

    primary = gap("refined", "standard")
    primary["advance"] = bool(primary["mean"] > 1 and primary["interval"][0] > 0)
    player = contrast(
        [mean(scores[j, a]["search"] - scores[j, a]["p70"] for a in ARMS) for j in runs]
    )
    summary.update(
        gap=primary,
        player=player,
        vs_random=gap("refined", "random"),
        search_changes=sum(r["selection"]["chosen"] for r in rows),
        selection_ties=sum(len(set(r["selection"]["wins"])) == 1 for r in rows),
    )
    return summary


def describe(row, played):
    builds = row["candidates"]
    selection = row["selection"]
    contenders = [builds[i]["team"] for i in selection["top"]]
    outcomes = [
        [int(b["winner"] == "p1" and not b["capped"]) for b in pair]
        for pair in selection["battles"]
    ]
    setup = builds[selection["winner"]]
    rounds = []
    for stage in row["rounds"]:
        batch = [builds[i] for i in stage["ids"]]
        families = Counter(map(lineup, batch))
        rounds.append(
            dict(
                lineups=len(families),
                largest=max(families.values()),
                battle_setups=len(set(map(battle_key, batch))),
                retest_changed=stage["winner"] != stage["ranked"][0],
                winner=list(lineup(builds[stage["winner"]])),
                winner_rank=stage["ranked"].index(stage["winner"]) + 1,
                ranked=stage["ranked"],
                attempts=[
                    stage["scores"][str(i)]
                    + [n for s in stage["stages"] for n in s["scores"].get(str(i), [])]
                    for i in stage["ranked"]
                ],
            )
        )
    edits = Counter(b["op"] for b in builds[WIDTH:])
    repairs = Counter(b["repair"]["kind"] for b in builds if b.get("repair"))
    rejected = Counter()
    for step in row.get("proposals", []):
        rejected.update(step["rejected"])
    return dict(
        run=row["run"],
        arm=row["arm"],
        team=setup["team"],
        stats=setup["stats"],
        test={p: [streak(s) for s in series] for p, series in played.items()},
        final=played,
        rounds=rounds,
        entries=[
            dict(
                team=b["team"],
                stats=b["stats"],
                parents=b["parents"],
                sources=contributions(b, builds),
                edit=b["op"],
                repair=b.get("repair"),
            )
            for b in builds
        ],
        edits=dict(edits),
        repairs=dict(repairs),
        rejected=dict(rejected),
        unique=len(set(map(battle_key, builds))),
        immigrants=sum(b.get("p101_origin") == "immigrant" for b in builds),
        fallback_draws=sum(bool(b.get("fallback")) for b in builds),
        selection=dict(
            leads=[t[0]["species"] for t in contenders],
            teams=contenders,
            lineups=[[m["species"] for m in t] for t in contenders],
            rank_scores=[selection["scores"][str(i)] for i in selection["top"]],
            wins=list(map(sum, outcomes)),
            chosen=selection["chosen"],
            positions=selection["positions"],
            outcomes=outcomes,
            battles=selection["battles"],
        ),
    )


def diagnostics(rows):
    result = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        entries = [b for r in group for b in r["entries"]]
        # Keep every slot, including the retained team. Only the first two lists are shared.
        last = [mean(pair[:2]) for r in group for pair in r["rounds"][-1]["attempts"]]
        counts = {}
        for key in ("edits", "repairs", "rejected"):
            counts[key] = dict(sum((Counter(r[key]) for r in group), Counter()))
        result[arm] = dict(
            **counts,
            parent_pairs=sum(len(b["parents"]) == 2 for b in entries),
            inherited_both=sum(len(b["sources"]) == 2 for b in entries),
            ordered=len({lineup(b) for b in entries}),
            species=len({m["species"] for b in entries for m in b["team"]}),
            practice_bins=[sum(lo <= x < lo + 5 for x in last) for lo in range(0, 30, 5)]
            + [sum(x >= 30 for x in last)],
            slots=sum(r["unique"] for r in group),
            reserved=sum(r["immigrants"] for r in group),
            fallback_draws=sum(r["fallback_draws"] for r in group),
            changed=sum(s["retest_changed"] for r in group for s in r["rounds"]),
            largest=max(s["largest"] for r in group for s in r["rounds"]),
            breadth=[mean(r["rounds"][j]["lineups"] for r in group) for j in range(ROUNDS)],
        )
    return result


def report(folder, root, interrupted=None):
    from pokemon.p101_audit import audit

    counts = audit(folder, root, interrupted)
    raw = json.loads((folder / "raw.json").read_bytes())
    frozen = json.loads((folder / "frozen.json").read_bytes())
    rows = [describe(r, v) for r, v in zip(frozen, raw["tests"], strict=True)]
    return dict(
        revision=raw["revision"],
        frozen=raw["frozen"],
        schedules=raw["schedules"],
        engine=raw["engine"],
        prior_sha256=raw["prior_sha256"],
        counts=counts,
        runs=RUNS,
        width=WIDTH,
        rounds=ROUNDS,
        attempts=ATTEMPTS,
        arms=list(ARMS),
        rows=rows,
        summary=summarize(rows),
        diagnostics=diagnostics(rows),
    )


def article(data):
    summary = data["summary"]
    a, b, c = summary["gap"], summary["player"], summary["vs_random"]
    audit = data["diagnostics"]["refined"]
    standard = data["diagnostics"]["standard"]
    counts = data["counts"]
    table = []
    fields = []
    for key, label in zip(ARMS, LABELS, strict=True):
        m = summary[key]
        breadth = data["diagnostics"][key]["breadth"][-1]
        table.append(f"| {label} | {m['search']:.2f} | {m['p70']:.2f} | {breadth:.2f} |")
        bins = data["diagnostics"][key]["practice_bins"]
        fields.append(f"| {label} | " + " | ".join(map(str, bins)) + " |")
    decision = (
        "The result cleared our rule for a larger trial."
        if a["advance"]
        else "The result fell short of our rule for a larger trial."
    )

    def effect(v):
        lo, hi = v["interval"]
        return f"{v['mean']:+.2f} wins per attempt (95% interval {lo:+.2f} to {hi:+.2f})"

    def rejected(k):
        return audit["rejected"].get("p101_" + k, 0)

    return f"""# Which teams last longer with look-ahead?

We tested three ways to build a level-50 Emerald Tower trio. Within each of
eight runs the methods shared 16 starting teams. Each tried 61 distinct
setups. After selection we froze one finalist per method and gave it two
new Tower lists with each player. Every finalist in a run faced the same
two final lists. Each streak counts wins before the first loss, draw or
timeout, up to 70. P70 uses rules to score moves and switches. Look-ahead
compares moves by playing out possible futures before committing.

| How we made teams | Mean streak with look-ahead | Mean with P70 | Mean lineups in last round (16 slots) |
|---|---:|---:|---:|
{chr(10).join(table)}

With look-ahead, revised minus standard evolution was **{effect(a)}**.
The revised method led in {a["positive"]} runs and trailed in {a["negative"]}.
The middle half averaged {a["middle"]:+.2f} wins. The paired SD was {a["sd"]:.2f}.
{decision} We required over one extra win and a positive lower endpoint.
The pilot could detect roughly 6.44 wins at 80% power, so a small advantage
can easily go undetected. The intervals resample the eight runs 10,000 times
with seed 101, keeping all teams, players and lists paired.
The final lists played no part in picking teams. A delayed attack interrupted
the first run. We repeated the protocol from scratch on the same seeds
after fixing the look-ahead log cursor. These lists were partially exercised
before this rerun. Treat the result as exploratory.

The following comparisons are descriptive. Revised evolution minus fresh
draws with look-ahead was {effect(c)}. Switching from P70 to look-ahead
on the same finalists changed the mean by {effect(b)}. All three methods
used look-ahead in selection. Testing whether that selection step itself
helps would require another comparison.

## What happened to the candidates?

The last practice round includes all 16 slots in each of eight runs.
Each cell counts teams by their average wins on the first two shared
lists with P70. A score of 5 enters the second column of scores. These
are screening results, so they include the weak teams and the returning
winner. The last round has different opponents from earlier rounds.

| Method | 0–4.5 | 5–9.5 | 10–14.5 | 15–19.5 | 20–24.5 | 25–29.5 | 30–70 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(fields)}

The random method draws 15 new teams after each of the first three rounds.
Standard evolution draws two teams and requires a change after combining them.
Revised evolution draws from the [P98 mix](../p98_ops.py) of edits, including
swapping the lead, changing a specimen and combining teams without editing.
It can also copy one team and edit it.
It reserves four of the 15 slots for new ordered lineups
and limits each lineup to three variants in the current population.
Across the 24 updates, {audit["reserved"]} reserved draws and
{audit["fallback_draws"]} fallback draws entered. The largest family had
{audit["largest"]} slots. The new gate rejected {rejected("same_stats")} proposals
matching earlier battle stats and traits despite different EVs, and
{rejected("lineup_limit")} beyond the family limit. It keeps IVs and move
order when checking for battle repeats. All methods ignore move order alone
when counting new setups.

Across the eight runs, revised evolution tried {audit["ordered"]} distinct ordered
species trios covering {audit["species"]} species. Standard evolution tried
{standard["ordered"]} trios covering {standard["species"]} species.
In {audit["inherited_both"]} of {audit["parent_pairs"]} revised offspring we could
trace a distinguishing trait to each parent. Standard evolution retained
both sources in {standard["inherited_both"]} of {standard["parent_pairs"]}.
The [inheritance check](../p76_analysis.py) counts the inherited species
when the parents differ. When they match, it looks for an intact block
such as moves or training that differed between the two parents.
This measures transmission. It does not measure how useful those traits were.

A small training edit must change a level-50 stat. We repaired
{audit["repairs"].get("ev_threshold", 0)} accepted proposals by finding the next attainable
stat threshold. When redrawing moves, we preserved an eligible damaging
move where possible, restoring it in {audit["repairs"].get("preserve_attack", 0)} accepted sets.
These protections can still preserve a poor move. The P98 proposer checks
initial legality before these repairs. We validate the result again.

In each round our original P70 player scored two practice lists. The top
four in revised evolution played once more and the leading two played twice
more. In the other methods each of the top four played twice more.
Each method spent eight extra attempts. Retesting changed the revised
method’s original first-place choice in {audit["changed"]} of 32 rounds.

Each method then took four distinct nominees from round winners, filling
vacancies by practice rank. P70 played six further lists. Look-ahead
compared the best two on the same two battles from full health and broke ties by
practice rank. It changed {summary["search_changes"]} of 24 picks.
There were {summary["selection_ties"]} ties. This is a test of bundled changes.

## Limits and reproduction

Look-ahead samples eight possible worlds per decision and can play up to
40 turns ahead. The opponent follows reconstructed Emerald scripts.
The move catalog excludes egg-only sources and assumes repeatable items,
earlier evolution access and Sketch. We cannot certify the capture history
or preparation cost of each specimen. See the [plan](../../experiments/plans/P101.md)
and [team records](p101.json). Open mating.html#p101 for the comparison.

The run requested {counts["requested"]:,} tasks. We reused a record only when the
team, player and schedule matched exactly. There were {counts["unique"]:,}
unique tasks and {counts["games"]:,} simulated outer battles, including
{counts["caps"]} stopped by turn limits. The simulator recorded
{counts["fallbacks"]} fallback commands. A task is a single selection battle
or an entire streak. Internal look-ahead simulations are excluded.

```sh
python -m pokemon.p101 --deps "$deps" --out "$new_folder"
python -m pokemon.p101_report "$new_folder" --root "$deps/pokeemerald"
```
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--interrupted", type=Path, help="Check all completed pre-fix tasks too")
    cli.add_argument("--root", type=Path, default=os.getenv("POKEEMERALD_SOURCE"))
    args = cli.parse_args()
    if not args.root:
        cli.error("Supply the pinned pokeemerald checkout via --root or POKEEMERALD_SOURCE")
    result = report(args.folder, args.root, args.interrupted)
    atomic(RESULTS / "p101.json", result)
    (RESULTS / "p101.md").write_text(article(result))
    print(json.dumps(result["summary"], indent=2))
