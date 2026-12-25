"""Report the registered P100 contrast and the distinct, retrospective P98 audit."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p55 import digest
from pokemon.p100 import ARMS, FILES, PLAYERS
from pokemon.scale_audit import verify

RESULTS = HERE / "results"
BASE, PLAN, SEARCH = PLAYERS


def won(row, player):
    return int(row[player]["winner"] == "p1" and not row[player]["capped"])


def comparison(rows, a, b):
    diffs = [won(row, a) - won(row, b) for row in rows]
    return dict(n=len(rows), gain=100 * mean(diffs), rescues=diffs.count(1), losses=diffs.count(-1))


def analyze(rows):
    verify(len(rows) == 288, "Expected 24 complete runs of twelve matchups")
    by_run = []
    for j in range(24):
        group = rows[12 * j : 12 * j + 12]
        verify(all(r["run"] == j + 1 for r in group), "Group order")
        for block in range(4):
            batch = group[block * 3 : block * 3 + 3]
            verify([r["arm"] for r in batch] == list(ARMS), "Method order")
            verify(
                len({r["position"] for r in batch}) == 1
                and (batch[0]["position"] - 1) // 7 == block + 1,
                "Mismatched stage",
            )
        by_run.append(comparison(group, SEARCH, BASE)["gain"])
    values = np.asarray(by_run)
    rng = np.random.default_rng(100)
    lo, hi = np.quantile(
        values[rng.integers(0, 24, (10000, 24))].mean(axis=1), [0.025, 0.975]
    ).tolist()
    point = comparison(rows, SEARCH, BASE)
    point.update(
        interval=[lo, hi],
        middle=mean(sorted(by_run)[6:18]),
        sd=stdev(by_run),
        by_run=by_run,
        advance=point["gain"] > 5 and lo > 0,
    )

    def totals(group):
        return {p: sum(won(r, p) for r in group) for p in PLAYERS}

    # All three teams faced the same opponent in each consecutive triple.
    def vs_draws(g):
        changes = []
        for i in range(0, len(g), 3):
            random_team, _, mixed_team = g[i : i + 3]
            changes.append(
                (won(mixed_team, SEARCH) - won(random_team, SEARCH))
                - (won(mixed_team, BASE) - won(random_team, BASE))
            )
        return mean(changes) * 100

    interaction = np.asarray([vs_draws(rows[i : i + 12]) for i in range(0, len(rows), 12)])
    intervals = interaction[rng.integers(0, 24, (10000, 24))].mean(axis=1)
    return dict(
        primary=point,
        interaction=dict(
            mean=float(interaction.mean()), interval=np.quantile(intervals, [0.025, 0.975]).tolist()
        ),
        against_plan=comparison(rows, SEARCH, PLAN),
        totals=totals(rows),
        by_method={a: totals([r for r in rows if r["arm"] == a]) for a in ARMS},
        caps=sum(r[p]["capped"] for r in rows for p in PLAYERS),
        draws=sum(not r[p]["capped"] and not r[p]["winner"] for r in rows for p in PLAYERS),
        fallbacks=sum(sum(r[p]["fallbacks"]) for r in rows for p in PLAYERS),
        turns={p: sum(r[p]["turns"] for r in rows) for p in PLAYERS},
    )


def report(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    verify(read("status.json")["stage"] == "complete", "Incomplete P100")
    raw = read("raw.json")
    verify(all(raw[k] == v for k, v in read("manifest.json").items()), "Manifest mismatch")
    verify(set(raw["files"]) == set(FILES), "Missing P100 inputs")
    for f, expected in raw["files"].items():
        if digest(HERE / f) == expected:
            continue
        # A later look-ahead fix changed the live player. Verify the original at its commit.
        rev = raw["revision"]
        verify(f == "search_player.js" and re.fullmatch("[0-9a-f]{40}", rev), "Input changed")
        original = subprocess.check_output(["git", "show", f"{rev}:pokemon/{f}"], cwd=HERE)
        verify(hashlib.sha256(original).hexdigest() == expected, "Archived player changed")
    verify(digest(folder / "jobs.json") == raw["jobs_sha256"], "Changed schedule")
    study = json.loads((RESULTS / "p98.json").read_bytes())
    teams = {(r["run"], r["arm"]): r["team"] for r in study["rows"] if r["arm"] in ARMS}
    jobs = read("jobs.json")["jobs"]
    for i, (j, r) in enumerate(zip(jobs, raw["rows"], strict=True)):
        verify(all(j[k] == r[k] for k in ("run", "position", "arm")), "Swapped jobs")
        verify(j["game"]["team"] == teams[r["run"], r["arm"]], "Roster mismatch")
        if i % 3:
            for k in ("seed", "aiSeed", "rival", "trainer"):
                verify(jobs[i - 1]["game"][k] == j["game"][k], "Opponent changed")
            verify(jobs[i - 1]["search_seed"] == j["search_seed"], "Search seed changed")
        trace = read(f"battle-{i:03}.json")
        verify(trace["row"] == r, "Worker result changed")
        for p in PLAYERS:
            logs = trace["logs"][p]
            victories = [x.split("|")[-1] for x in logs if x.startswith("|win|")]
            verify(victories == ([r[p]["winner"]] if r[p]["winner"] else []), "Winner mismatch")
        r.update(
            seed=j["game"]["seed"],
            aiSeed=j["game"]["aiSeed"],
            search_seed=j["search_seed"],
            trainer=j["game"]["trainer"],
            opponents=[m["species"] for m in j["game"]["rival"]],
        )
    return dict(**raw, analysis=analyze(raw["rows"]))


def article(data, trace):
    info = data["analysis"]
    primary = info["primary"]
    lo, hi = primary["interval"]
    totals = info["totals"]
    control = info["against_plan"]
    interaction = info["interaction"]
    low, high = interaction["interval"]
    mixed = trace["arms"]["mixed"]
    normal = trace["arms"]["standard"]
    moves = mixed["direct"]["moveset"]
    decision = (
        "Run a full streak comparison next."
        if primary["advance"]
        else "The result missed the planned threshold for a full streak trial."
    )
    rates = []
    for a, label in zip(ARMS, ("Fresh draws", "Combine and edit", "Varied edits"), strict=True):
        wins = info["by_method"][a]
        rates.append(f"| {label} | {wins[BASE]} | {wins[PLAN]} | {wins[SEARCH]} |")
    return f"""# Can a player who looks ahead use the same teams better?

We kept all 72 [P98 finalists](p98.md) and changed who called the moves.
Every team fought four fresh battles, one each at positions 8–14, 15–21,
22–28 and 29–35. Everyone started healthy. The same three finalists in a
run faced the same opponents with matched random seeds for the battle and trainer.

| How the teams were chosen | Original P70 | Planner | Look-ahead |
|---|---:|---:|---:|
{chr(10).join(rates)}
| Wins out of 288 | {totals[BASE]} | {totals[PLAN]} | {totals[SEARCH]} |

Each method row counts wins in 96 battles per player. In the full comparison,
look-ahead won {primary["rescues"]} battles P70 failed to win and gave up
{primary["losses"]} P70 victories. Its net change was {primary["gain"]:+.2f}
percentage points (95% interval {lo:+.2f} to {hi:+.2f}, first use).
{decision} The rule required a gain above five points with a positive lower bound.
Relative to the planner, the difference was {control["gain"]:+.2f} points,
descriptive only. The 72 teams are entries, so identical finalists can recur.
These are individual battle rates. A streak stops on a failure and samples
later opponents only when a team survives.

How much did the choice of player change the advantage of varied edits
over fresh draws? For each player subtract the fresh-draw team's result from
the varied team's result. Changing from P70 to look-ahead moved that gap
by {interaction["mean"]:+.2f} points (exploratory 95% interval {low:+.2f} to {high:+.2f}).
The 96 draws include only four opponents per run. They cannot reliably
rank the finalists one by one.

The [original player](../emerald_player.js) scores immediate attacks, switches
and support moves. The [planner](../plan_player.js) adds setup and sweep rules.
[Look-ahead](../search_player.js) starts with the planner’s choice. It samples
eight guesses about the opposing team and battle luck, testing alternatives
for up to 40 turns when the default fails a trial. The trial opponent follows
either the planner or a short-term damage rule. The real simulated opponent
uses the reconstructed Tower scripts. Assumptions about hidden information,
HP display and the trainer can differ from a human's. This is no proof of
expert or optimal play.

## Where did evolution spend its trials?

This separate [trace audit](p98-trace.json) reuses P98 data after the fact.
The original pick from 16 starts averaged {trace["initial_mean"]:.2f} on the
16 test lists. The varied method gained {trace["gain"]["mixed"]["mean"]:+.2f}
over that pick and led in {trace["gain"]["mixed"]["positive"]} of 24 runs.
Independent draws gained {trace["gain"]["random"]["mean"]:+.2f}. Choosing
among more teams helps explain why later picks beat the first.

- **Repeated teams.** Of 1,080 new proposals accepted by the varied method,
  {mixed["redundant"]} matched a previous setup after replacing EVs by actual
  level-50 stats. We kept moves in order, IVs and all other fields.
  In {mixed["affected_rounds"]} rounds these repetitions occupied {mixed["duplicate_slots"]}
  extra places. In run 23, round 3, three versions of Armaldo, Ursaring and
  Poochyena each scored 9 and 15. Three copies give the lineup a
  {trace["draw_chance"][2]:.1%} chance of appearing in a random draw of three
  from 16, versus {trace["draw_chance"][0]:.2%} for one copy. Appearing in
  the draw does not guarantee selection.
- **Loss of variety.** Final groups of 16 averaged {mixed["round_means"][-1]:.2f}
  distinct ordered species trios under varied edits and {normal["round_means"][-1]:.2f}
  under standard edits. The varied method tried fewer in {trace["narrower"]} of
  24 final groups. In run 22, 15 slots went to Pelipper, Latios and Armaldo.
  Replaying each round separately, the optional [admission filter](../evolution_trace.py)
  would flag {mixed["screening"]["same_stats"]} repeated battle setups and
  {mixed["screening"]["lineup_limit"]} further entries beyond three per ordered
  lineup. Three is an illustrative limit. Replacements have not been simulated.
- **Move replacement.** Compare a returning winner with its descendant on
  the same two new trainer lists, keeping every other field fixed except
  friendship derived from the moves. In {moves["n"]} full moveset redraws under
  varied edits there were {moves["higher"]} gains, {moves["same"]} ties and
  {moves["lower"]} losses. Donphan in run 11 lost Earthquake and three other
  moves. Streaks of 15 and 17 fell to 5 and 6. Try protecting one useful
  attack while editing the other slots. This selected sample cannot isolate
  Earthquake or rank all possible edits.
- **Too little evidence for close calls.** The top two teams finished within
  one average win in {mixed["close"]} of {mixed["later"]} later rounds. As a
  diagnostic we reused the 16 test lists for the original starts, four at a
  time, scoring each decision on the other twelve. Adding four attempts to
  each of the top two changed performance by {trace["retest"]["2"]["mean"]:+.2f}
  wins versus the original pick. Giving the top four two attempts each
  changed it by {trace["retest"]["4"]["mean"]:+.2f}. Both spend eight extra
  attempts. The four splits overlap. They give no independent confirmation
  or estimate of how a new selection rule changes later generations.

## Reproduce

The [plan](../../experiments/plans/P100.md) fixes the comparison. The
[record](p100.json) includes seeds and results. We resampled 24 complete runs
10,000 times using seed 100. The SD of run differences was {primary["sd"]:.2f}
points and their middle half averaged {primary["middle"]:+.2f}. The trial
was designed for changes around 11 points and can miss smaller effects.
Among 864 battles there were {info["draws"]} draws, {info["caps"]} turn limits
and {info["fallbacks"]} fallback commands. Each P70 outcome, turn count and cap
flag matched the original worker on the same inputs.

Use the pinned local dependencies and the raw P98 folder. Rebuilding the
trace audit requires the P98 frozen populations. P100 itself only needs the
published finalists.

```sh
python -m pokemon.evolution_trace "$p98_folder"
python -m pokemon.p100 --deps "$deps" --out "$new_folder"
python -m pokemon.p100_report "$new_folder"
```
"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    data = report(cli.parse_args().folder)
    trace = json.loads((RESULTS / "p98-trace.json").read_bytes())
    atomic(RESULTS / "p100.json", data)
    (RESULTS / "p100.md").write_text(article(data, trace))
