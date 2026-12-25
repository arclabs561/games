"""Audit P102 checkpoints and estimate matched differences within each background."""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from pokemon import p102
from pokemon.archive_sources import verify_sources
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic
from pokemon.p55 import digest
from pokemon.scale_audit import verify
from pokemon.stat_goals import STATS, stat_value

RESULTS = HERE / "results"
LABELS = ["HP", "Attack", "Defense", "Special Attack", "Special Defense", "Speed"]
TITLES = {
    "original": "One IV from 0 to 31, other IVs as recorded",
    "random": "One IV from 0 to 31, other IVs sampled uniformly",
    "zero": "One IV from 0 to 31, other IVs at zero",
    "middle": "One IV from 0 to 31, other IVs at 15",
    "max": "One IV from 0 to 31, other IVs at 31",
    "training": "One EV from 0 to 255, other EVs at zero",
    "room": "One EV from zero to its legal ceiling, other EVs as recorded",
    "transfer": "Move 64 EVs from the largest other allocation",
}


def read(path):
    return json.loads(path.read_bytes())


def decode(row, item):
    games, grid, donors = p102.jobs(row)
    played, follow = item["result"], item["follow"]
    verify(
        set(played + follow) <= set("01CD") and len(played) == len(games), "Invalid battle records"
    )
    for game in games:
        for j, m in enumerate(game["team"]):
            original = row["team"][j]
            if j != row["slot"]:
                verify(original == m, "Changed teammate")
                continue
            verify(
                dict(m, ivs=original["ivs"], evs=original["evs"]) == original,
                "Other traits changed",
            )
            for k, limit in (("ivs", 31), ("evs", 255)):
                verify(
                    m[k].keys() == set(STATS)
                    and all(type(x) is int and 0 <= x <= limit for x in m[k].values()),
                    "Stat budget",
                )
            verify(sum(m["evs"].values()) <= 510, "Training budget")

    def wins(records):
        return "".join("1" if b == "1" else "0" for b in records)

    results = {
        mode: {k: wins(played[i] for i in ids) for k, ids in fields.items()}
        for mode, fields in grid.items()
    }
    checks: dict = {}
    offset = 0
    for mode in p102.RECHECK:
        for k in STATS:
            bits = results[mode][k]
            if not bits or bits[0] != "1" or bits[-1] != "0":
                continue
            block = wins(follow[offset : offset + 64])
            verify(len(block) == 64, "Missing loss probe")
            checks.setdefault(mode, {})[k] = dict(
                low=block[::2].count("1"), high=block[1::2].count("1"), n=32, paired=block
            )
            offset += 64
    verify(offset == len(follow), "Unmatched rechecks")
    game = row["game"]
    return dict(
        **{k: v for k, v in row.items() if k != "game"},
        rival=[m["species"] for m in game["rival"]],
        trainer=game["trainer"],
        # Retain the distinct reasons for a non-win so the limit can be audited.
        raw=played,
        rechecks=follow,
        endpoints={
            mode: {k: played[ids[0]] + played[ids[-1]] for k, ids in fields.items() if ids}
            for mode, fields in grid.items()
        },
        results=results,
        donors=donors,
        checks=checks,
        games=len(played + follow),
        repeat=len(follow),
        caps=(played + follow).count("C"),
        draws=(played + follow).count("D"),
    )


@lru_cache(maxsize=100000)
def stat(k, base, iv, ev, nature):
    return stat_value(k, base, iv, ev, 50, nature)


def displayed(row, mode, k, details):
    mon = row["team"][row["slot"]]
    base = details[mon["species"]]["base"][k]
    _, pairs = p102.variants(row, mode, k)
    return [stat(k, base, ivs[k], evs[k], mon["nature"]) for ivs, evs in pairs]


def estimate(values):
    d = np.asarray(values, dtype=float)
    verify(len(d) > 1, "Insufficient cases")
    rng = np.random.default_rng(102)
    means = rng.choice(d, size=(10000, len(d))).mean(axis=1)
    return dict(
        net=float(100 * d.mean()),
        interval=(100 * np.quantile(means, [0.025, 0.975])).tolist(),
        sd=float(d.std(ddof=1)),
        mde=float(280 * d.std(ddof=1) / len(d) ** 0.5),
    )


def analyze(rows, mode, k, details):
    group = [r for r in rows if r["results"][mode][k]]
    series = [r["results"][mode][k] for r in group]
    width = len(p102.LEVELS[mode]) or 2
    verify(all(len(s) == width and set(s) <= set("01") for s in series), "Incomplete sweeps")
    scores = np.array([list(map(int, s)) for s in series])
    stats = np.array([displayed(r, mode, k, details) for r in group])
    verify(stats.shape == scores.shape and (np.diff(stats, axis=1) >= 0).all(), "Stat ordering")
    equal = np.diff(stats, axis=1) == 0
    flips = np.diff(scores, axis=1)
    neutral_flips = int(np.count_nonzero(flips[equal]))
    if mode in ("room", "training"):
        verify(not neutral_flips, "Equal EV stats changed a battle")
    delta = scores[:, -1] - scores[:, 0]
    checks = [r["checks"][mode][k] for r in group if k in r["checks"].get(mode, {})]
    verify(mode not in p102.RECHECK or len(checks) == int(sum(delta < 0)), "Recheck coverage")
    wins = scores.sum(axis=0).tolist()
    stops = [r["endpoints"][mode][k] for r in group]
    limits = [sum(pair[i] == "C" for pair in stops) for i in range(2)]
    # Let every censored low endpoint win, then every censored high endpoint.
    # Shared inputs can make either extreme unattainable, so these are outer bounds.
    net = wins[-1] - wins[0]
    return dict(
        n=len(group),
        low=wins[0],
        high=wins[-1],
        wins=wins,
        limits=limits,
        bounds=[100 * (net - limits[0]) / len(group), 100 * (net + limits[1]) / len(group)],
        **estimate(delta),
        gain=int(sum(delta > 0)),
        loss=int(sum(delta < 0)),
        steps=int(equal.sum()),
        changed=int(sum(stats[:, -1] != stats[:, 0])),
        neutral_flips=neutral_flips,
        falls=int((flips < 0).sum()),
        rises=int((flips > 0).sum()),
        variable=int(np.any(flips != 0, axis=1).sum()),
        low_again=sum(c["low"] > c["high"] for c in checks),
        checks=len(checks),
        any_change=[int(x) for x in (scores != scores[:, [0]]).sum(axis=0)],
    )


def summarize(rows):
    verify([r["i"] for r in rows] == list(range(p102.N)), "Expected every case in order")
    details = read(RESULTS / "width.json")["details"]
    panels = {m: {s: analyze(rows, m, s, details) for s in STATS} for m in p102.LEVELS}
    # The six interventions in a case share both teams and battle luck.
    overview = {}
    for m in p102.LEVELS:
        data = list(panels[m].values())
        overview[m] = {
            k: sum(p[k] for p in data)
            for k in (
                "gain",
                "loss",
                "n",
                "checks",
                "low_again",
                "steps",
                "variable",
                "neutral_flips",
            )
        }
        if m != "transfer":
            effects = [
                sum(int(t[-1]) - int(t[0]) for t in r["results"][m].values()) / 6 for r in rows
            ]
            overview[m].update(estimate(effects))
            overview[m]["bounds"] = [
                float(np.mean([p["bounds"][j] for p in data])) for j in range(2)
            ]
    return dict(
        panels=panels,
        overview=overview,
        coverage=dict(
            arm=dict(Counter(r["arm"] for r in rows)),
            members=[sum(r["slot"] == i for r in rows) for i in range(3)],
            slots=len({(r["run"], r["arm"], r["rank"]) for r in rows}),
            species=len({r["team"][r["slot"]]["species"] for r in rows}),
            stages=[sum(7 * i < r["position"] <= 7 * i + 7 for r in rows) for i in [2, 3, 4]],
            hidden_power=sum("Hidden Power" in r["team"][r["slot"]]["moves"] for r in rows),
        ),
        totals={k: sum(r[k] for r in rows) for k in ("games", "repeat", "caps", "draws")},
    )


def report(folder, deps):
    status = read(folder / "status.json")
    verify(
        status["stage"] == "complete"
        and status["done"] == p102.N
        and status["seconds"] <= p102.LIMIT,
        "Incomplete run",
    )
    raw = read(folder / "complete.json")
    meta = read(folder / "manifest.json")
    verify(raw["identity"] == p102.stamp(meta), "Changed manifest")
    root, _, engine = verified_inputs(deps)
    verify(
        engine == meta["config"]["engine"] and set(meta["config"]["files"]) == set(p102.FILES),
        "Changed inputs",
    )
    verify_sources(meta["config"]["files"], meta["revision"])
    slots, tower = p102.field(), Streak(root)
    rows = []
    verify(
        len(raw["checks"]) == p102.N and len(list(folder.glob("case-*.json"))) == p102.N,
        "Checkpoint count",
    )
    for i, h in enumerate(raw["checks"]):
        saved = read(folder / f"case-{i:03}.json")
        item = saved["item"]
        verify(h == saved["sha256"] == p102.stamp(item), "Changed outcomes")
        row = p102.case(i, slots, tower)
        verify(item["input"] == p102.stamp([raw["identity"], row]), "Changed matchup")
        rows.append(decode(row, item))
    data = summarize(rows)
    if (folder / "resume.json").is_file():
        resume = read(folder / "resume.json")
        verify(
            resume["ceiling"] <= 646656 and resume["script"] == digest(HERE / "p102_finish.py"),
            "Resume metadata",
        )
        data["resume"] = resume
    verify(status["games"] == data["totals"]["games"] == raw["games"] <= 646656, "Budget mismatch")
    return dict(
        **data,
        revision=meta["revision"],
        archive=p102.stamp(raw),
        engine=engine,
        n=len(rows),
        statOrder=list(STATS),
        levels=p102.LEVELS,
        rows=rows,
    )


def article(data):
    summary = data["overview"]
    t, c = data["totals"], data["coverage"]
    a = summary["original"]
    execution = ""
    if "resume" in data:
        recovery = data["resume"]
        execution = f"""We resumed {len(recovery["replayed"])} unfinished cases using smaller parallel batches
under the original time limit. The maximum cost including discarded partial
work and diagnostic replays was {recovery["ceiling"]:,} battles. Check out commit
`{data["revision"]}` for the original study code and
`{recovery["revision"]}` for the optional resume command."""
    lines = [
        f"""# Can a higher IV cost a win?

We took a Pokémon from a three-member team and changed one IV from 0 to
31. We repeated this for all six stats in each of {data["n"]} cases.
We gained {a["gain"]} wins and lost {a["loss"]} in {a["n"]:,} paired comparisons.
The team won at some values and failed to win at others in {a["variable"]}
of those sweeps. That last count includes changes between the endpoints.

An IV is an innate value. EVs are points earned through training.
These are hypothetical versions of the same Pokémon, including perfect
controls. We never offered these variants to the optimizer. The game's
random generator links IVs with other traits, so an isolated IV change
can be impossible for a particular encounter.

## What is being averaged?

We sampled the last practice round of [P101](p101.md) with replacement.
Every population slot had equal probability, including repeats and weak
teams. We reached {c["slots"]} of 384 slots and edited {c["species"]} species.
The lead and two reserves appeared {", ".join(map(str, c["members"]))} times
respectively. A reserve can finish a battle without ever coming out.
We drew a trainer position uniformly between 15 and 35 inclusive.
The counts for positions 15–21, 22–28 and 29–35 were {", ".join(map(str, c["stages"]))}.
P70, our rule-based player, played one healthy battle against the
reconstructed trainer script. This samples opponents directly, without
requiring the team to survive earlier battles.

Keep the two teammates, moves, nature, item, ability, level and initial
random streams fixed within a comparison. Once choices differ, the two
battles can consume those streams in different orders. Each case contributes
six differences. We averaged them within each case before resampling cases.
The descriptive average was {a["net"]:+.2f} percentage points
(95% interval {a["interval"][0]:+.2f} to {a["interval"][1]:+.2f}).
It describes a uniformly chosen stat in this particular field.

The tables below give each stat separately. The interval resamples whole
cases 10,000 times with seed 102. All intervals are exploratory and pointwise.
They do not correct for inspecting many stats. With rare changes the sample
can miss effects of several points. A zero-width bootstrap interval means
the observed differences were constant, with no guarantee beyond the sample.
Each row counts changes in the team's result. The last column counts pairs
that produced a different displayed value of the selected stat.
"""
    ]
    for key, title in TITLES.items():
        lines.extend([f"## {title}", ""])
        if key == "training":
            lines.extend(
                [
                    "We tested every multiple of four through 252, then 255. The stat",
                    "formula reads the whole number of groups of four. The last three",
                    "EVs cannot raise a displayed stat. Other training stays at zero.",
                    "",
                ]
            )
        if key == "room":
            lines.extend(
                [
                    "The ceiling is the smaller of 255 and the points left from 510.",
                    "We kept zero-room comparisons. The starting allocation for the",
                    "selected stat is zero even if the recorded specimen had training.",
                    "",
                ]
            )
        if key == "transfer":
            lines.extend(
                [
                    "This spends the same total. It changes two allocations, so a loss",
                    "can come from weakening the donor. We omit a case if the recipient",
                    "has over 191 EVs or no other stat has 64 to spare.",
                    "",
                ]
            )
        lines.extend(
            [
                "| Stat | Pairs | Low wins | High wins | Gained | Lost | Change in points (95% interval) | Stat changed |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s, label in zip(STATS, LABELS, strict=True):
            p = data["panels"][key][s]
            lo, hi = p["interval"]
            lines.append(
                f"| {label} | {p['n']} | {p['low']} | {p['high']} | {p['gain']} | {p['loss']} | {p['net']:+.2f} ({lo:+.2f}, {hi:+.2f}) | {p['changed']} |"
            )
        lines.append("")
        group = summary[key]
        if key in p102.RECHECK:
            lines.extend(
                [
                    f"We revisited {group['checks']} initial losses with 32 new paired seeds each.",
                    f"The lower setting won more often in {group['low_again']} of these selected matchups.",
                    "These checks describe the matchups we picked after observing a reversal.",
                    "",
                ]
            )
    lines.append(f"""## What the checks cover

Across {summary["training"]["steps"]:,} adjacent EV comparisons with an unchanged
displayed stat, {summary["training"]["neutral_flips"]} changed the win indicator.
We tested 252 and 255 separately. We kept distinct IVs even when their
displayed stats agreed. In Generation III their low bits can change the
type and power of Hidden Power. The edited member knew Hidden Power in
{c["hidden_power"]} cases.

{execution}

The analysis includes {t["games"]:,} battles, including {t["repeat"]:,} replays with new
seeds, {t["caps"]} turn limits and {t["draws"]} draws. We counted draws and timeouts
as failures to win. We reused identical inputs within a case. See the
[registered design](../../experiments/plans/P102.md) and [all paired outcomes](p102.json).
If the timed-out matches alone could instead go either way, the pooled
0-to-31 contrast at the recorded background lies inside
{a["bounds"][0]:+.2f} to {a["bounds"][1]:+.2f} points for this sample.
These conservative bounds give every timeout to one endpoint and then the
other. They address censoring, separately from sampling uncertainty.
Raw strings distinguish wins (1), losses (0), timeouts (C) and draws (D).
The bits in each results string are wins in increasing order of the IV
or EV. For transfers the first bit is the recorded team.

```sh
python -m pokemon.p102 --deps "$deps" --out "$new_folder"
python -m pokemon.p102_report "$new_folder" --deps "$deps"
```
""")
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--deps", type=Path, default=Path.home() / "Data/Pokemon/Simulator")
    args = cli.parse_args()
    data = report(args.folder, args.deps)
    atomic(RESULTS / "p102.json", data)
    (RESULTS / "p102.md").write_text(article(data))
    print(json.dumps({k: data[k] for k in ("overview", "coverage", "totals")}, indent=2))
