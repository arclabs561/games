"""Compact comparisons for the seven archived pilot questions."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from pokemon.figure_model import Figure, Panel, Row

RESULTS = Path(__file__).parent / "results"


def _load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def _difference(label, value, bounds):
    lo, hi = (100 * x for x in bounds)
    return Row(label, value, f"{value:+.1f}  [{lo:+.1f}, {hi:+.1f}]", interval=(lo, hi))


def _width(data, title, caption, wide=64):
    groups = {}
    for trial in data["trials"]:
        groups.setdefault(trial["width"], []).append(trial["checkpoints"][-1])
    games = len(data["panels"]["test"])
    budget = data["trials"][0]["checkpoints"][-1]["size"]
    rows = []
    for width, trials in groups.items():
        points = [100 * t["test"]["wins"] / games for t in trials]
        rows.append(
            Row(
                f"{width:,} per round" if width else "Random",
                mean(points),
                f"{mean(points):.1f}%",
                dots=points,
            )
        )
    gap = (
        100
        * (
            mean(t["test"]["wins"] for t in groups[wide])
            - mean(t["test"]["wins"] for t in groups[16])
        )
        / games
    )
    bounds = data["interval"]
    return Figure(
        title,
        [
            Panel(
                f"Fresh wins after {budget:,} candidates",
                rows,
                lo=max(0, 10 * int(min(min(r.dots or [r.value]) for r in rows) // 10) - 10),
                key=f"Small dots show {len(groups[16])} runs of {games} battles. The large dot marks the mean.",
            ),
            Panel(
                "Difference in percentage points",
                [_difference(f"{wide:,} − 16", gap, bounds)],
                lo=-40,
                hi=40,
                unit=" pp",
                key="Paired 95% interval",
                reference=0,
            ),
        ],
        caption,
    )


def _tower(data):
    pairs, changes = [], []
    games = len(data["panels"]["test"])
    for level, section in data["levels"].items():
        for roster, label in (("founder", "Starter"), ("selected", "Selected")):
            searches = section["searches"]
            base = [r["test"][roster + "_base"] for r in searches]
            chosen = [r["test"][roster + "_chosen"] for r in searches]
            before, after = (100 * mean(r["wins"] for r in rows) / games for rows in (base, chosen))
            name = f"Lv. {level} · {label}"
            pairs.append(Row(name, after, f"{before:.1f} → {after:.1f}%", start=before))
        gain = (
            100
            * mean(
                r["test"]["selected_chosen"]["wins"] - r["test"]["founder_base"]["wins"]
                for r in section["searches"]
            )
            / games
        )
        changes.append(_difference(f"Lv. {level}", gain, section["interval"]))
    return Figure(
        "Does swapping programs help both trios?",
        [
            Panel(
                "Win rate with each program",
                pairs,
                50,
                80,
                key="Open circle = power rule · filled = selected",
            ),
            Panel(
                "Combined roster and program change",
                changes,
                lo=-40,
                hi=40,
                unit=" pp",
                key="Paired 95% intervals · 5 runs × 56 games",
                reference=0,
            ),
        ],
        "Hold each trio fixed to isolate the program swap. "
        "The intervals cover the combined change in percentage points.",
    )


def _dome(data):
    result = _load("dome-summary")
    finalists = data["history"][-1]
    n = result["battles"]
    rows = [
        Row(
            label, 100 * result["wins"][finalists[arm]] / n, f"{result['wins'][finalists[arm]]}/{n}"
        )
        for arm, label in (("evo", "Evolution"), ("random", "Random"))
    ]
    scores = {r["id"]: r["wins"] for r in data["candidates"]}
    swaps = [r["wins"] - scores[r["parent"]] for r in data["candidates"] if r["parent"]]
    comparison = Figure(
        "Did replacing one member beat a fresh draw?",
        [
            Panel("Fresh battle wins", rows),
            Panel(
                "Evolution minus random",
                [_difference("Fresh advantage", 100 * result["difference"], result["interval"])],
                lo=-30,
                hi=30,
                unit=" pp",
                key="95% interval · 48 opponent clusters",
                reference=0,
            ),
        ],
        f"Of {len(swaps)} roster changes, {sum(x > 0 for x in swaps)} improved practice wins "
        f"and {sum(x < 0 for x in swaps)} reduced them. "
        "One search per method and an interval crossing zero leave the advantage unresolved.",
    )
    a, b = (data["test"][finalists[k]] for k in ("evo", "random"))
    counts = Counter(zip(a, b, strict=True))
    outcomes = [
        ((1, 0), "Evolution only"),
        ((0, 1), "Random only"),
        ((1, 1), "Both won"),
        ((0, 0), "Neither won"),
    ]
    disagreement = Figure(
        "Where did the Dome finalists disagree?",
        [
            Panel(
                "Paired battles out of 96",
                [Row(label, counts[key], str(counts[key])) for key, label in outcomes],
                hi=n,
                unit="",
                key="Same opponent and registration slot",
            ),
        ],
        f"Evolution won alone in {counts[1, 0]} battles and random in {counts[0, 1]}, "
        f"a net {counts[1, 0] - counts[0, 1]} wins across {n} pairs. "
        "Each of 48 opponents appears twice, so these pairs are not independent.",
    )
    return comparison, disagreement


def _audit(data, scout):
    matchup, example = max(data["examples"].items(), key=lambda item: item[1]["count"])
    damage = []
    for key, label in (("selected", "Chosen"), ("better", "Alternative")):
        move = example[key]
        damage.append(
            Row(
                f"{label} · {move['name']}",
                (move["min"] + move["max"]) / 2,
                f"{move['min']}–{move['max']} HP",
                interval=(move["min"], move["max"]),
            )
        )
    errors = scout["errors"]
    values = [
        ("Constant", errors["mean"]["mae"]),
        ("Extra Trees", mean(v["mae"] for k, v in errors.items() if k.startswith("trees-"))),
        ("Ridge", errors["ridge"]["mae"]),
    ]
    return Figure(
        "Could the move hit harder? How close were the forecasts?",
        [
            Panel(
                matchup, damage, hi=100, unit=" HP", key="Possible damage without a critical hit"
            ),
            Panel(
                "Team forecast error · lower is better",
                [Row(label, value, f"{value:.2f} wins") for label, value in values],
                hi=4,
                unit="",
                key="Mean absolute error in wins out of 24",
            ),
        ],
        f"The model predicted more damage in {data['dominated']}/{data['opening']} checks. "
        "More damage need not win the battle, and lower prediction error need not select the best trio.",
    )


def figures(out, rounds, winners, choices):
    result = {
        "H1": _width(
            _load("width"),
            "Does testing more teams per round pay off?",
            "Width 1,024 and random selected identical teams and programs in all five runs. "
            "Their advantage does not establish a benefit from combining teams.",
            wide=1024,
        ),
        "H2": _tower(_load("tower")),
        "H5": _audit(_load("dome-audit"), _load("dome-scout")),
        "H6": _width(
            _load("duel"),
            "Do larger rounds help in one-on-one battles?",
            "Width 16 led width 64, but the interval allows either to win. "
            "These methods choose after preview, unlike the separate blind test.",
        ),
        "H7": _width(
            _load("singles"),
            "Did larger rounds help six-on-six singles?",
            "The paired interval leaves the direction unresolved. "
            "These six-member teams and opponents differ from Tower trios.",
        ),
    }
    result["H3"], result["H4"] = _dome(_load("dome"))
    return result
