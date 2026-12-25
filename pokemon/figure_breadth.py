"""Phone-sized comparisons of search coverage, alternatives and timing."""

import base64
import csv
import gzip
import json
from math import ceil, perm
from statistics import median

import numpy as np

from pokemon.figure_model import Figure, Matrix, Panel, Row
from pokemon.mating import PREFERENCES, RATES
from pokemon.overnight import ITEMS
from pokemon.scale_variables import MOVES, PLAYERS, TRAINING
from pokemon.selection_readings import lead_options


def _share(seen, possible):
    return 100 * seen / possible if possible else 0


def figures(out, rounds, winners, choices):
    def load(name):
        return json.loads((out / name).read_bytes())

    result = {}
    variables = load("../coverage/variables.json")
    arms = variables["arms"]
    if variables["steps"] != choices["step"]:
        raise ValueError("Coverage and choices checkpoints differ")
    with (out.parent / "coverage/history.csv").open() as stream:
        history = [r for r in csv.DictReader(stream) if r["arm"] == "Combined"]
    if int(history[-1]["step"]) != choices["step"]:
        raise ValueError("Coverage history and choices checkpoints differ")
    span = min(1000, len(history))
    blocks = [history[max(0, end - span) : end] for end in range(len(history), 0, -span)][:4]
    rows = []
    for block in reversed(blocks):
        count = sum(int(r["new_ordered"]) for r in block)
        rows.append(
            Row(f"Rounds {int(block[0]['step']):,}–{int(block[-1]['step']):,}", count, f"{count:,}")
        )
    total = int(history[-1]["ordered"])
    possible = perm(len(load("variety.json")["combined"]["species"]), 3)
    result["E1"] = Figure(
        "Are new lineups still appearing?",
        [
            Panel(
                "New ordered species trios",
                rows,
                hi=max(1000, ceil(max(r.value for r in rows) / 1000) * 1000),
                unit="",
            )
        ],
        f"The latest {len(blocks[0]):,} rounds added {rows[-1].value:,} lineups. "
        f"All {total:,} seen so far cover {total / possible:.2%} of the catalog's ordered trios, including immediate losers.",
    )
    coverage = arms["Combined"]["coverage"]
    counts = []
    for key, label in (
        ("Items", "Species + item"),
        ("Moves", "Species + moves"),
        ("Training", "Species + training goal"),
        ("Player", "Species + player"),
        ("Realized member", "Complete member"),
        ("Complete team", "Ordered trio + player"),
    ):
        seen, possible = coverage[key]
        counts.append([label, f"{seen:,}", f"{possible:,}"])
    seen, possible = coverage["Complete team"]
    _, build_space = coverage["Realized member"]
    result["E2"] = Figure(
        "How much of the team catalog did we try?",
        [Matrix("Distinct combinations", ["What counts", "Tried", "Possible"], counts)],
        f"About one in {possible / seen:,.0f} possible teams with a player appeared. A complete member fixes species, moves, item and training. Combine three in order with one program to get the last row.",
    )
    packed = np.frombuffer(
        gzip.decompress(base64.b64decode(choices["packed"])), dtype="<u2"
    ).reshape(-1, 2, 64, 4)
    if len(packed) != choices["step"]:
        raise ValueError("Packed choices have a different checkpoint")
    rows = []
    for step in sorted({1, min(100, len(packed)), min(1000, len(packed)), len(packed)}):
        values = [
            _share(np.unique(packed[:step, arm, :, :3]).size, build_space) for arm in range(2)
        ]
        rows.append(
            Row(
                f"Round {step:,}", values[0], f"{values[1]:.2f} → {values[0]:.2f}%", start=values[1]
            )
        )
    result["E3"] = Figure(
        "How soon were individual setups tried?",
        [Panel("Cumulative setup coverage", rows, key="Open = basic rules · solid = extra rules")],
        "Each checkpoint counts species, moves, item and realized training together. Coverage remembers every setup ever entered, even after it disappears from the population.",
    )
    labels = {
        "Items": [x or "No item" for x in ITEMS],
        "Moves": [x or "Stock" for x in MOVES],
        "Training": TRAINING,
        "Player": PLAYERS,
        "Preference": [
            {
                "near": "Similar results",
                "far": "Different results",
                "cover": "Cover losses",
                "predict": "Best forecast",
                "random": "Random",
            }[k]
            for k in PREFERENCES
        ],
        "Mutation rate": [f"{r:.0%}" for r in RATES],
    }
    rows, traits = [], []
    for key, name in (
        ("Items", "Item"),
        ("Moves", "Moves"),
        ("Training", "Training"),
        ("Player", "Player"),
        ("Preference", "Rule"),
        ("Mutation rate", "Edit chance"),
    ):
        source = "Evolution" if key in ("Preference", "Mutation rate") else "Combined"
        totals = arms[source]["totals"][key]
        index = max(range(len(totals)), key=totals.__getitem__)
        option = labels[key][index].replace(" / ", "/")
        label = f"{name} · {option}"
        extra = arms["Evolution"]["totals"][key]
        value = _share(extra[index], sum(extra))
        if key in ("Preference", "Mutation rate"):
            traits.append(Row(label, value, f"{value:.1f}%"))
        else:
            basic = arms["Control"]["totals"][key]
            start = _share(basic[index], sum(basic))
            rows.append(Row(label, value, f"{start:.1f} → {value:.1f}%", start=start))
    result["E4"] = Figure(
        "Which settings kept returning?",
        [
            Panel(
                "Most common option in each family",
                rows,
                key="Open = basic rules · solid = extra rules",
            ),
            Panel("Most common inherited traits", traits, key="Extra-rule survivors only"),
        ],
        "Top options pool both searches, except traits use extra-rule survivors. Items, moves and training count member slots, players count teams and traits count survivors, including returning entries.",
    )
    metagross = next(
        r for r in load("neighbors.json")["arms"]["Evolution"] if r["name"] == "Metagross"
    )
    panels = []
    for key, heading in (
        ("build_shells", "Metagross settings tried"),
        ("partner_shells", "Teammate pairs tried"),
    ):
        rows = [
            Row(
                f"{r['distance']} edit" + ("s" if r["distance"] != 1 else ""),
                _share(r["seen"], r["possible"]),
                f"{r['seen']:,}/{r['possible']:,}",
            )
            for r in metagross[key]
            if r["distance"] and r["possible"]
        ]
        panels.append(Panel(heading, rows))
    result["N1"] = Figure(
        "Did we try as many teammates as setups?",
        panels,
        "Hold Metagross fixed. One setup edit changes one recorded setting. One teammate edit replaces one of its two partners. The starting points are the most common setup and partner pair in extra-rule runs 1–3. A single appearance counts as tried.",
    )
    rows = []
    for record in lead_options(load("alternates.json")):
        both, a, b, neither, _, _ = record["counts"]
        other = record["b"]
        if other == "Latios":
            other = record["a"]
            a, b = b, a
        denominator = both + a + b + neither
        start, value = _share(a, denominator), _share(b, denominator)
        rows.append(Row(other, value, f"{start:.1f} → {value:.1f}%", start=start))
    result["N2"] = Figure(
        "When did only one lead's team win?",
        [
            Panel(
                "Share of uncapped paired comparisons",
                rows,
                hi=30,
                key="Open = Latios only · solid = other only",
            )
        ],
        "Compare Latios with each named lead against the same opponents. The two teammates and player stay fixed. Count all pairs that finished, even when both teams won or both lost. The builds can differ.",
    )
    timing = load("../scale/benchmark.json")["choices"]
    rows = []
    for record in sorted(timing, key=lambda r: (r["workers"], str(r["schedule"]))):
        schedule = "fixed" if record["schedule"] == "static" else f"queue {record['schedule']}"
        value = median(record["rates"])
        rows.append(
            Row(
                f"{record['workers']} workers · {schedule}",
                value,
                f"{value:,.0f}/s",
                dots=record["rates"],
            )
        )
    ordered = sorted(timing, key=lambda r: median(r["rates"]), reverse=True)
    lead = 100 * (median(ordered[0]["rates"]) / median(ordered[1]["rates"]) - 1)
    result["P1"] = Figure(
        "Which schedule ran battles fastest?",
        [
            Panel(
                "Battles per second",
                rows,
                lo=1200,
                hi=2600,
                unit="/s",
                key="Solid = median · small dots = three passes",
            )
        ],
        f"The two leading medians differ by {lead:.2f}%. Each pass ran the same 3,944 battles after warmup, with worker counts always tested in the same order.",
    )
    return result
