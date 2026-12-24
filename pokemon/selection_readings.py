"""Generate short, independently readable observations for the selection archive."""

import csv
import json
from math import perm
from statistics import median

from pokemon import scale_branches, scale_pick_plot
from pokemon.scale_variables import PLAYERS


def lead_options(data):
    return sorted(
        (
            r
            for r in data["rows"]
            if "Latios" in (r["a"], r["b"]) and r["arm"] == "Evolution" and r["slot"] == "lead"
        ),
        key=lambda r: -r["panels"],
    )[:5]


def series(out, rounds, winners, choices):
    def load(name):
        return json.loads((out / name).read_bytes())

    result = {}
    deltas = [r["arms"][0]["wins"] - r["arms"][1]["wins"] for r in rounds]
    ahead = sum(n > 0 for n in deltas)
    behind = sum(n < 0 for n in deltas)
    result["S1"] = [
        [
            f"Last {len(deltas)} rounds of this run",
            f"The extra rules finished ahead {ahead} times, behind {behind} times and tied {len(deltas) - ahead - behind} times. The median gap was {median(deltas):+g} practice wins out of 233.",
        ]
    ]
    result["S3"] = [
        [
            label + " · " + " / ".join(r["team"]),
            f"The {r['player']} program won {r['wins']} of 233 practice battles.",
        ]
        for label, r in zip(("Extra rules", "Basic rules"), rounds[-1]["arms"], strict=True)
    ]
    counts, children = scale_branches.branches(winners)
    prefix = ()
    result["S5"] = []
    for title in ("First", "Second", "Third"):
        ((child, n),) = children(prefix, 1)[0]
        group = "winning entries" if not prefix else "winners starting with " + " / ".join(prefix)
        result["S5"].append(
            [
                f"{title} · {child[-1]}",
                f"{n:,} of {counts[prefix]:,} {group} ({n / counts[prefix]:.1%}).",
            ]
        )
        prefix = child
    entries, wins = scale_pick_plot.counts(choices)
    top = sorted(range(len(wins)), key=lambda i: (-int(wins[i]), -int(entries[i]), i))[:8]
    fastest = max(top, key=lambda i: wins[i] / entries[i])
    result["S6"] = []
    for i in dict.fromkeys((top[0], fastest)):
        m = choices["builds"][i]
        result["S6"].append(
            [
                f"Row {top.index(i) + 1} · {m['name']} with {m['item'] or 'no item'}",
                f"{wins[i]:,} first-place finishes in {entries[i]:,} entries ({wins[i] / entries[i]:.2%}). "
                + (
                    "The most first-place finishes and the highest rate among these eight."
                    if top[0] == fastest
                    else "The most first-place finishes."
                    if i == top[0]
                    else "The highest rate among these eight."
                ),
            ]
        )
    varied = load("variety.json")["combined"]
    entered, _, won = varied["distinct"]
    species, frequency = max(varied["species"].items(), key=lambda pair: pair[1]["wins"])
    result["S7"] = [
        [
            f"{won} of {entered} species appeared on at least one winning team",
            f"{species} was most common, appearing in {frequency['wins']:,} of {varied['races']:,} winning lineups. Repeated winners count each time.",
        ]
    ]
    row = next(r for r in load("neighbors.json")["arms"]["Evolution"] if r["name"] == "Metagross")
    result["N1"] = []
    for heading, k in (
        ("Change one of Metagross’s settings", "build_shells"),
        ("Replace one teammate", "partner_shells"),
    ):
        shell = next(c for c in row[k] if c["distance"] == 1)
        result["N1"].append(
            [
                heading,
                f"The search tried {shell['seen']} of {shell['possible']} possible alternatives in this catalog.",
            ]
        )
    first = lead_options(load("alternates.json"))[0]
    both, a, b, neither, cap, _ = first["counts"]
    other = first["b"]
    if other == "Latios":
        other = first["a"]
        a, b = b, a
    result["N2"] = [
        [
            f"Latios or {other} first",
            f"In {both + a + b + neither:,} paired comparisons, only the Latios team won {a:,} times and only the {other} team won {b:,} times. The two lineups both won {both:,} times and both failed {neither:,} times. We excluded {cap:,} pairs with a timeout.",
        ]
    ]
    variables = load("../coverage/variables.json")
    arms = variables["arms"]
    if variables["steps"] != choices["step"] or len(winners) != 2 * choices["step"]:
        raise ValueError("Different selection checkpoints")
    with (out.parent / "coverage/history.csv").open() as file:
        history = [r for r in csv.DictReader(file) if r["arm"] == "Combined"]
    last = history[-1]
    if int(last["step"]) != choices["step"]:
        raise ValueError("Different coverage checkpoint")
    possible = perm(len(varied["species"]), 3)
    ordered = int(last["ordered"])
    result["E1"] = [
        [
            f"{ordered:,} of {possible:,} ordered lineups ({ordered / possible:.2%})",
            f"The last {min(25, len(history))} rounds added {sum(int(r['new_ordered']) for r in history[-25:]):,} previously unseen lineups. Changing a move alone never adds one.",
        ]
    ]
    coverage = arms["Combined"]["coverage"]
    builds, space = coverage["Realized member"]
    complete, total = coverage["Complete team"]
    result["E2"] = [
        [
            f"{builds:,} of {space:,} individual setups tried",
            f"Those setups appeared in {complete:,} of {total:,} full team and player combinations. Seeing a move once tells us little about which teammates make it useful.",
        ]
    ]
    result["E3"] = []
    result["E4"] = []
    for arm, label in (("Evolution", "Extra rules"), ("Control", "Basic rules")):
        seen, denom = arms[arm]["coverage"]["Realized member"]
        result["E3"].append(
            [
                label,
                f"By the final round the program had tried {seen:,} of {denom:,} distinct Pokémon setups ({seen / denom:.2%}).",
            ]
        )
        totals = arms[arm]["totals"]["Player"]
        i = totals.index(max(totals))
        result["E4"].append(
            [
                label,
                f"The most common player was {PLAYERS[i]}, assigned to {totals[i]:,} of {sum(totals):,} entries ({totals[i] / sum(totals):.1%}).",
            ]
        )
    return result
