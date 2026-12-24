"""Compact comparisons for the practice-selection figure archive."""

import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

from pokemon.figure_model import Figure, Matrix, Panel, Row
from pokemon.scale_branches import branches
from pokemon.scale_pick_plot import counts

ARMS = (("evolution", "Extra rules"), ("control", "Basic rules"))


def _build_labels(builds, indices):
    """Distinguish repeated species and items using their actual differing stats."""
    items = {"Choice Band": "Band", "Leftovers": "Leftovers", "Sitrus Berry": "Sitrus"}
    labels = {
        i: f"{builds[i]['name']} · {items.get(builds[i]['item'], builds[i]['item'] or 'none')}"
        for i in indices
    }
    stat_names = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
    for base in set(labels.values()):
        group = [i for i in indices if labels[i] == base]
        if len(group) < 2:
            continue
        fields = sorted(range(6), key=lambda k: -len({builds[i]["stats"][k] for i in group}))
        for k in fields:
            if len({labels[i] for i in group}) == len(group):
                break
            if len({builds[i]["stats"][k] for i in group}) > 1:
                for i in group:
                    labels[i] += (
                        f" · {builds[i]['stats'][k]}{'' if stat_names[k] == 'SpD' else ' ' + stat_names[k]}"
                    )
        duplicate = Counter(labels[i] for i in group)
        for i in group:
            if duplicate[labels[i]] > 1:
                labels[i] += f" · build {i + 1}"
    return labels


def figures(out, rounds, winners, choices):
    def load(name):
        return json.loads((out / name).read_bytes())

    result = {}
    differences = [r["arms"][0]["wins"] - r["arms"][1]["wins"] for r in rounds]
    categories = (
        ("Extra rules ahead", sum(d > 0 for d in differences)),
        ("Equal scores", sum(d == 0 for d in differences)),
        ("Basic rules ahead", sum(d < 0 for d in differences)),
    )
    result["S1"] = Figure(
        "Which search scored higher in practice?",
        [
            Panel(
                "Share of paired rounds",
                [
                    Row(label, 100 * n / len(rounds), f"{n:,} / {len(rounds):,}")
                    for label, n in categories
                ],
            )
        ],
        f"Across these {len(rounds):,} rounds, the median gap was {median(differences):+g} wins out of 233 for extra rules. Winners and opponents change, so this is no fresh test of one team.",
    )

    funnel = load("funnel.json")
    panels = []
    kept = [*funnel["entrants_by_round"][1:], 1]
    for arm, label in ARMS:
        data = funnel["aggregate"][arm]
        rows = []
        games = 0
        for before, after, added, ties in zip(
            funnel["entrants_by_round"],
            kept,
            funnel["rounds"],
            data["tied_cutoffs_by_round"],
            strict=True,
        ):
            games += added
            share = 100 * ties / data["generations"]
            rows.append(Row(f"{before} → {after} · {games} games", share, f"{share:.1f}%"))
        panels.append(Panel(label + " · cutoff tied", rows))
    result["S2"] = Figure(
        "How often did a cutoff tie?",
        panels,
        f"Across {funnel['steps']:,} races per search, equal scores across the cut let the initial shuffle decide who advanced. These ties do not tell us whether the eventual champion changed.",
    )

    audit = json.loads((Path(__file__).parent / "results/p11-selection-audit.json").read_bytes())
    cap_rows, sensitive_rows = [], []
    for arm, label in ARMS:
        data = audit["totals"][arm]
        share = 100 * data["caps"] / data["games"]
        cap_rows.append(Row(label, share, f"{share:.3f}%"))
        share = 100 * data["any_sensitive"] / audit["steps"]
        sensitive_rows.append(Row(label, share, f"{data['any_sensitive']:,} / {audit['steps']:,}"))
    cap_max = max(r.value for r in cap_rows)
    result["S4"] = Figure(
        "Could timeouts change who advanced?",
        [
            Panel("Battles stopped at 100 turns", cap_rows, hi=max(2, ceil(cap_max))),
            Panel("Rounds where a timeout could change a cut", sensitive_rows),
        ],
        f"Across {audit['steps']:,} paired rounds, the lower panel asks whether an excluded entry could advance if its capped games became wins. It bounds possible changes, not what unfinished games would have done.",
    )

    branch_counts, children = branches(winners)
    prefix, rows = (), []
    for position in ("1", "2", "3"):
        ((child, n),) = children(prefix, 1)[0]
        denom = branch_counts[prefix]
        rows.append(Row(f"{position} · {child[-1]}", 100 * n / denom, f"{n:,} / {denom:,}"))
        prefix = child
    result["S5"] = Figure(
        "Who followed the most common lead?",
        [Panel("Share keeping the preceding picks", rows)],
        "Follow the most common next pick at each step. Each denominator keeps only earlier picks in this path, and repeated champions count again.",
    )

    entries, wins = counts(choices)
    top = sorted(range(len(wins)), key=lambda i: (-int(wins[i]), -int(entries[i]), i))[:8]
    labels = _build_labels(choices["builds"], top)
    rows = [
        Row(
            labels[i],
            float(100 * wins[i] / entries[i]),
            f"{int(wins[i]):,} · {100 * wins[i] / entries[i]:.2f}%",
        )
        for i in top
    ]
    result["S6"] = Figure(
        "Which common leads won most per entry?",
        [
            Panel(
                "First places · share of entries winning",
                rows,
                hi=max(4, ceil(max(r.value for r in rows))),
                reference=100 / 64,
            )
        ],
        "The dashed line marks one winner per 64 entries. The eight leads are ordered by total first places. Their teammates and players can explain differences in rates.",
    )

    variety = load("variety.json")
    combined = variety["combined"]
    species = sorted(combined["species"], key=lambda s: (-combined["species"][s]["wins"], s))[:8]
    rows = []
    for name in species:
        n = combined["species"][name]["wins"]
        share = 100 * n / combined["races"]
        rows.append(Row(name, share, f"{share:.1f}%"))
    result["S7"] = Figure(
        "Which species kept reaching first place?",
        [Panel("Champion teams containing each species", rows)],
        f"Showing the eight most frequent species among {combined['races']:,} champions, with repeats counted. {combined['distinct'][2]} of {combined['distinct'][0]} entered species ever won, and three slots mean shares can sum above 100%.",
    )

    panels, changes = [], []
    upper = max(
        max(variety[arm]["windows"][window]) for arm, _ in ARMS for window in ("first", "last")
    )
    for arm, label in ARMS:
        windows = variety[arm]["windows"]
        # Repeated integer counts would stack exactly on top of each other.
        sizes = range(3, upper + 1)
        values = [[windows[k].count(i) for i in sizes] for k in ("first", "last")]
        runs = len(windows["first"])
        if not all(sum(row) == runs for row in values):
            raise ValueError("A complete trio needs at least three species")
        panels.append(
            Matrix(
                label + " · runs by number of species",
                ["Species", *map(str, sizes)],
                [
                    [name, *map(str, row)]
                    for name, row in zip(("First 100", "Last 100"), values, strict=True)
                ],
                [[n / runs for n in row] for row in values],
            )
        )
        lower = sum(a > b for a, b in zip(windows["first"], windows["last"], strict=True))
        changes.append(f"{label.lower()} lost variety in {lower} of {len(windows['first'])} runs")
    result["S8"] = Figure(
        "Did winning lineups lose variety?",
        panels,
        "Each row counts runs. Compare the first and last 100 winners in each run. "
        + ", and ".join(changes).capitalize()
        + ". Three species means one trio throughout the window, though builds can still differ.",
    )

    rows = []
    for mode, label in (
        ("predict", "Ridge prediction"),
        ("near", "Similar results"),
        ("cover", "Covers losses"),
        ("far", "Different results"),
        ("random", "Random control"),
    ):
        data = variety["mating"][mode]
        value = 100 * (data["preferred"] - data["alternative"]) / (15 * data["pairs"])
        dots = [
            100 * (r["preferred"] - r["alternative"]) / (15 * r["pairs"]) for r in data["by_seed"]
        ]
        rows.append(Row(label, value, f"{value:+.3f} pp", dots=dots))
    bound = max(
        0.5, ceil(2 * max(abs(v) for row in rows for v in [row.value, *(row.dots or [])])) / 2
    )
    result["S9"] = Figure(
        "Did a preferred second parent help?",
        [
            Panel(
                "Win-rate gain over a random sibling",
                rows,
                lo=-bound,
                hi=bound,
                unit="pp",
                key="Small dots show runs. The large dot pools all games. Units are percentage points.",
                reference=0,
            )
        ],
        "Each sibling pair faced the same 15 opponents. Positive values favor the preferred donor, but eligible pairs and available parents differ between rules, so this is no causal ranking.",
    )
    return result
