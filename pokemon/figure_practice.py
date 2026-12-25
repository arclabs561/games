"""Compact comparisons for the practice-selection figure archive."""

import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

from pokemon.ecology_state import _decode
from pokemon.figure_model import Figure, Matrix, Panel, Row
from pokemon.mating import transfer
from pokemon.race_store import Store
from pokemon.scale_branches import branches
from pokemon.scale_pick_plot import counts

ARMS = (("evolution", "Extra rules"), ("control", "Basic rules"))


def replacement_example(run):
    """Read the first recorded pair counted after initialization, without opening a writer."""
    reader = Store.__new__(Store)
    reader.root = run / "checkpoints"
    state, payload = reader.read(2)
    records = _decode(state["pop"]["evolution"]["fields"])["births"]
    pair = {meta["op"]: (team, meta) for team, meta in records.items() if meta["pair"] == 0}
    _, base = pair["preferred"]
    original, slot = base["a"], base["slot"]
    batch = payload["batches"][0]
    if base["preference"] != "predict" or slot != 0 or len(batch["opponents"]) != 15:
        raise ValueError("Unexpected first replacement trial")
    rows = []
    for op, label in (("preferred", "Prediction"), ("paired_random", "Random")):
        team, meta = pair[op]
        if (
            meta["a"] != original
            or meta["slot"] != slot
            or team[slot] not in meta["b"][:3]
            or transfer(original, slot, team[slot]) != team
        ):
            raise ValueError("The recorded teams changed more than one slot")
        member = team[slot]
        encoded = [list(m) for m in team[:3]] + [team[3]]
        outcomes = batch["results"][batch["teams"].index(encoded)]
        rows.append(
            [
                label,
                member[0] + (" · " + member[2] if member[2] else " · no item"),
                f"{sum(x[0] for x in outcomes)} / {len(outcomes)}",
            ]
        )
    return Matrix(
        f"Keep {original[1][0]} and {original[2][0]}. Replace {original[0][0]} ({original[0][2] or 'no item'}) in front.",
        ["Choice", "New lead", "Wins"],
        rows,
    )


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
                    labels[i] += f" · {builds[i]['stats'][k]} {stat_names[k]}"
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
        f"In {funnel['steps']:,} rounds per method, we counted how often the last team through and the first team out had equal scores. The game count accumulates across the four cuts.",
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
    total_winners = branch_counts[prefix]
    for position in ("1", "2", "3"):
        ((child, n),) = children(prefix, 1)[0]
        label = f"{position} · " + ("+ " if prefix else "") + child[-1]
        rows.append(Row(label, 100 * n / total_winners, f"{n:,} / {total_winners:,}"))
        prefix = child
    result["S5"] = Figure(
        "Who followed the most common lead?",
        [Panel("Winning teams with this opening sequence", rows)],
        f"Of the {branch_counts[prefix[:1]]:,} winners that led with {prefix[0]}, "
        f"{n:,} also brought {prefix[1]} second and {prefix[2]} third. "
        f"That’s {n / total_winners:.1%} of all winners, counting repeats.",
    )

    entries, wins = counts(choices)
    top = sorted(range(len(wins)), key=lambda i: (-int(wins[i]), -int(entries[i]), i))[:8]
    labels = _build_labels(choices["builds"], top)
    rows = [
        Row(
            labels[i],
            float(100 * wins[i] / entries[i]),
            f"{int(wins[i]):,}/{int(entries[i]):,}",
        )
        for i in top
    ]
    frequent = rows[0]
    highest = max(rows, key=lambda row: row.value)
    contrast = (
        f"{frequent.label} also had the highest rate here ({frequent.value:.2f}%)."
        if frequent.value == highest.value
        else f"{frequent.label} won most often by count. {highest.label} won a larger share of its entries ({highest.value:.2f}% versus {frequent.value:.2f}%)."
    )
    result["S6"] = Figure(
        "Which lead builds kept winning practice?",
        [
            Panel(
                "Winning teams / entered teams with this lead",
                rows,
                hi=max(4, ceil(max(r.value for r in rows))),
                reference=100 / 64,
            )
        ],
        contrast
        + " Rows follow total first places. The dashed line marks one winner per 64 entries. Teammates and players also vary.",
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
        + ". Three species means one species set throughout the window. Order and builds can still differ.",
    )

    rows = []
    for mode, label in (
        ("predict", "Best predicted trio"),
        ("near", "Similar wins and losses"),
        ("cover", "Beat teams we lost to"),
        ("far", "Different wins and losses"),
        ("random", "Random vs. random"),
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
    predicted = variety["mating"]["predict"]
    runs = predicted["by_seed"]
    better = sum(run["preferred"] > run["alternative"] for run in runs)
    result["S9"] = Figure(
        "How should we fill the open spot?",
        [
            replacement_example(out.parent / "scale-run"),
            Panel(
                "Win rate with each rule minus random",
                rows,
                lo=-bound,
                hi=bound,
                unit="pp",
                key="Small dots show runs. The large dot pools battles. One percentage point (pp) is one extra win per 100 battles.",
                reference=0,
            ),
        ],
        f"Prediction beat random in {better} of {len(runs)} runs. Across {predicted['pairs']:,} pairs the gap was {rows[0].value:+.2f} percentage points. Prediction used past battles to rate the new trio. The next three rules used the old team’s record. Options varied across rules.",
    )
    return result
