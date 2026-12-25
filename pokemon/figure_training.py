"""Build the training, move and player comparisons from the recorded specimens."""

import json
from pathlib import Path

from pokemon.figure_model import Figure, Matrix, Panel, Row

RESULTS = Path(__file__).parent / "results"


def figures(out, rounds, winners, choices):
    radar = json.loads((out / "radar.json").read_bytes())
    if radar["step"] != choices["step"] or radar["axes"] != [
        "HP",
        "Atk",
        "Def",
        "SpA",
        "SpD",
        "Spe",
    ]:
        raise ValueError("Stat order or checkpoint changed")
    records = {s["name"]: s for s in radar["species"]}
    speed = []
    max_ties = 0
    cards = []
    result = {}
    for j, (group, method) in enumerate(
        zip(radar["teams"], ("Extra rules", "Basic rules"), strict=True)
    ):
        if group["wins"] != rounds[-1]["arms"][j]["wins"]:
            raise ValueError("Practice scores disagree")
        matrix = []
        rows = []
        moves = []
        for m in group["members"]:
            name = m["name"]
            profile = records[name]
            b = profile["builds"][m["goal"]]
            gain = [n - u for n, u in zip(b["stats"], profile["untrained"], strict=True)]
            matrix.append(
                Matrix(
                    name,
                    ["", *radar["axes"]],
                    [
                        [what, *map(str, values)]
                        for what, values in (
                            ("IV", profile["ivs"]),
                            ("EV", b["evs"]),
                            ("Stat", b["stats"]),
                            ("Gain", gain),
                        )
                    ],
                    [
                        [i / 31 for i in profile["ivs"]],
                        [e / 252 for e in b["evs"]],
                        [v / top for v, top in zip(b["stats"], radar["ceilings"], strict=True)],
                        [0] * 6,
                    ],
                )
            )
            v = b["stats"][-1]
            slower = sum(o["speed"] < v for o in radar["opponents"])
            tied = sum(o["speed"] == v for o in radar["opponents"])
            max_ties = max(max_ties, tied)
            rows.append(Row(f"{name} ({v})", tied, f"{slower} → {slower + tied}   (+{tied})"))
            moves.append([name, m["item"] or "None", " · ".join(m["moves"])])
        result[f"T{j + 1}"] = Figure(
            f"{method} · Where did the training go?",
            matrix,
            "Gain subtracts this same specimen’s level 50 stat with zero EVs. Nature and IVs stay fixed. Lines divide IVs by 31, EVs by 252 and stats by their separate catalog maxima. Compare numbers within a row, not line lengths across rows.",
        )
        speed.append((method, rows))
        cards.append(
            Matrix(
                f"{method} · {group['player']} · {group['wins']} / 233",
                ["Order", "Item", "Moves"],
                moves,
            )
        )
    result["T3"] = Figure(
        "What would one more Speed point buy?",
        [
            Panel(
                method + " · ties broken",
                rows,
                0,
                max(4, 4 * ((max_ties + 3) // 4)),
                "",
                "Slower opponents before → after (+ties broken)",
            )
            for method, rows in speed
        ],
        f"The number beside each Pokémon is its Speed. Each bar counts opposing sets tied at that Speed, out of {len(radar['opponents']):,}. One extra point puts those sets behind it. This does not count extra battle wins.",
    )
    result["S3"] = Figure(
        "What did the last two winners bring?",
        cards,
        "The first Pokémon opens each battle. Each score counts wins against the same 233 practice opponents in the final round. These teams have different battle programs.",
    )
    audit = json.loads((RESULTS / "p11-player-audit.json").read_bytes())["totals"]
    panels = []
    for arm, label in (("evolution", "Extra rules"), ("control", "Basic rules")):
        a = audit[arm]
        n = a["races"]
        counts = (n - a["winner_other"], a["winner_other"] - a["winner_all"], a["winner_all"])
        panels.append(
            Panel(
                f"{label} · {n:,} winning entries",
                [
                    Row(name, 100 * c / n, f"{c:,}   ({c / n:.2%})")
                    for name, c in zip(
                        ("One program", "Two to four", "All five"), counts, strict=True
                    )
                ],
            )
        )
    result["T4"] = Figure(
        "How often did all five programs play the winning trio?",
        panels,
        "Count programs tried with each winning lineup against the same first 15 opponents. A win under one program says little about how the others would play that team.",
    )
    trials = json.loads((RESULTS / "p14.json").read_bytes())["results"]["contrasts"]
    rates = []
    changes = []
    for name, r in trials.items():
        a, b = [r[k] * 100 / r["games"] for k in ("stock", "alternative")]
        rates.append(Row(name, b, f"{a:.1f}% → {b:.1f}%", start=a))
        changes.append(
            Row(
                name,
                b - a,
                f"{b - a:+.1f}  [{100 * r['interval'][0]:.1f}, {100 * r['interval'][1]:.1f}]",
                interval=tuple(100 * n for n in r["interval"]),
            )
        )
    result["M1"] = Figure(
        "Did changing the lead’s moves help?",
        [
            Panel(
                "Win rate against the same trainers",
                rates,
                key="Open circle original · filled circle revised",
            ),
            Panel(
                "Gain in percentage points",
                changes,
                -25,
                25,
                "",
                "Lines show 95% intervals for the difference.",
            ),
        ],
        "Only the lead’s whole moveset changed. Teammates, items, stats and player stayed fixed. The positive intervals support these replacements on the sampled trainers. They do not identify the useful move or establish interaction between moves.",
    )
    return result
