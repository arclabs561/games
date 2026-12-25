"""Phone-sized numerical evidence for the legacy figures at final publication."""

import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent


def readings(out):
    def read(name):
        return json.loads((out / name).read_bytes())

    def result(name):
        return json.loads((HERE / "results" / name).read_bytes())

    radar = read("radar.json")
    sets = {row["name"]: row for row in radar["species"]}
    rows = {"T3": [], "T4": [], "S2": [], "S4": [], "S8": [], "S9": [], "M1": [], "H1": []}
    for j, group in enumerate(radar["teams"]):
        arm = group["arm"]
        rows[f"T{j + 1}"] = []
        for mon in group["members"]:
            name = mon["name"]
            build = sets[name]["builds"][mon["goal"]]
            speed = build["stats"][-1]
            slower = sum(o["speed"] < speed for o in radar["opponents"])
            tied = sum(o["speed"] == speed for o in radar["opponents"])
            rows[f"T{j + 1}"].append(
                [
                    name + " · " + mon["item"],
                    " / ".join(mon["moves"]),
                    "EVs "
                    + " · ".join(
                        f"{k} {v}" for k, v in zip(radar["axes"], build["evs"], strict=True) if v
                    ),
                ]
            )
            rows["T3"].append(
                [
                    f"{arm} · {name} · Speed {speed}",
                    f"Outspeeds {slower} of {len(radar['opponents'])} templates · {tied} tied",
                ]
            )
    v = read("variety.json")
    for a, label in [("evolution", "Enhanced"), ("control", "Control")]:
        r = result("p11-player-audit.json")["totals"][a]
        rows["T4"].append(
            [
                label,
                f"We tried all five battle programs on {r['winner_all']:,} of {r['races']:,} winning rosters in round one",
            ]
        )
        f = read("funnel.json")["aggregate"][a]
        rows["S2"].append(
            [
                label,
                f"{f['tied_cutoffs_by_round'][0]:,} of {f['generations']:,} first cuts split a tie.",
            ]
        )
        c = result("p11-selection-audit.json")["totals"][a]
        rows["S4"].append([label, f"{c['caps']:,} of {c['games']:,} battles hit the turn cap."])
        w = v[a]["windows"]
        rows["S8"].append(
            [
                label,
                f"Median number of species on winning teams · {median(w['first']):g} → {median(w['last']):g}",
                f"First vs last 100 rounds · {len(w['last'])} seeds",
            ]
        )
    for k, label in (
        ("predict", "Best predicted trio"),
        ("near", "Similar wins and losses"),
        ("cover", "Beat teams we lost to"),
        ("far", "Different wins and losses"),
        ("random", "Random vs. random"),
    ):
        r = v["mating"][k]
        rows["S9"].append(
            [
                f"{label} · {r['points']:+.3f} percentage points",
                f"{r['preferred']:,} wins vs. {r['alternative']:,} at random in {15 * r['pairs']:,} battles each ({r['pairs']:,} pairs).",
            ]
        )
    moves = result("p14.json")
    for n, r in moves["results"]["contrasts"].items():
        rows["M1"].append(
            [
                n + " · " + f"{r['stock'] / r['games']:.1%} → {r['alternative'] / r['games']:.1%}",
                "Original · " + " / ".join(moves["teams"][n][0]["moves"]),
                "Revised · " + " / ".join(moves["teams"][n + " revised"][0]["moves"]),
                f"{r['games']:,} matched encounters · 95% interval for gain {r['interval'][0] * 100:.1f} to {r['interval'][1] * 100:.1f} percentage points",
            ]
        )
    for r in result("width-summary.json"):
        if r["budget"] == 2048:
            rows["H1"].append(
                [
                    f"Width {r['width']}" if r["width"] else "Random",
                    f"{r['fresh']} wins in 280 fresh games",
                ]
            )
    tower = result("tower.json")
    rows["H2"] = []
    for level, section in tower["levels"].items():
        searches = section["searches"]
        games = len(tower["panels"]["test"]) * len(searches)
        original = sum(r["test"]["founder_base"]["wins"] for r in searches)
        new_player = sum(r["test"]["founder_chosen"]["wins"] for r in searches)
        new_trio = sum(r["test"]["selected_base"]["wins"] for r in searches)
        selected = sum(r["test"]["selected_chosen"]["wins"] for r in searches)
        lo, hi = section["interval"]
        rows["H2"].append(
            [
                f"Level {level} · wins out of {games} battles across {len(searches)} runs",
                f"Starting trio · original player {original} → selected player {new_player} ({new_player - original:+d})",
                f"Selected trio · original player {new_trio} → selected player {selected} ({selected - new_trio:+d})",
                f"Choosing team and player together gave {selected - original:+d} wins over the starting pair. "
                f"The 95% interval for that difference runs from {100 * lo:+.1f} to {100 * hi:+.1f} percentage points.",
            ]
        )
    dome = result("dome.json")
    evolved, random = (dome["test"][dome["history"][-1][k]] for k in ("evo", "random"))
    lo, hi = result("dome-summary.json")["interval"]
    rows["H3"] = [
        [
            f"Fresh wins · evolved {sum(evolved)}/{len(evolved)} · random {sum(random)}/{len(random)}",
            f"95% interval for evolved minus random {100 * lo:+.1f} to {100 * hi:+.1f} percentage points",
            "One run per method. The interval resamples opposing trios.",
        ]
    ]
    paired = list(zip(evolved, random, strict=True))
    only_evolved = sum(a == 1 and b == 0 for a, b in paired)
    only_random = sum(a == 0 and b == 1 for a, b in paired)
    rows["H4"] = [
        [
            f"Evolved alone won {only_evolved} · random alone won {only_random}",
            f"{len(paired)} paired comparisons · Each of the two registered trios per roster faced all {len(dome['held'])} opposing trios.",
        ]
    ]
    audit = result("dome-audit.json")
    scout = result("dome-scout.json")
    rows["H5"] = [
        [
            "Opening damage audit",
            f"{audit['dominated']:,} of {audit['opening']:,} choices had another move predicted to deal more damage.",
        ],
        [
            "How far off was the prediction, on average?",
            f"Guessing the same average for every team missed by {scout['errors']['mean']['mae']:.2f} wins out of {len(dome['train'])}. "
            f"A model fitted to team features (Ridge) missed by {scout['errors']['ridge']['mae']:.2f}.",
            f"We divided {scout['rows']} entries into {len(scout['fold_indices'])} groups and predicted each group from the others. "
            f"All orders of each of the {scout['groups']} species trios stayed together.",
        ],
    ]
    for key, name in [("H6", "duel.json"), ("H7", "singles.json")]:
        study = result(name)
        games = len(study["panels"]["test"])
        rows[key] = []
        for width in (16, 64, 0):
            scores = [
                t["checkpoints"][-1]["test"]["wins"] for t in study["trials"] if t["width"] == width
            ]
            rows[key].append(
                [
                    f"Width {width}" if width else "Random",
                    f"{sum(scores)}/{games * len(scores)} fresh wins across {len(scores)} searches · {min(scores)}–{max(scores)} of {games} per search",
                ]
            )
        lo, hi = study["interval"]
        rows[key].append(
            [
                "Width 64 minus width 16",
                f"Paired 95% interval {100 * lo:+.1f} to {100 * hi:+.1f} percentage points",
            ]
        )
    benchmark = out.parent / "scale/benchmark.json"
    if benchmark.exists():
        timing = json.loads(benchmark.read_bytes())
        choices = sorted(timing["choices"], key=lambda r: -r["median"])[:2]
        rows["P1"] = []
        for choice in choices:
            schedule = (
                "fixed partitions"
                if choice["schedule"] == "static"
                else f"queue of about {choice['schedule']} games"
            )
            rows["P1"].append(
                [
                    f"{choice['workers']} workers · {schedule}",
                    f"Median {choice['median']:,.0f} battles/second · {len(choice['rates'])} timed passes",
                    f"Range {min(choice['rates']):,.0f}–{max(choice['rates']):,.0f} battles/second",
                ]
            )
    return rows
