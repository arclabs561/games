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
                f"All five scripts tried on {r['winner_all']:,} of {r['races']:,} winning rosters in round one",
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
                f"Median champion species count · {median(w['first']):g} → {median(w['last']):g}",
                f"First vs last 100 generations · {len(w['last'])} seeds",
            ]
        )
    for k, r in v["mating"].items():
        rows["S9"].append(
            [k, f"{r['points']:+.2f} percentage points across {r['pairs']:,} eligible pairs"]
        )
    moves = result("p14.json")
    for n, r in moves["results"]["contrasts"].items():
        rows["M1"].append(
            [
                n + " · " + f"{r['stock'] / r['games']:.1%} → {r['alternative'] / r['games']:.1%}",
                "Original · " + " / ".join(moves["teams"][n][0]["moves"]),
                "Revised · " + " / ".join(moves["teams"][n + " revised"][0]["moves"]),
                f"{r['games']:,} matched encounters · 95% interval for gain {r['interval'][0] * 100:.1f} to {r['interval'][1] * 100:.1f} points",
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
    return rows
