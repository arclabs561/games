"""Measure which P11 options reached battle and how often each was used."""

import argparse
import base64
import csv
import json
from math import comb, perm
from pathlib import Path

import matplotlib.style
import numpy as np
from matplotlib.ticker import PercentFormatter

from pokemon.frontier_style import CREAM, INK, MINT, PAPER, VIOLET, Screen
from pokemon.mating import PREFERENCES, RATES
from pokemon.overnight import GOALS, ITEMS, TM, Box
from pokemon.scale_coverage import ARMS, COLORS, entrants, extract
from pokemon.stat_goals import STATS
from pokemon.tower import POLICIES

PLAYERS = (*POLICIES, "tactical-safe", "tactical-bold")

MOVES = ("", *TM.values())
POSITIONS = ("Lead", "Second", "Third")
TRAINING = tuple(
    " / ".join(stat.upper() + (f" {target}" if target else "") for stat, target in goal)
    for goal in GOALS
)
# Three (species, goal, item, move) groups plus a policy. Survivor traits are
# separate, since new proposals and returning parents have different lifetimes.
WIDTH = 64 * 13 + 32 * 2


def encode(payload, ids, step):
    extract(payload, ids, step)
    data = bytearray()
    for race in payload["races"]:
        for team in race["entrants"]:
            for name, g, item, move in team[:3]:
                if not 0 <= g < len(GOALS):
                    raise ValueError("Unknown training goal")
                data.extend((ids[name], g, ITEMS.index(item), MOVES.index(move)))
            data.append(PLAYERS.index(team[3]))
        if len(race["traits"]) != 32:
            raise ValueError("Missing survivor traits")
        for _, pref, rate, _ in race["traits"]:
            data.extend((PREFERENCES.index(pref), RATES.index(rate)))
    return bytes(data)


def domain(box):
    """Map raw goal choices to realized EV allocations for the fixed specimen."""
    ev_ids = []
    moves = []
    for name in box.names:
        unique = {}
        row = []
        for goal in range(len(GOALS)):
            evs = box.materialize((name, goal, "", ""))[0]["evs"]
            key = tuple(evs[k] for k in STATS)
            row.append(unique.setdefault(key, len(unique)))
        ev_ids.append(row)
        moves.append([m in box.available[name] for m in MOVES])
    return np.array(ev_ids), np.array(moves)


def count(index, values, n, k):
    return np.bincount(index * k + values, minlength=n * k).reshape(n, k)


def team_space(weights, items, policies):
    """Sum the products over ordered distinct species, then assign held items."""
    values = list(map(int, weights))
    s = sum(values)
    distinct = s**3 - 3 * s * sum(v**2 for v in values) + 2 * sum(v**3 for v in values)
    # Choose occupied slots and assign different nonempty items to each.
    assignments = sum(comb(3, k) * perm(items, k) for k in range(4))
    return distinct * assignments * policies


def discoveries(keys, size, per_step):
    first = np.full(size, len(keys) // per_step, dtype=np.int32)
    np.minimum.at(first, keys, np.arange(len(keys), dtype=np.int32) // per_step)
    return np.bincount(first, minlength=len(keys) // per_step + 1)[:-1].cumsum().tolist()


def summarize(block, domain_data, arms=1):
    ev_ids, allowed = domain_data
    n = len(ev_ids)
    teams = block[:, : 64 * 13].reshape(-1, 13).astype(np.int32)
    traits = block[:, 64 * 13 :].reshape(-1, 2)
    members = teams[:, :12].reshape(-1, 4)
    species, goal, item, move = members.T
    if not np.all(allowed[species, move]):
        raise ValueError("Ineligible move option")
    slots = item.reshape(-1, 3)
    for a, b in ((0, 1), (1, 2), (0, 2)):
        if np.any((slots[:, a] != 0) & (slots[:, a] == slots[:, b])):
            raise ValueError("Duplicate held item")
    player = teams[:, 12]
    realized = ev_ids[species, goal]
    frequencies = {
        "Position": count(species, np.arange(len(species)) % 3, n, 3),
        "Items": count(species, item, n, len(ITEMS)),
        "Moves": count(species, move, n, len(MOVES)),
        "Training": count(species, goal, n, len(GOALS)),
        "Player": count(species, np.repeat(player, 3), n, len(PLAYERS)),
        "EV allocation": count(species, realized, n, len(GOALS)),
    }
    choices = allowed.sum(axis=1)
    allocations = ev_ids.max(axis=1) + 1

    def builds(ids):
        key = (ids * len(ITEMS) + item) * len(MOVES) + move
        return (count(species, key, n, len(GOALS) * len(ITEMS) * len(MOVES)) > 0).sum(axis=1)

    full = builds(realized)
    possible = allocations * len(ITEMS) * choices
    coverage = {
        key: [
            int(np.count_nonzero(matrix)),
            int(
                choices.sum()
                if key == "Moves"
                else allocations.sum()
                if key == "EV allocation"
                else matrix.size
            ),
        ]
        for key, matrix in frequencies.items()
    }
    coverage["Raw member"] = [int(builds(goal).sum()), int(choices.sum() * len(GOALS) * len(ITEMS))]
    coverage["Realized member"] = [int(full.sum()), int(possible.sum())]
    radix = n * len(GOALS) * len(ITEMS) * len(MOVES)
    member_code = ((species * len(GOALS) + realized) * len(ITEMS) + item) * len(MOVES) + move
    a, b, c = member_code.reshape(-1, 3).T
    team_code = ((a * radix + b) * radix + c) * len(PLAYERS) + player
    coverage["Complete team"] = [
        int(np.unique(team_code).size),
        team_space(choices * allocations, len(ITEMS) - 1, len(PLAYERS)),
    ]
    curves = {}
    for name, values, width in (
        ("Position", np.arange(len(species)) % 3, 3),
        ("Training", goal, len(GOALS)),
        ("Items", item, len(ITEMS)),
        ("Moves", move, len(MOVES)),
        ("Player", np.repeat(player, 3), len(PLAYERS)),
        ("Realized member", member_code, radix // n),
    ):
        keys = values if name == "Realized member" else species * width + values
        curves[name] = discoveries(keys, n * width, 192 * arms)
        if curves[name][-1] != coverage[name][0]:
            raise ValueError("Discovery totals disagree")
    totals = {
        k: v.sum(axis=0).tolist()
        for k, v in frequencies.items()
        if k not in ("EV allocation", "Player")
    }
    totals.update(
        {
            "Player": np.bincount(player, minlength=len(PLAYERS)).tolist(),
            "Preference": np.bincount(traits[:, 0], minlength=len(PREFERENCES)).tolist(),
            "Mutation rate": np.bincount(traits[:, 1], minlength=len(RATES)).tolist(),
        }
    )
    return (
        dict(coverage=coverage, totals=totals, teams=len(teams), curves=curves),
        frequencies,
        full,
        possible,
    )


def report(box, raw, art):
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 2, WIDTH)
    domain_data = domain(box)
    labels = {
        "Items": [i or "No item" for i in ITEMS],
        "Moves": [m or "Stock" for m in MOVES],
        "Training": TRAINING,
        "Position": POSITIONS,
        "Player": PLAYERS,
        "Preference": PREFERENCES,
        "Mutation rate": [f"{r:.0%}" for r in RATES],
    }
    records: list[dict] = []
    for name in box.names:
        mon = box.stock[name]
        path = art / f"{box.info[name]['num']}.png"
        portrait = (
            "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
            if path.is_file()
            else ""
        )
        records.append(
            dict(
                name=name,
                portrait=portrait,
                nature=mon["nature"],
                ability=mon["ability"],
                ivs=[mon["ivs"][k] for k in STATS],
                arms={},
            )
        )
    summary = {}
    for arm, block in zip(
        ARMS, (blocks.reshape(-1, WIDTH), blocks[:, 0], blocks[:, 1]), strict=True
    ):
        stats, freq, seen, possible = summarize(block, domain_data, 2 if arm == "Combined" else 1)
        summary[arm] = stats
        for i, record in enumerate(records):
            choices = {
                k: {
                    label: int(freq[k][i, j])
                    for j, label in enumerate(labels[k])
                    if k != "Moves" or domain_data[1][i, j]
                }
                for k in ("Items", "Moves", "Training", "Position", "Player")
            }
            record["arms"][arm] = dict(
                entries=sum(choices["Items"].values()),
                teams=stats["teams"],
                builds=[int(seen[i]), int(possible[i])],
                choices=choices,
            )
    return dict(steps=len(blocks), species=records, labels=labels, arms=summary)


def draw(data):
    page = Screen("SEARCH DEPTH", f"STUDY 11   /   {data['steps']:,} PAIRED GENERATIONS", 900)
    page.text(24, 94, "BATTLE-EVALUATED OPTIONS   /   209 SPECIES", 12, CREAM)
    page.panel(16, 123, 1168, 490)
    page.pixel(44, 150, "OPTIONS TRIED BY SPECIES", 3, INK)
    for j, arm in enumerate(ARMS):
        page.text(640 + 205 * j, 162, arm.upper(), 12, COLORS[j], "center")
    keys = (
        "Position",
        "Items",
        "Moves",
        "Training",
        "EV allocation",
        "Player",
        "Raw member",
        "Realized member",
    )
    titles = (
        "Team position",
        "Held item",
        "Move option",
        "Training goal",
        "Distinct EV spread",
        "Player policy",
        "Build by goal",
        "Build by EV spread",
    )
    for i, (key, title) in enumerate(zip(keys, titles, strict=True)):
        y = 208 + i * 49
        if i % 2 == 0:
            page.rect(30, y - 21, 1140, 44, "#dfeee6")
        page.text(45, y, title, 12)
        a, b = data["arms"]["Combined"]["coverage"][key]
        page.text(510, y, f"{a:,} / {b:,}", 11, INK, "right")
        for j, arm in enumerate(ARMS):
            value = data["arms"][arm]["coverage"][key][0] / b
            x = 548 + j * 205
            page.rect(x, y - 5, 102, 12, "#bbcecb")
            page.rect(x, y - 5, round(value * 102), 12, COLORS[j])
            label = "<100%" if 0.9995 <= value < 1 else f"{value:.1%}"
            page.text(x + 184, y, label, 11, COLORS[j], "right")
    page.panel(16, 628, 1168, 203)
    page.pixel(44, 654, "FULL TEAMS", 3, INK)
    observed, possible = data["arms"]["Combined"]["coverage"]["Complete team"]
    page.text(
        1150,
        666,
        f"{observed:,} / {possible:,}     {100 * observed / possible:.3g}%",
        12,
        VIOLET,
        "right",
    )
    for i, line in enumerate(
        (
            "A full team is three distinct species in order, their builds and a player. Nonempty items cannot repeat.",
            "A member build combines species, item, move choice and training. Counts at left combine both searches.",
            "Distinct goals can produce identical EVs. The final row counts each resulting build once.",
            "The move pool includes the original set and compatible substitutions from four TMs.",
        )
    ):
        page.text(44, 703 + i * 31, line, 11, INK, bold=False)
    page.text(
        600,
        863,
        "Fixed during selection    /    Level 50    •    One nature, ability and IV spread per species",
        11,
        MINT,
        "center",
    )
    return page.finish()


def usage(data):
    page = Screen("CHOICE FREQUENCY", f"STUDY 11   /   {data['steps']:,} PAIRED GENERATIONS", 1080)
    page.text(25, 96, "ALL ENTRIES   /   INCLUDES RETURNING PARENTS", 12, CREAM)
    for j, arm in enumerate(ARMS[1:]):
        page.rect(780 + j * 206, 79, 184, 30, PAPER)
        page.text(872 + j * 206, 94, arm.upper(), 11, COLORS[j + 1], "center")
    for idx, (key, title, unit) in enumerate(
        [
            ("Items", "HELD ITEMS", "members"),
            ("Training", "EV GOALS", "members"),
            ("Moves", "MOVE OPTIONS", "members"),
            ("Player", "PLAYERS", "teams"),
            ("Preference", "MATE PREFERENCE", "enhanced survivors"),
            ("Mutation rate", "MUTATION RATE", "enhanced survivors"),
        ]
    ):
        x = 18 + 588 * (idx % 2)
        y = (126, 486, 770)[idx // 2]
        page.panel(x, y, 576, (351, 275, 246)[idx // 2])
        page.pixel(x + 22, y + 23, title, 3, INK)
        page.text(x + 22, y + 65, "Share of " + unit, 10)
        for i, label in enumerate(data["labels"][key]):
            yy = y + 99 + i * (30 if idx < 2 else 33 if idx < 4 else 29)
            page.text(x + 22, yy, label, 10)
            for j, arm in enumerate(ARMS[1:] if idx < 4 else ARMS[1:2]):
                vals = data["arms"][arm]["totals"][key]
                pct = vals[i] / sum(vals)
                xx = x + 248 + j * 151
                page.rect(xx, yy - 5, 72, 11, "#cedfd8")
                page.rect(xx, yy - 5, round(pct * 72), 11, COLORS[j + 1])
                page.text(xx + 143, yy, f"{pct:.1%}", 10, COLORS[j + 1], "right")
    page.text(
        600,
        1047,
        "Only enhanced evolution uses mate preferences and inherited mutation rates. Rates apply after mating.",
        10,
        MINT,
        "center",
    )
    return page.finish()


def trends(data):
    page = Screen("EXPLORATION", f"STUDY 11   /   {data['steps']:,} PAIRED GENERATIONS", 1000)
    page.text(24, 96, "SHARE OF SPECIES OPTIONS SEEN IN BATTLE", 12, CREAM)
    for j, arm in enumerate(ARMS):
        page.rect(642 + 178 * j, 79, 158, 31, PAPER)
        page.text(721 + 178 * j, 94, arm.upper(), 11, COLORS[j], "center")
    for idx, (key, title) in enumerate(
        [
            ("Position", "POSITION"),
            ("Items", "HELD ITEM"),
            ("Moves", "MOVE OPTION"),
            ("Training", "TRAINING GOAL"),
            ("Player", "PLAYER POLICY"),
            ("Realized member", "MEMBER BUILD"),
        ]
    ):
        x = 18 + 588 * (idx % 2)
        y = 122 + 276 * (idx // 2)
        page.panel(x, y, 576, 268)
        page.pixel(x + 25, y + 23, title, 3, INK)
        ax = page.chart(x + 74, y + 70, 460, 154)
        for j, arm in enumerate(ARMS):
            stats = data["arms"][arm]
            size = stats["coverage"][key][1]
            vals = np.array(stats["curves"][key]) / size
            ax.plot(range(1, len(vals) + 1), vals, color=COLORS[j], lw=2, ls=("-", "--", ":")[j])
        ax.set_ylim(0, 1.04)
        ax.set_xscale("log")
        ax.set_xlim(1, max(data["steps"], 2))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    page.text(
        600,
        971,
        "Horizontal axis   /   Completed paired generations on a logarithmic scale",
        11,
        MINT,
        "center",
    )
    return page.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "run", "art", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--steps", type=int, help="Report a fixed prefix of completed paired generations"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    box = Box(args.root, True)
    if tuple(box.policies) != PLAYERS:
        raise ValueError("Policy mismatch")
    names, raw = entrants(
        args.run, args.out, encode=encode, stride=2 * WIDTH, namespace="builds-v1-"
    )
    if names != box.names:
        raise ValueError("Species mismatch")
    if args.steps is not None:
        if not 0 < args.steps <= len(raw) // (2 * WIDTH):
            parser.error("Prefix must select completed paired generations")
        raw = raw[: args.steps * 2 * WIDTH]
    data = report(box, raw, args.art)
    out = args.out
    print(data["steps"], data["arms"]["Combined"]["coverage"], flush=True)
    with matplotlib.style.context("default"):
        for name, fn in (("variables", draw), ("frequency", usage), ("discovery", trends)):
            fn(data).savefig(out / (name + ".part"), format="png", dpi=120)
            (out / (name + ".part")).replace(out / (name + ".png"))
    with (out / "variables.part").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "step",
                "species",
                "arm",
                "variable",
                "option",
                "count",
                "species_entries",
                "total_teams",
                "distinct_builds",
                "possible_builds",
            ]
        )
        for row in data["species"]:
            for arm, entry in row["arms"].items():
                for key, options in entry["choices"].items():
                    for label, n in options.items():
                        w.writerow(
                            [
                                data["steps"],
                                row["name"],
                                arm,
                                key,
                                label,
                                n,
                                entry["entries"],
                                entry["teams"],
                                *entry["builds"],
                            ]
                        )
    (out / "variables.part").replace(out / "variables.csv")
    summary = dict(
        steps=data["steps"],
        arms={
            arm: {k: v for k, v in stats.items() if k != "curves"}
            for arm, stats in data["arms"].items()
        },
    )
    (out / "variables.part").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "variables.part").replace(out / "variables.json")
    template = Path(__file__).with_name("variable_view.html").read_text()
    html = template.replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
    (out / "variables.part").write_text(html)
    (out / "variables.part").replace(out / "variables.html")


if __name__ == "__main__":
    main()
