"""Plot fixed-scale, level-50 stat profiles from an archived paired race."""

import argparse
import base64
import json
from collections import Counter
from math import cos, pi, sin
from pathlib import Path

from pokemon.frontier_style import CREAM, GREEN, INK, MINT, ORANGE, VIOLET, Screen
from pokemon.overnight import GOALS, Box
from pokemon.scale_audit import ARMS, read_step, verify
from pokemon.scale_variables import TRAINING
from pokemon.stat_goals import STATS, stat_value

AXES = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")


def vector(values):
    return [values[k] for k in STATS]


def profile(box, name, art):
    stock = box.stock[name]
    verify(stock["level"] == 50, "Wrong level")

    def calculate(k, e):
        return stat_value(k, box.info[name]["base"][k], stock["ivs"][k], e, 50, stock["nature"])

    untrained = [calculate(k, 0) for k in STATS]
    builds = []
    for g in range(len(GOALS)):
        mon, stats = box.materialize((name, g, "", ""))
        ev = vector(mon["evs"])
        verify(sum(ev) <= 508 and all(0 <= v <= 252 and v % 4 == 0 for v in ev), "EV allocation")
        verify(vector(stats) == [calculate(k, mon["evs"][k]) for k in STATS], "Stat mismatch")
        # Coordinate-wise bounds only. Different axes may require the same unused EVs.
        remaining = 508 - sum(ev)
        possible = [calculate(k, min(252, mon["evs"][k] + remaining)) - stats[k] for k in STATS]
        builds.append(dict(stats=vector(stats), evs=ev, extra=possible))
    image = art / f"{box.info[name]['num']}.png"
    portrait = (
        "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
        if image.exists()
        else ""
    )
    return dict(
        name=name,
        nature=stock["nature"],
        ability=stock["ability"],
        ivs=vector(stock["ivs"]),
        untrained=untrained,
        builds=builds,
        portrait=portrait,
    )


def normalized(values, denoms):
    if (
        len(values) != 6
        or len(denoms) != 6
        or any(not 0 <= v <= d or d <= 0 for v, d in zip(values, denoms, strict=True))
    ):
        raise ValueError("Invalid radial scale")
    return [v / d for v, d in zip(values, denoms, strict=True)]


def dataset(box, run, step, art):
    species = [profile(box, n, art) for n in box.names]
    ceilings = [max(b["stats"][i] for s in species for b in s["builds"]) for i in range(6)]
    teams = []
    payload = read_step(run / "checkpoints", step)
    for i, race in enumerate(payload["races"]):
        verify(
            step == (race["seed"] - 1) * 1000 + race["generation"] and race["arm"] == ARMS[i],
            "Race mismatch",
        )
        team = race["champion"]
        members = []
        for gene in team[:3]:
            mon, _ = box.materialize(gene)
            members.append(
                dict(name=gene[0], goal=gene[1], item=gene[2] or "No item", moves=mon["moves"])
            )
        teams.append(
            dict(
                arm=("Enhanced", "Baseline")[i], player=team[3], members=members, wins=race["wins"]
            )
        )
    verify(len(teams) == 2, "Incomplete pair")
    return dict(
        step=step, axes=AXES, ceilings=ceilings, goals=TRAINING, species=species, teams=teams
    )


def radar(page, x, y, values, denoms, color):
    radii = normalized(values, denoms)
    ax = page.fig.add_axes((x / 1200, 1 - (y + 245) / page.h, 298 / 1200, 245 / page.h))
    ax.set_xlim(-149, 149)
    ax.set_ylim(-122.5, 122.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    coords = [(sin(i * pi / 3), cos(i * pi / 3)) for i in range(6)]

    def outline(norms):
        points = [(a * 82 * r, b * 82 * r) for (a, b), r in zip(coords, norms, strict=True)]
        return list(zip(*points, points[0], strict=True))

    for level in (0.25, 0.5, 0.75, 1):
        ax.plot(*outline([level] * 6), color="#9fbfbc" if level == 1 else "#c5dad0", lw=1)
    for (a, b), label, v in zip(coords, AXES, values, strict=True):
        ax.plot([0, a * 82], [0, b * 82], color="#b2cbc2", lw=0.8)
        ax.text(
            a * 124,
            b * 102,
            f"{label} {v}",
            ha="center",
            va="center",
            fontsize=9.4,
            fontfamily="DejaVu Sans Mono",
            color=INK,
            weight="bold",
        )
    xs, ys = outline(radii)
    ax.fill(xs, ys, color=color, alpha=0.17)
    ax.plot(xs, ys, color=color, lw=2, marker="o", ms=4)


def draw(data, i):
    team = data["teams"][i]
    lookup = {s["name"]: s for s in data["species"]}
    seed, g = divmod(data["step"] - 1, 1000)
    page = Screen("TRAINING PROFILE", f"LV 50   /   SEED {seed + 1:02}   /   GEN {g + 1:04}", 1030)
    page.text(
        26,
        93,
        f"{team['arm'].upper()}   /   {team['player'].upper()}   /   {team['wins']} OF 233 IN SELECTION",
        12,
        MINT,
    )
    for j, (title, color) in enumerate(
        zip(("STATS", "IVS", "EVS"), (GREEN, VIOLET, ORANGE), strict=True)
    ):
        page.text(424 + 300 * j, 130, title, 14, CREAM, "center")
        page.rect(348 + 300 * j, 147, 152, 5, color)
    for r, member in enumerate(team["members"]):
        s = lookup[member["name"]]
        b = s["builds"][member["goal"]]
        y = 162 + 259 * r
        page.panel(16, y, 1168, 254)
        page.rect(29, y + 12, 242, 230, "#daf4e9")
        page.text(48, y + 40, s["name"].upper(), 16)
        page.text(48, y + 73, s["nature"], 11)
        page.text(48, y + 100, s["ability"], 11)
        page.text(48, y + 127, member["item"], 11)
        page.text(48, y + 155, TRAINING[member["goal"]], 10, VIOLET)
        if member["goal"] in (4, 5) and b["stats"][5] < 121:
            page.text(48, y + 178, "Speed target missed", 10, ORANGE)
        page.text(48, y + 211, f"{sum(b['evs'])} / 508 EVs", 11, ORANGE)
        for j, (values, maxima, c) in enumerate(
            (
                (b["stats"], data["ceilings"], GREEN),
                (s["ivs"], [31] * 6, VIOLET),
                (b["evs"], [252] * 6, ORANGE),
            )
        ):
            radar(page, 275 + 300 * j, y + 4, values, maxima, c)
    page.text(
        26,
        962,
        "Outer ring   /   Stats  "
        + "   ".join(f"{a} {m}" for a, m in zip(AXES, data["ceilings"], strict=True))
        + "    /    IV 31    /    EV 252",
        10,
        CREAM,
    )
    page.text(
        26,
        999,
        "Raw labels   •   Rings every 25%   •   Stat maxima across 209 specimens and 8 goals   •   Area is not a score",
        10,
        MINT,
    )
    return page.finish()


def audit(box, run, art):
    shed = profile(box, "Shedinja", art)
    full = [s for n in box.names for s in profile(box, n, art)["builds"]]
    rows = Counter()
    seen = set()
    for line in (run / "races.jsonl").read_text().splitlines()[:10000]:
        race = json.loads(line)
        verify(1 <= race["seed"] <= 5 and race["arm"] in ARMS, "Selection prefix")
        seen.add((race["seed"], race["generation"], race["arm"]))
        rows["champions"] += 1
        for name, goal, item, _ in race["champion"][:3]:
            if name == "Shedinja":
                rows["shedinja"] += 1
                b = shed["builds"][goal]
                rows["shedinja_more_speed"] += int(b["extra"][5] > 0)
                rows["shedinja_healing_item"] += int(
                    item in ("Shell Bell", "Leftovers", "Sitrus Berry")
                )
                rows["shedinja_spa"] += int(b["evs"][3] > 0)
            if name in ("Wobbuffet", "Wynaut") and item == "Choice Band":
                rows["counter_choice_band"] += 1
    verify(
        seen == {(s, g, a) for s in range(1, 6) for g in range(1, 1001) for a in ARMS},
        "Five seeds required",
    )
    return dict(
        seeds=[1, 2, 3, 4, 5],
        counts=rows,
        goals=len(full),
        with_possible_gain=sum(any(b["extra"]) for b in full),
        shedinja=shed["builds"],
    )


def speed_table(root):
    """One observation per distinct eligible (template ID, fixed IV) in the late trainer pools."""
    import re

    from pokemon.tower_catalog import catalog, clean

    templates, pools = catalog(root)
    source = clean(root / "src/data/pokemon/species_info.h")
    speed = {
        n: int(v)
        for n, v in re.findall(r"\[SPECIES_(\w+)\]\s*=\s*\{[^}]*?\.baseSpeed\s*=\s*(\d+)", source)
    }
    table = []
    for idx, iv in sorted(
        {
            (idx, 21 if t < 220 else 31)
            for t, pool in pools.items()
            if 200 <= t < 300
            for idx in pool
            if idx <= 849
        }
    ):
        m = templates[idx]
        value = stat_value("spe", speed[m["species"]], iv, m["evs"]["spe"], 50, m["nature"].title())
        table.append(dict(template=idx, iv=iv, name=m["species"], speed=value))
    return table


def speed_plot(data, table):
    page = Screen("SPEED TIERS", f"LV 50   /   {len(table)} OPPONENT SETS", 800)
    page.text(
        24,
        94,
        "LATE TOWER TRAINERS   /   DISTINCT TEMPLATE AND IV PAIRS   /   UNMODIFIED ORDER",
        11,
        MINT,
    )
    lookup = {s["name"]: s for s in data["species"]}
    page.panel(16, 122, 1168, 536)
    for j, (label, c) in enumerate([("Faster", GREEN), ("Tied", VIOLET), ("Slower", ORANGE)]):
        page.rect(473 + 194 * j, 155, 18, 18, c)
        page.text(503 + 194 * j, 164, label, 11)
    page.text(44, 165, "MEMBER       SPEED", 12)
    for i, team in enumerate(data["teams"]):
        page.text(
            45, 212 + 213 * i, team["arm"].upper() + "   /   " + team["player"].upper(), 11, VIOLET
        )
        for j, member in enumerate(team["members"]):
            s = lookup[member["name"]]
            value = s["builds"][member["goal"]]["stats"][5]
            y = 255 + 213 * i + j * 57
            page.text(44, y, member["name"], 12)
            page.text(208, y, value, 13, INK, "right")
            faster = sum(value > t["speed"] for t in table)
            tied = sum(value == t["speed"] for t in table)
            left = 238
            for k, (n, c) in enumerate(
                zip(
                    (faster, tied, len(table) - faster - tied), (GREEN, VIOLET, ORANGE), strict=True
                )
            ):
                w = round(n * 632 / len(table))
                page.rect(left, y - 12, w, 24, c)
                left += w
                page.text(957 + k * 85, y, n, 12, c, "right")
    page.text(
        26,
        697,
        "Read from your Pokémon’s side. Counts follow the bar colors. Each set counts once, regardless of frequency.",
        10,
        CREAM,
    )
    page.text(
        26,
        732,
        "Trainer IDs 200–299. Excludes status, priority, items, weather and boosts. Speed ties stay separate.",
        10,
        CREAM,
    )
    page.text(
        26,
        768,
        "Reference only   /   These are Emerald sets. Study 11 battles a separate archive of earlier winners.",
        10,
        MINT,
    )
    return page.finish()


def policy_plot(report):
    page = Screen("PLAYER EVIDENCE", "FIRST ROUND   /   SEEDS 1-5", 646)
    page.text(24, 94, "DID THE WINNING ROSTER FACE THE SAME PANEL UNDER ANOTHER SCRIPT?", 12, MINT)
    for j, arm in enumerate(ARMS):
        row = report["totals"][arm]
        x = 18 + 588 * j
        page.panel(x, 124, 576, 395)
        page.pixel(x + 25, 148, ("ENHANCED", "BASELINE")[j], 3, INK)
        total = row["races"]
        for k, (name, n) in enumerate(
            [
                ("One script only", total - row["winner_other"]),
                ("Two to four scripts", row["winner_other"] - row["winner_all"]),
                ("All five scripts", row["winner_all"]),
            ]
        ):
            y = 215 + k * 90
            page.text(x + 27, y, name, 12)
            page.text(x + 544, y, f"{n:,} / {total:,}   {n / total:.2%}", 11, INK, "right")
            page.rect(x + 27, y + 22, 515, 18, "#d4e6dc")
            page.rect(x + 27, y + 22, round(515 * n / total), 18, (ORANGE, VIOLET, GREEN)[k])
        page.text(x + 28, 480, f"Damage selected in {row['winner_damage']:,} races", 11)
    page.text(
        24,
        558,
        "Match on order, moves, EVs and items within the same arm and generation. Each panel contains 15 games.",
        10,
        CREAM,
    )
    page.text(
        24,
        602,
        "This is a coverage check. The optimizer chose the comparisons. It does not rank player skill.",
        11,
        MINT,
    )
    return page.finish()


def publish(base, root, step, box, save, write):
    out = base / "plot-review"
    data = dataset(box, base / "scale-run", step, base / "emerald-art")
    table = speed_table(root)
    here = Path(__file__).parent
    policy = json.loads((here / "results/p11-player-audit.json").read_bytes())
    template = (here / "radar_view.html").read_text()
    verify(template.count("__RADAR__") == 1, "Missing radar data placeholder")
    for i in range(2):
        save(draw(data, i), out / f"radar-{i}-{step}.png")
    save(speed_plot(data, table), out / f"speed-{step}.png")
    save(policy_plot(policy), out / "policy.png")
    write(
        out / "radar.html",
        template.replace(
            "__RADAR__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
        ),
    )
    for s in data["species"]:
        del s["portrait"]
    data["opponents"] = table
    write(out / "radar.json", json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "run", "art", "out"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    result = audit(Box(args.root, True), args.run, args.art)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["counts"], result["with_possible_gain"])
