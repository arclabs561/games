"""P16. Traded Gen III National Dex at Emerald Open Levels 60 and 100."""

import argparse
import gzip
import json
import random
import re
import signal
import subprocess
from pathlib import Path

from pokemon.emerald_pool import BANNED, PRET_COMMIT, name
from pokemon.emerald_probe import WORKER, identity, schedule
from pokemon.overnight import HERE, ask, atomic, dump, revision
from pokemon.p12_panel import TowerPanel, display
from pokemon.stat_goals import STATS
from pokemon.tower_catalog import clean

PAIR = ("Dragonite", "Tyranitar")
CORE = (855, 861)
LEVELS = (60, 100)


def dex(root):
    if revision(root) != PRET_COMMIT:
        raise ValueError("Unexpected Emerald revision")
    text = clean(root / "include/constants/pokedex.h").split("NATIONAL_DEX_NONE,", 1)[1]
    species = [
        name(v)
        for v in re.findall(r"NATIONAL_DEX_(\w+),", text.split("NATIONAL_DEX_DEOXYS,", 1)[0])
    ] + ["Deoxys"]
    banned = (
        clean(root / "src/frontier_util.c")
        .split("gFrontierBannedSpecies[] =", 1)[1]
        .split("};", 1)[0]
    )
    if (
        {name(v) for v in re.findall(r"SPECIES_(\w+)", banned)} != BANNED
        or len(species) != 386
        or len(set(species)) != 386
    ):
        raise ValueError("National Dex or ban list changed")
    return {n: i for i, n in enumerate(species, 1)}


def catalog(numbers, panel):
    builds = {}
    for i, mon in sorted(panel.sets.items()):
        n = name(mon["species"])
        rng = random.Random(f"P16-{numbers[n]}")
        choices, ratio = panel.species[mon["species"]]
        ability = rng.choice([v for v in choices if v != "NONE"])
        builds[i] = dict(
            species=n,
            level=60,
            ability=display(ability),
            nature=display(mon["nature"]),
            gender="N"
            if ratio == 255
            else "F"
            if ratio == 254 or rng.randrange(256) < ratio
            else "M",
            item="" if mon["item"] == "NONE" else display(mon["item"]),
            moves=[display(m) for m in mon["moves"] if m != "NONE"],
            evs=mon["evs"],
            ivs={k: rng.randrange(32) for k in STATS},
            happiness=0 if "FRUSTRATION" in mon["moves"] else 255,
        )
    if set(numbers) - BANNED != {m["species"] for m in builds.values()} or len(builds) != 882:
        raise ValueError("Incomplete Frontier pool")
    if tuple(builds[i]["species"] for i in CORE) != PAIR:
        raise ValueError("Wrong core")
    return builds


def partners(numbers, builds):
    items = {builds[i]["item"] for i in CORE}
    if len(items) != 2:
        raise ValueError("Duplicate core items")
    result = {}
    for n in numbers:
        if n in PAIR or n in BANNED:
            continue
        ids = sorted(i for i, m in builds.items() if m["species"] == n)
        selected = next((i for i in ids if builds[i]["item"] not in items), ids[0])
        result[n] = dict(template=selected, removed=builds[selected]["item"] in items)
    return result


def team(builds, row, level):
    group = [dict(builds[i], level=level) for i in (*CORE, row["template"])]
    if row["removed"]:
        group[-1]["item"] = ""
    items = [m["item"] for m in group if m["item"]]
    if len(set(items)) != len(items) or len({m["species"] for m in group}) != 3:
        raise ValueError("Item or species conflict")
    return group


def check(sim, builds):
    return json.loads(
        subprocess.check_output(
            ["node", str(HERE / "national.js"), str(sim.resolve())],
            input=dump(
                {
                    f"{level}-{i}": dict(m, level=level)
                    for level in LEVELS
                    for i, m in builds.items()
                }
            ),
            text=True,
        )
    )


def wilson(w, n):
    z = 1.95996398454
    c = (w + z * z / 2) / (n + z * z)
    h = z * (w * (1 - w / n) + z * z / 4) ** 0.5 / (n + z * z)
    return [c - h, c + h]


def run(root, sim, out):
    out.mkdir()
    numbers = dex(root)
    panel = TowerPanel(root, open_level=60)
    builds = catalog(numbers, panel)
    rows = partners(numbers, builds)
    flags = check(sim, builds)
    for row in rows.values():
        for level in LEVELS:
            team(builds, row, level)
    report: dict = dict(
        revision=revision(HERE),
        source=revision(root),
        engine=identity(sim)["compiled"],
        sim=revision(sim),
        numbers=numbers,
        core=CORE,
        builds=builds,
        flags=flags,
        rows=rows,
    )
    atomic(out / "manifest.json", report)
    games = caps = 0
    with (
        subprocess.Popen(
            ["node", str(WORKER), str(sim.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc,
        gzip.open(out / "records.jsonl.gz", "xt") as log,
    ):
        for label, size in [("screen", 64), ("test", 512)]:
            selected = list(rows) if label == "screen" else report["finalists"]
            encounters = schedule(panel, "P16-" + label, size)
            atomic(out / (label + ".json"), encounters)
            for level in LEVELS:
                for k, n in enumerate(selected):
                    lineup = team(builds, rows[n], level)
                    wins = 0
                    for start in range(0, size, 32):
                        if games + 32 > 72448 or (out / "STOP").exists():
                            raise RuntimeError("Budget or stop")
                        requests = [
                            dict(e, team=lineup, rival=[dict(m, level=level) for m in e["rival"]])
                            for e in encounters[start : start + 32]
                        ]
                        answers = ask(proc, dict(games=requests))
                        if len(answers) != 32 or any(
                            b["winner"] not in ("p1", "p2", "") for b in answers
                        ):
                            raise ValueError("Incomplete result")
                        print(dump([label, level, n, start, answers]), file=log)
                        games += 32
                        caps += sum(b["capped"] for b in answers)
                        wins += sum(b["winner"] == "p1" and not b["capped"] for b in answers)
                    rows[n].setdefault(label, {})[level] = wins
                    if k % 20 == 0:
                        print(label, level, k + 1, games, flush=True)
                atomic(out / f"{label}-{level}.json", rows)
            if label == "screen":
                ranking = {
                    level: sorted(rows, key=lambda n: (-rows[n]["screen"][level], numbers[n]))
                    for level in LEVELS
                }
                report["ranking"] = ranking
                report["finalists"] = list(
                    dict.fromkeys(n for level in LEVELS for n in ranking[level][:12])
                )
                atomic(out / "frozen.json", report)
        assert proc.stdin is not None
        proc.stdin.close()
    report.update(
        games=games,
        caps=caps,
        interval={lv: wilson(rows[report["ranking"][lv][0]]["test"][lv], 512) for lv in LEVELS},
    )
    atomic(out / "results.json", report)
    print(games, caps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "sim", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(600)
    run(args.root, args.sim, args.out)
