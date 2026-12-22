"""P14. Match level-50 moveset alternatives against fresh Tower trainer draws."""

import argparse
import gzip
import hashlib
import random
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

from pokemon import emerald_builds, emerald_eligibility
from pokemon.emerald_streak import Streak
from pokemon.overnight import HERE, SHOWDOWN_COMMIT, Box, ask, atomic, dump, revision, seed

LEADS = ("Salamence", "Metagross")
WORKER = HERE / "emerald_worker.js"


def roster(box, name, build=None):
    team = [
        box.materialize(g)[0]
        for g in [
            (name, 0, "Lum Berry", ""),
            ("Swampert", 6, "Leftovers", ""),
            ("Manectric", 1, "Sitrus Berry", ""),
        ]
    ]
    if build is not None:
        emerald_builds.validate([build])
        team[0]["moves"] = build["moves"]
    for mon in team:
        mon.update(gender="N" if mon["species"] == "Metagross" else "M", happiness=255)
    emerald_eligibility.validate(team)
    return team


def schedule(tower, label, n, streak=False):
    rng = random.Random(label)
    opponents = (
        [pair for w in range(0, n, 7) for pair in tower.block(rng, w)]
        if streak
        else [tower.draw(rng) for _ in range(n)]
    )
    return [
        dict(trainer=t, rival=team, seed=seed(f"{label}-{i}"), aiSeed=rng.getrandbits(32))
        for i, (t, team) in enumerate(opponents)
    ]


def select(teams, n, play):
    """Exact first maximum. A tie cannot displace an earlier package."""
    best = -1
    winner = None
    records = []
    for index, team in enumerate(teams):
        wins = spent = 0
        while spent < n and wins + n - spent > best:
            size = min(8, n - spent)
            block = play(team, spent, size)
            if len(block) != size:
                raise ValueError("Missing result")
            wins += sum(block)
            spent += size
        records.append(dict(wins=wins, games=spent, upper=wins + n - spent))
        if wins > best:
            winner = index
            best = wins
    if winner is None:
        raise ValueError("No alternative")
    return winner, records


def paired(stock, alternative):
    if len(stock) != 20 or len(alternative) != 20:
        raise ValueError("Expected 20 paired samples")
    d = (np.array(alternative) - np.array(stock)) / 70
    draws = np.random.default_rng(0).choice(d, (10000, 20)).mean(axis=1)
    return dict(
        stock=sum(stock),
        alternative=sum(alternative),
        games=1400,
        difference=float(d.mean()),
        interval=np.percentile(draws, [2.5, 97.5]).tolist(),
    )


def play_streak(team, panel, play):
    for i in range(len(panel)):
        if not play(team, i, 1)[0]:
            return i
    return len(panel)


def identity(sim):
    if revision(sim) != SHOWDOWN_COMMIT:
        raise ValueError("Wrong Showdown checkout")
    engine = hashlib.sha256()
    for part in ("sim", "data", "config", "lib"):
        for path in sorted((sim.parent / part).rglob("*.js")):
            engine.update(str(path.relative_to(sim.parent)).encode())
            engine.update(hashlib.sha256(path.read_bytes()).digest())
    paths = [
        *HERE.glob("emerald_*.py"),
        *HERE.glob("emerald_*.js"),
        HERE / "policy_v2.js",
        HERE / "tower_catalog.py",
        HERE / "overnight.py",
        HERE / "p12_panel.py",
        HERE / "stat_goals.py",
        HERE / "results/width.json",
        HERE.parent / "experiments/plans/P14.md",
    ]
    return dict(
        showdown=SHOWDOWN_COMMIT,
        compiled=engine.hexdigest(),
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )


def run(root, sim, out):
    start = time.monotonic()
    out.mkdir()
    code = identity(sim)
    box = Box(root)
    tower = Streak(root)
    builds = {n: emerald_builds.options(root, n) for n in LEADS}
    if not all(1 <= len(x) <= 64 for x in builds.values()):
        raise ValueError("Catalog size")
    options = {n: [roster(box, n, t) for t in builds[n]] for n in LEADS}
    frozen = {n: roster(box, n) for n in LEADS}
    atomic(
        out / "manifest.json",
        dict(
            revision=revision(HERE),
            source=code,
            pret=revision(root),
            builds=builds,
            node=subprocess.check_output(["node", "--version"], text=True).strip(),
        ),
    )
    games = caps = 0
    with (
        subprocess.Popen(
            ["node", str(WORKER), str(sim.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc,
        gzip.open(out / "battles.jsonl.gz", "xt") as log,
    ):
        teams = list(frozen.values()) + [t for opts in options.values() for t in opts]
        if ask(proc, dict(check=teams)) != len(teams):
            raise ValueError("Incomplete set validation")

        def play(team, offset, size):
            nonlocal games, caps
            if games + size > 100000 or (out / "STOP").exists():
                raise RuntimeError("Budget or stop")
            requests = [
                dict(**p, team=team, trace=i == 0)
                for i, p in enumerate(panel[offset : offset + size], offset)
            ]
            results = ask(proc, dict(games=requests))
            if len(results) != size or any(b["winner"] not in ("p1", "p2", "") for b in results):
                raise ValueError("Invalid result")
            games += size
            caps += sum(b["capped"] for b in results)
            print(
                dump(
                    dict(
                        label=label,
                        offset=offset,
                        team=team,
                        encounters=panel[offset : offset + size],
                        results=results,
                    )
                ),
                file=log,
            )
            return [int(b["winner"] == "p1" and not b["capped"]) for b in results]

        label = "P14-screen"
        panel = schedule(tower, label, 128)
        selection = {}
        for name in LEADS:
            index, records = select(options[name], 128, play)
            selection[name] = dict(index=index, records=records, route=builds[name][index])
            frozen[name + " revised"] = options[name][index]
        saved = sum(len(x) * 128 for x in options.values()) - games
        atomic(out / "frozen.json", dict(selection=selection, teams=frozen))
        panels = {}
        for phase in ("late", "streak"):
            counts = {n: [] for n in frozen}
            for s in range(1, 21):
                label = f"P14-{phase}-{s}"
                panel = schedule(tower, label, 70, phase == "streak")
                for name, team in frozen.items():
                    value = (
                        sum(play(team, 0, 70))
                        if phase == "late"
                        else play_streak(team, panel, play)
                    )
                    counts[name].append(value)
                log.flush()
                atomic(
                    out / "progress.json",
                    dict(label=label, games=games, caps=caps, seconds=time.monotonic() - start),
                )
            panels[phase] = counts
    if proc.returncode != 0 or identity(sim) != code:
        raise RuntimeError("Engine failure or source drift")
    contrasts = {n: paired(panels["late"][n], panels["late"][n + " revised"]) for n in LEADS}
    symbols = {
        n: dict(
            silver=sum(x >= 35 for x in v), gold=sum(x >= 70 for x in v), median=float(np.median(v))
        )
        for n, v in panels["streak"].items()
    }
    atomic(
        out / "results.json",
        dict(
            selection=selection,
            panels=panels,
            contrasts=contrasts,
            symbols=symbols,
            games=games,
            caps=caps,
            screen_saved=saved,
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "sim", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()

    def timeout(*_):
        raise TimeoutError("P14 deadline")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(1200)
    run(args.root, args.sim, args.out)
