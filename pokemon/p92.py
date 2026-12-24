"""Test turn 1 planning with public information on whole Tower streaks."""

import argparse
import random
import time
from pathlib import Path

from pokemon.emerald_pool import name
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak, fixed_iv
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.p12_panel import display
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p90 import close, pool, spread
from pokemon.scale_audit import verify
from pokemon.tower_catalog import STATS

LISTS = 64
DRAWS = 80
SKIP = 14
ARMS = ("usual", "public", "revealed")
FILES = ("p92.py", "p91_worker.js", "emerald_player.js", "emerald_script.js", "p12_panel.py")


def member(tower, rng, template, iv):
    """Build one party member as TowerPanel.party does."""
    mon = tower.sets[template]
    personality = rng.getrandbits(32)
    while personality % 25 != tower.natures["NATURE_" + mon["nature"]]:
        personality = rng.getrandbits(32)
    abilities, ratio = tower.species[mon["species"]]
    return dict(
        species=name(mon["species"]),
        level=50,
        nature=display(mon["nature"]),
        ability=display(abilities[personality & 1] if abilities[1] != "NONE" else abilities[0]),
        gender="N" if ratio == 255 else "F" if ratio == 254 or personality % 256 < ratio else "M",
        item="" if mon["item"] == "NONE" else display(mon["item"]),
        moves=[display(m) for m in mon["moves"] if m != "NONE"],
        evs=dict(mon["evs"]),
        ivs={s: iv for s in STATS.values()},
        happiness=0 if "FRUSTRATION" in mon["moves"] else 255,
    )


def given_lead(tower, rng, trainer, lead):
    """Draw a party from this trainer's sets given the visible lead species.

    The game draws members in order and rejects repeats, so fixing the first
    member and continuing the same draw gives the exact conditional.
    """
    tickets = [t for t in tower.trainers[trainer] if t <= 849]
    first = rng.choice([t for t in tickets if name(tower.sets[t]["species"]) == lead])
    party = [first]
    while len(party) < 3:
        t = rng.choice(tickets)
        mon, held = tower.sets[t], [tower.sets[p] for p in party]
        if any(
            mon["species"] == h["species"] or (mon["item"] != "NONE" and mon["item"] == h["item"])
            for h in held
        ):
            continue
        party.append(t)
    return [member(tower, rng, t, fixed_iv(trainer)) for t in party]


def parties(tower, games, arm, label):
    """Opposing parties to plan against, sharing repeated members to save space."""
    if arm == "usual":
        return {}, [None] * len(games)
    rng = random.Random(label)
    mons, keys, out = {}, {}, []
    for i, g in enumerate(games):
        if i < SKIP:
            out.append(None)
            continue
        rows = []
        for _ in range(DRAWS):
            if arm == "revealed":
                party = g["rival"]
            elif g["trainer"] >= 300:
                party = tower.brain(rng, i == 69)
            else:
                party = given_lead(tower, rng, g["trainer"], g["rival"][0]["species"])
            row = []
            for m in party:
                k = keys.setdefault(repr(m), str(len(keys)))
                mons[k] = m
                row.append(k)
            rows.append(row)
        out.append(rows)
    return mons, out


def run(deps, source, out):
    out.mkdir()
    root, sim, engine = verified_inputs(deps)
    p91 = read(source)
    verify(p91["compiled"] == engine, "Engine drift")
    files = {f: digest(HERE / f) for f in FILES}
    teams = p91["teams"][:2]
    tower = Streak(root)
    lists = [schedule(tower, f"P92-{i}", 70, True) for i in range(LISTS)]
    stack: list = []
    start = time.monotonic()
    try:
        available = pool("p91_worker.js", sim, root, stack)
        jobs, labels = [], []
        for i, games in enumerate(lists):
            for arm in ARMS:
                mons, rows = parties(tower, games, arm, f"P92-party-{i}")
                for k, t in enumerate(teams):
                    labels.append((arm, k, i))
                    # Both planners share battle seeds, so they differ only in the parties.
                    jobs.append(
                        dict(
                            planned=dict(
                                team=t["team"],
                                streak=games,
                                mons=mons,
                                parties=rows,
                                stream=930_000_000 + 100_000 * (2 * i + k),
                                margin=0.05,
                            )
                        )
                    )
        rows = spread(available, jobs, start + 2400, "streaks")
    finally:
        close(stack)
    verify(all(digest(HERE / f) == v for f, v in files.items()), "Code drift")
    atomic(
        out / "raw.json",
        dict(
            revision=revision(HERE),
            compiled=engine,
            files=files,
            teams=teams,
            seconds=round(time.monotonic() - start),
            rows=[
                dict(arm=a, team=k, list=i, **r) for (a, k, i), r in zip(labels, rows, strict=True)
            ],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--p91", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.deps, args.p91, args.out)
