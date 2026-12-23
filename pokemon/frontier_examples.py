"""Render the study evidence from tracked receipts, without archive paths."""

import argparse
import json
import subprocess
from pathlib import Path

from pokemon.emerald_probe import WORKER, schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_island import simulate
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic


def read(key):
    return json.loads((HERE / "results" / (key + ".json")).read_bytes())


def example(deps):
    report = simulate(deps, 1)
    facilities = {}
    for name, row in report["facilities"].items():
        games = row["games"]
        facilities[name] = dict(
            summary=row["summary"],
            limits=row["limitations"],
            games=[
                dict(
                    team=[m["species"] for m in g["inputs"]["team"]],
                    foes=[m["species"] for m in g["inputs"]["rival"]],
                    winner=g["result"]["winner"],
                    turn=g["result"]["turn"],
                    capped=g["result"]["capped"],
                )
                for g in games
            ],
        )
    root, sim, _ = verified_inputs(deps)
    study = read("p42")
    panel = schedule(Streak(root), "P42-test-2", 64)
    games = [
        dict(panel[0], team=study["team"], program=program, frontier=True, trace=True)
        for program in [[], study["rows"][2]["program"]]
    ]
    pair = json.loads(
        subprocess.check_output(
            ["node", str(WORKER), str(sim), str(root)],
            input=json.dumps(dict(games=games)) + "\n",
            text=True,
            timeout=30,
        )
    )
    return dict(seed=1, compiled=report["compiled"], facilities=facilities, example=pair)


def gallery():
    models = read("p21-models")
    model = models[0]
    search = read("p46")
    later = read("p45")
    openings = read("p44")
    for i, row in enumerate(later["rows"]):
        seed, game = divmod(i, 64)
        control = openings["panels"][seed]["rows"][game]["repeats"][0][2]
        if (row["seed"], row["game"], row["win"]) != (seed, game, control):
            raise ValueError("Mismatched opening and later replay")
    return dict(
        **read("island"),
        statCards=read("stat-card"),
        wiggle=read("p51"),
        cycleTest=read("p52"),
        synthesis=read("frontier-synthesis"),
        split=read("move-split"),
        uncertainty=read("uncertainty"),
        equilibrium=read("team-equilibrium"),
        rounds=read("p47")["summary"]["rounds"],
        cross=[
            {
                k: g[k]
                for k in ("matrix", "ancestors", "teams", "duplicate_pairs", "replicated_cycles")
            }
            for g in read("p48")["generations"]
        ],
        search=dict(
            summary=search["summary"],
            rows=[{key: r[key] for key in ("teams", "generation", "seed")} for r in search["rows"]],
        ),
        openings=openings,
        later=later,
        support=read("p42"),
        lead=read("p41")["summary"],
        lookahead=read("p19")["summary"],
        neural=read("p21")["checkpoints"][-1]["transfer"],
        inputs=len(model["names"]),
        hidden=len(model["hidden"]),
        weights=sum(map(len, model["hidden"])) + len(model["out"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deps", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh receipt path")
    atomic(args.out, example(args.deps))
