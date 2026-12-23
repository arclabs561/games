"""Full-information first-choice probe on frozen P18 finalists."""

import argparse
import json
import random
import signal
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from pokemon.emerald_probe import WORKER, identity, schedule
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p12_panel import TowerPanel


def mixed(matrix):
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or not np.isfinite(a).all() or min(a.shape) < 1:
        raise ValueError("Invalid payoff matrix")
    n = a.shape[0]
    result = linprog(
        np.r_[np.zeros(n), -1],
        A_ub=np.column_stack((-a.T, np.ones(a.shape[1]))),
        b_ub=np.zeros(a.shape[1]),
        A_eq=np.array([np.r_[np.ones(n), 0]]),
        b_eq=[1],
        bounds=[(0, 1)] * n + [(None, None)],
        method="highs",
    )
    if not result.success:
        raise ValueError(result.message)
    weights = np.maximum(result.x[:n], 0)
    weights /= weights.sum()
    guaranteed = float(np.min(weights @ a))
    if abs(guaranteed - result.x[-1]) > 1e-7:
        raise ValueError("Mixed-strategy feasibility")
    return dict(probabilities=weights.tolist(), value=guaranteed)


def run(sim, root, frozen, out):
    out.mkdir()
    finalists = json.loads(frozen.read_bytes())["runs"]
    if len(finalists) != 15:
        raise ValueError("Expected 15 frozen finalists")
    tower = TowerPanel(root, open_level=100)
    record: dict = dict(revision=revision(HERE), engine=identity(sim), runs=[], games=0, nodes=0)
    atomic(out / "manifest.json", record)
    with ExitStack() as stack:

        def start(path):
            return stack.enter_context(
                subprocess.Popen(
                    ["node", str(path), str(sim.resolve())],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )

        oracle = start(HERE / "p19_oracle.js")
        worker = start(WORKER)
        for r in finalists:
            encounter = schedule(tower, f"P19-opening-{r['seed']}", 1)[0]
            request = dict(encounter, team=r["team"], program=r["program"])
            probe = ask(oracle, dict(request, depth=2, samples=2))
            solution = mixed(probe["matrix"])
            rng = random.Random(f"P19-policy-{r['seed']}-{r['arm']}")
            chosen = rng.choices(probe["actions"], weights=solution["probabilities"])[0]
            baseline_index = probe["actions"].index(probe["baseline"])
            row = dict(
                seed=r["seed"],
                arm=r["arm"],
                request=request,
                probe=probe,
                mixed=solution,
                mixed_choice=chosen,
                baseline_value=min(probe["matrix"][baseline_index]),
            )
            # Save choice before measuring any actual outcome.
            atomic(out / "pending.json", row)
            games = [dict(request, opening=a) for a in probe["actions"]]
            if record["games"] + len(games) > 90 or record["nodes"] + probe["nodes"] > 300000:
                raise ValueError("P19 budget")
            outcomes = ask(worker, dict(games=games))
            if len(outcomes) != len(games):
                raise ValueError("Missing outcomes")
            row["outcomes"] = {
                a: dict(
                    win=int(b["winner"] == "p1" and not b["capped"]),
                    capped=b["capped"],
                    turn=b["turn"],
                    opening=b["commands"][0][0],
                )
                for a, b in zip(probe["actions"], outcomes, strict=True)
            }
            if any(a != b["opening"] for a, b in row["outcomes"].items()):
                raise ValueError("Opening override was not applied")
            row["hindsight"] = max(b["win"] for b in row["outcomes"].values())
            record["games"] += len(games)
            record["nodes"] += probe["nodes"]
            record["runs"].append(row)
            atomic(out / "progress.json", record)
        for proc in (oracle, worker):
            assert proc.stdin
            proc.stdin.close()
    record["summary"] = {
        kind: sum(r["outcomes"][action(r)]["win"] for r in record["runs"])
        for kind, action in {
            "baseline": lambda r: r["probe"]["baseline"],
            "pure": lambda r: r["probe"]["choice"],
            "mixed": lambda r: r["mixed_choice"],
        }.items()
    }
    record["summary"]["hindsight"] = sum(r["hindsight"] for r in record["runs"])
    atomic(out / "results.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("sim", "root", "frozen", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(300)
    run(args.sim, args.root, args.frozen, args.out)
