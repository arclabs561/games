"""Enumerate later legal alternatives under the recorded P42 continuation."""

import argparse
import json
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pokemon.emerald_probe import WORKER, schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision


def win(result):
    return int(result["winner"] == "p1" and not result["capped"])


def summarize(rows):
    groups = {}
    changed = set()
    for row in rows:
        for branch in row["branches"]:
            key = (branch["chosen"], branch["alternative"], branch["forced"])
            counter = groups.setdefault(key, Counter())
            delta = branch["win"] - row["win"]
            counter["branches"] += 1
            counter["improved" if delta > 0 else "worsened" if delta < 0 else "same"] += 1
            if delta:
                changed.add((row["seed"], row["game"]))
    return dict(
        games=len(rows),
        baseline_wins=sum(r["win"] for r in rows),
        nodes=sum(r["nodes"] for r in rows),
        alternatives=sum(len(r["branches"]) for r in rows),
        changed_games=len(changed),
        caps=sum(r["caps"] for r in rows),
        groups=[
            dict(chosen=a, alternative=b, forced=c, **v) for (a, b, c), v in sorted(groups.items())
        ],
    )


def run(deps, out):
    out.mkdir()
    root, sim, compiled = verified_inputs(deps)
    source = dict(revision=revision(HERE), compiled=compiled)
    atomic(out / "manifest.json", source)
    original = json.loads((HERE / "results/p42.json").read_bytes())
    deadline = time.monotonic() + 600

    def task(seed):
        tower = Streak(root)
        rows: list[dict] = []
        spent = 0

        def ask(request):
            nonlocal spent
            spent += len(request.get("games", [])) or 1
            if spent > 7000 or time.monotonic() >= deadline or (out / "STOP").exists():
                raise RuntimeError("Budget or stop")
            return json.loads(
                subprocess.check_output(
                    ["node", str(WORKER), str(sim), str(root)],
                    input=json.dumps(request) + "\n",
                    text=True,
                    timeout=max(1, deadline - time.monotonic()),
                )
            )

        for i, game in enumerate(schedule(tower, f"P42-test-{seed}", 64)):
            game = dict(game, team=original["team"], frontier=True)
            fan = ask(dict(fanout=game))
            base = fan["base"]
            branches = []
            nodes = 0
            jobs = []
            labels = []
            for node in fan["nodes"]:
                at = node["at"]
                if at == 0:
                    continue
                nodes += 1
                chosen = base["commands"][at][0]

                def label(action, node=node):
                    kind, slot = action.split(" ")
                    values = node["moves"] if kind == "move" else node["bench"]
                    return kind + " " + str(values[int(slot) - 1])

                for action in node["choices"]:
                    if action == chosen:
                        continue
                    jobs.append(dict(game, branch=dict(at=at, choice=action)))
                    labels.append(
                        dict(
                            at=at,
                            turn=node["turn"],
                            chosen=label(chosen),
                            alternative=label(action),
                            forced=node["forced"],
                            active=node["active"],
                        )
                    )
            results = ask(dict(games=jobs)) if jobs else []
            if len(results) != len(labels):
                raise ValueError("Missing branches")
            for detail, result in zip(labels, results, strict=True):
                branches.append(dict(detail, win=win(result), capped=result["capped"]))
            row = dict(
                seed=seed,
                game=i,
                win=win(base),
                nodes=nodes,
                branches=branches,
                caps=int(base["capped"]) + sum(r["capped"] for r in results),
            )
            atomic(out / f"game-{seed}-{i}.json", row)
            rows.append(row)
        if sum(r["win"] for r in rows) != original["rows"][seed]["baseline"]["wins"]:
            raise ValueError("Baseline replay drift")
        return rows

    with ThreadPoolExecutor(5) as pool:
        rows = [row for batch in pool.map(task, range(5)) for row in batch]
    result = dict(**source, rows=rows, summary=summarize(rows))
    atomic(out / "results.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.deps, args.out)["summary"]))
