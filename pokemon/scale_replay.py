"""Check an isolated offline worker against archived P11 selection traces."""

import argparse
import json
import subprocess
from pathlib import Path

from pokemon.overnight import HERE, Box, ask, seed
from pokemon.scale_audit import read_step, verify
from pokemon.scale_bench import player


def genome(t):
    return (*map(tuple, t[:3]), t[3])


def replay(run, root, sim):
    box = Box(root, True)
    config = json.loads((run / "manifest.json").read_bytes())["config"]
    verify(config["prefix"] == "P11", "unexpected run")
    roster = [player(box, genome(t)) for t in config["pool"]["train"]]
    total = 0
    capped = 0
    with subprocess.Popen(
        ["node", str(HERE / "offline_worker.js"), str(sim.resolve()), "--p10"],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        verify(ask(proc, dict(expanded=box.stock)) == len(box.names), "stock")
        verify(ask(proc, dict(opponents=roster)) == 64, "opponents")
        for step in (1, 1400):
            payload = read_step(run / "checkpoints", step)
            for batch in payload["batches"][::4]:
                results = batch["results"]
                row = max(range(len(results)), key=lambda i: sum(b[1] for b in results[i]))
                games = [
                    dict(opponent=o, flip=(i // 2) % 2, seed=seed(f"{batch['label']}-{i}"))
                    for i, o in enumerate(batch["opponents"])
                ]
                build = player(box, genome(batch["teams"][row]))
                actual = ask(
                    proc, dict(games=games, race=[dict(**build, indices=list(range(len(games))))])
                )
                verify(actual == [results[row]], "trace mismatch")
                total += len(games)
                capped += sum(b[1] for b in results[row])
    verify(proc.returncode == 0, "worker exit")
    return total, capped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("run", "root", "sim"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    print("Matched archived battles and caps", replay(args.run, args.root, args.sim))
