"""Several training runs one after another, then their matches, on one rented machine.

python -m pokemon.ou.pod.run PLAN.json TEAMS.json FIELD.json THREADS

PLAN.json: {"minutes": 30,
            "runs": {"plain": {"from": "start", "set": []},
                     "rival": {"from": "start", "set": ["past=1", "foe=start/net-00038.pt"]},
                     "wiser": {"from": "start", "set": ["past=0.25", "foe={rival}"]}},
            "matches": [["rival", "start/net-00038.pt", 2000, 921]]}

`from` is a folder that a run left, or another run of the plan. Each goes on for `minutes` more. {rival} is the last save of that run,
and so is a run's name in a match. A match is PAIRS pairs of battles with the teams of FIELD.json exchanged. A run
that fails is reported, and what does not need it goes on. The last line is "all done".
"""

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def last(run: str) -> str:
    return str(max(Path(f"run-{run}").glob("net-*.pt")))


def settings(given: list[str], runs: dict) -> list[str]:
    for name in runs:
        given = [x.replace(f"{{{name}}}", last(name)) if f"{{{name}}}" in x else x for x in given]
    return given


def train(name: str, plan: dict, teams: str, threads: str) -> bool:
    run, source = plan["runs"][name], plan["runs"][name]["from"]
    folder = Path(f"run-{name}")
    shutil.copytree(f"run-{source}" if source in plan["runs"] else source, folder)
    log = (folder / "log.jsonl").read_text().splitlines()
    until = json.loads(log[-1])["minutes"] + plan["minutes"]
    command = [sys.executable, "-u", "-m", "pokemon.ou.train", str(folder), teams, f"{until:.3f}"]
    with Path(f"run-{name}.txt").open("w") as f:
        r = subprocess.run([*command, f"threads={threads}", *settings(run["set"], plan["runs"])], stdout=f, stderr=f,
                           env=os.environ | {"OMP_NUM_THREADS": "8"})  # fmt: skip
    rows = (folder / "log.jsonl").read_text().splitlines()
    print(
        name, "failed" if r.returncode else "ended", time.strftime("%H:%M:%S"), rows[-1], flush=True
    )
    return not r.returncode


def match(row: list, runs: dict, field: str) -> str:
    one, other, pairs, seed = row
    nets = [last(x) if x in runs else x for x in (one, other)]
    command = [sys.executable, "-m", "pokemon.ou.pod.match", field, str(pairs), *nets, str(seed)]
    r = subprocess.run(
        command, capture_output=True, text=True, env=os.environ | {"OMP_NUM_THREADS": "2"}
    )
    return f"{one}-{Path(other).stem if other not in runs else other} {r.stdout.strip() or 'failed: ' + r.stderr[-800:]}"


def main() -> None:
    plan, teams, field, threads = json.loads(Path(sys.argv[1]).read_text()), *sys.argv[2:5]
    good = set()
    for name, x in plan["runs"].items():
        needs = {
            r for r in plan["runs"] if r == x["from"] or any(f"{{{r}}}" in s for s in x["set"])
        }
        if needs - good:
            print(name, "skipped: it needs", *sorted(needs - good), flush=True)
        elif train(name, plan, teams, threads):
            good.add(name)
    whole = [m for m in plan["matches"] if not {x for x in m[:2] if x in plan["runs"]} - good]
    with ThreadPoolExecutor(5) as pool:
        for line in pool.map(lambda m: match(m, plan["runs"], field), whole):
            print(line, flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
