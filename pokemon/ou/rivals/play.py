"""A network of ours, or a rival, against any rival of rivals.json, in Pokemon Showdown's own Gen 3 OU.

GEN3AI_DIR=... KAKUNA_HOME=... PYTHONPATH=. TORCH_PYTHON -m pokemon.ou.rivals.play TEAMS.json NET.pt|RIVAL BLOCKS PAIRS WORKERS RIVAL...

setup.sh has to run first. BLOCKS is 0,1,2: the same block means the same teams, dice and seats for every rival and every
network, so parts played on different machines add up. Prints each battle, and one line of the result for each rival.
Our network takes its likeliest move. A rival plays as its authors run it.
"""

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from pokemon.ou import versus
from pokemon.ou.evaluate import interval
from pokemon.ou.rivals import BOOK, names, saves

HERE = Path(__file__).parent


def fetch(rival: str, home: Path) -> None:
    for folder, epoch in saves(rival):
        to = home / f"metamon-{folder}" / f"policy_epoch_{epoch}.pt"
        if to.exists():
            continue
        to.parent.mkdir(exist_ok=True)
        w = BOOK["weights"]
        at = f"{folder}/ckpts/policy_weights/policy_epoch_{epoch}.pt".replace("+", "%2B")
        url = f"https://huggingface.co/{w['repo']}/resolve/{w['revision']}/{at}"
        part = to.with_suffix(f".{os.getpid()}")
        urllib.request.urlretrieve(url, part)
        part.rename(to)


@contextlib.contextmanager
def ready(rival: str):
    """The rival's code for versus.js and the environment in which it is found."""
    home, env = Path(os.environ["KAKUNA_HOME"]), dict(os.environ)
    if rival in BOOK["metamon"]:
        fetch(rival, home)
        saved = saves(rival)
        os.environ |= {"METAMON_MODEL": rival, "METAMON_EPOCH": str(saved[0][1])}
        with versus.hub(HERE.parent.parent) as env:
            yield HERE.parent.parent, env
    elif rival in BOOK["rules"]:
        yield (
            HERE.parent.parent,
            env | {"RIVAL_SERVER": str(HERE / "rules_server.py"), "RULES_NAME": rival},
        )
    elif rival in BOOK["foulplay"]:
        code, python = home / "foul-play", str(home / "foulplay-env/bin/python")
        env |= BOOK["foulplay"][rival] | {"PYTHONPATH": str(code), "RIVAL_PYTHON": python}
        # Its usage data, fetched once so that the workers do not write the same files.
        subprocess.run(
            [python, str(HERE / "foulplay_server.py"), "fetch"], env=env, cwd=code, check=True
        )
        yield HERE.parent.parent, env | {"RIVAL_SERVER": str(HERE / "foulplay_server.py")}
    elif rival in BOOK["birch"]:
        yield (
            HERE.parent.parent,
            env
            | BOOK["birch"][rival]
            | {
                "RIVAL_SERVER": str(HERE / "birch_server.py"),
                "RIVAL_PYTHON": str(home / "birch-env/bin/python"),
                "RIVAL_TIMES": "1",
            },
        )
    else:
        yield HERE / "hand.js", env | BOOK["hand"][rival]


def match(rival, net, teams, blocks, pairs, workers) -> tuple[dict, list[dict]]:
    rows, lost, t = Path(tempfile.mkdtemp()) / "rows.jsonl", 0, time.time()
    rows.touch()
    left = [q for b in blocks for q in versus.requests(teams, pairs, b)]
    while left:
        # Started anew after an error, because its server may have stopped.
        # `net` may be another rival. It gets all of its own environment, so that it cannot find the other's program.
        with (ready(net) if net in names() else contextlib.nullcontext()) as first, ready(rival) as (code, env):  # fmt: skip
            env |= dict(OU_NET=net, OU_PYTHON=sys.executable, OU_THREADS="1")
            env["PYTHONPATH"] = os.pathsep.join(
                x for x in (str(HERE.parents[2]), env.get("PYTHONPATH")) if x
            )
            if first:
                env["FIRST"] = json.dumps(dict(code=str(first[0]), env=dict(first[1])))
            try:
                versus.play(left, rows, code, env, workers)
                break
            except RuntimeError as error:
                # A battle in which the rival stops with an error is left out together with its pair, and counted.
                bad = {
                    tuple(map(int, m)) for m in re.findall(r"battle \[(\d+), (\d+)\]", str(error))
                }
                lost += len(bad)
                print(
                    "stopped:",
                    rival,
                    sorted(bad),
                    str(error).strip().splitlines()[-1][:200],
                    flush=True,
                )
                if not bad or lost > len(blocks) * pairs / 10:
                    raise
                done = {tuple(json.loads(x)["job"]) for x in rows.open()}
                gone = {(b, i // 2) for b, i in bad}
                left = [
                    q
                    for q in left
                    if tuple(q["job"]) not in done and (q["job"][0], q["job"][1] // 2) not in gone
                ]
    got = {tuple(r["job"]): r for r in map(json.loads, rows.open())}
    whole = sorted(k for k in got if (k[0], k[1] ^ 1) in got)
    mean, low, high = interval(np.array([got[k]["won"] for k in whole]))
    summary = dict(
        net="/".join(Path(net).parts[-2:]), rival=rival, games=len(whole), score=round(mean, 4), low=round(low, 4), high=round(high, 4),
        stopped=lost, refused=sum(sum(r["refused"]) for r in got.values()), defaults=sum(r["defaults"][1] for r in got.values()),
        turns=round(float(np.mean([r["turns"] for r in got.values()])), 1), seconds=round(time.time() - t),
    )  # fmt: skip
    return summary, [got[k] for k in whole]


def main() -> None:
    teams, net = json.loads(Path(sys.argv[1]).read_text())["test"], sys.argv[2]
    blocks, pairs, workers = (
        [int(b) for b in sys.argv[3].split(",")],
        int(sys.argv[4]),
        int(sys.argv[5]),
    )
    wrong = 0
    for rival in sys.argv[6:]:
        # One rival that fails must not cost the others their matches.
        try:
            summary, rows = match(rival, net, teams, blocks, pairs, workers)
        except Exception as error:
            wrong += 1
            print("FAILED", rival, repr(error)[-3000:], flush=True)
            continue
        for r in rows:
            print(json.dumps(dict(against=rival, **r)))
        print(json.dumps(summary), flush=True)
    print("finished", flush=True)
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
