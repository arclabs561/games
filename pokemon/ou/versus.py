"""Play a saved network against Kakuna in Pokemon Showdown's Gen 3 OU format.

KAKUNA_HOME=... PYTHONPATH=. TORCH_PYTHON -m pokemon.ou.versus [--likeliest] [--trace] TEAMS.json PAIRS NET.pt KAKUNA_CODE ROWS.jsonl [WORKERS]

KAKUNA_CODE holds an outside_player.js and kakuna_server.py that can share one Kakuna among workers.
Teams, pairs and the rule for stopping are those of evaluate.py: each pair of test teams is played
twice with the teams exchanged, and play ends after a block of 100 pairs once one side is shown to be
better, or after PAIRS. Kakuna draws its moves from its probabilities, as its authors run it, or
takes its likeliest with --likeliest. The network takes its likeliest move. Finished battles are kept in ROWS and a rerun goes on from them.
With --trace each row also has the battle's log, its inputs, and what the network thought at each decision.
"""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from pokemon.ou import engine
from pokemon.ou.evaluate import PROOF, evidence, interval, schedule

HERE = Path(__file__).parent
BLOCK = 100


@contextmanager
def hub(code: Path) -> Generator[dict]:
    """One Kakuna for all workers. Gives the environment in which they find it."""
    place, home = Path(tempfile.mkdtemp(prefix="hub-")), os.environ["KAKUNA_HOME"]
    os.mkfifo(place / "door", 0o600)
    command = [f"{home}/metamon-env/bin/python", str(code / "kakuna_server.py"), home, str(place)]
    with (place / "log").open("w") as log:
        p = subprocess.Popen(
            [*command, os.environ.get("KAKUNA_DEVICE", "cpu")],
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=log,
        )
    # Workers wait at the door. If nobody will ever open it, say why instead.
    while True:
        try:
            os.close(os.open(place / "door", os.O_WRONLY | os.O_NONBLOCK))
            break
        except OSError:
            if p.poll() is not None:
                raise RuntimeError(
                    "It did not start:\n" + (place / "log").read_text()[-3000:]
                ) from None
            time.sleep(0.5)
    try:
        yield os.environ | {"KAKUNA_HUB": str(place)}
    finally:
        assert p.stdin
        p.stdin.close()  # it stops when its input closes, so also when this process dies
        p.wait()


def requests(
    teams: list[str], pairs: int, block: int, likeliest: bool = False, trace: bool = False
) -> list[dict]:
    """The battles of one block. The network sits first in half the pairs and second in the others."""
    seed = 20261231 + 2 * BLOCK * block
    who, seeds = schedule(pairs, len(teams), seed)
    luck = np.random.default_rng([seed, 1]).integers(2**32, size=(2 * pairs, 2))
    rows = []
    for i, (mine, foe) in enumerate(who.tolist()):
        seat = i // 2 % 2
        sides = [teams[foe], teams[mine]] if seat else [teams[mine], teams[foe]]
        rows.append(dict(job=[block, i], teams=sides, seed=seeds[i].tolist(), seat=seat,
                         luck=luck[i].tolist(), sample=False, rivalSample=not likeliest, trace=trace))  # fmt: skip
    return rows


def play(todo: list[dict], rows: Path, code: Path, env: dict, workers: int) -> None:
    lock, wrong = threading.Lock(), []
    todo = todo[::-1]

    def drive() -> None:
        showdown = str(engine.root() / "deps/pokemon-showdown")
        p = subprocess.Popen(["node", str(HERE / "versus.js"), showdown, str(code)], env=env,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)  # fmt: skip
        assert p.stdin and p.stdout
        while True:
            with lock:
                if not todo or wrong:
                    break
                q = todo.pop()
            p.stdin.write(json.dumps(q) + "\n")
            p.stdin.flush()
            reply = json.loads(p.stdout.readline() or '{"error": "the worker stopped"}')
            with lock:
                if "error" in reply:
                    wrong.append(f"battle {q['job']}: {reply['error']}")
                    break
                with rows.open("a") as f:
                    f.write(json.dumps(dict(job=q["job"], **reply)) + "\n")
        p.stdin.close()
        p.wait()

    threads = [threading.Thread(target=drive) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if wrong:
        raise RuntimeError("\n".join(wrong))


def main() -> None:
    likeliest, trace = "--likeliest" in sys.argv, "--trace" in sys.argv
    sys.argv = [x for x in sys.argv if x not in ("--likeliest", "--trace")]
    teams = json.loads(Path(sys.argv[1]).read_text())["test"]
    limit, net, code, rows = int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    rows.touch()
    results = np.empty(0)
    with hub(code) as env:
        env |= dict(OU_NET=net, OU_PYTHON=sys.executable, OU_THREADS="1")
        for block in range(-(-limit // BLOCK)):
            some = requests(teams, min(BLOCK, limit - block * BLOCK), block, likeliest, trace)
            done = {tuple(json.loads(x)["job"]) for x in rows.open()}
            play([q for q in some if tuple(q["job"]) not in done], rows, code, env, workers)
            won = {tuple(r["job"]): r["won"] for r in map(json.loads, rows.open())}
            results = np.concatenate([results, [won[block, i] for i in range(len(some))]])
            proof = evidence(results.reshape(-1, 2).mean(1))[-1]
            mean, low, high = interval(results)
            print(json.dumps(dict(net=Path(net).name, rival="kakuna-top" if likeliest else "kakuna", games=len(results),
                                  score=round(mean, 4), low=round(low, 4), high=round(high, 4),
                                  evidence=round(float(proof), 2), decided=bool(proof >= PROOF))), flush=True)  # fmt: skip
            if proof >= PROOF:
                break


if __name__ == "__main__":
    main()
