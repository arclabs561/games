"""Today's leaders against a trained network from outside.

Leaders are bred to beat each other, so their own contests cannot tell whether they get better at Pokémon.
Kakuna never breeds and no edit is judged by it. The teams, seeds and Kakuna's luck are the same each time, so two leaders
can be compared battle by battle. It needs KAKUNA_HOME, see `outside_player.js`.
"""

import json
import os
import subprocess
import tempfile
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from pathlib import Path

import numpy as np

from pokemon.evolve import battles


def build(out: Path) -> None:
    """Copy the code that plays these battles, so that a later version of it does not change a run halfway."""
    out.mkdir(parents=True, exist_ok=True)
    source = battles.HERE.parent
    for f in [*source.glob("*.js"), *source.glob("*.json"), source / "kakuna_server.py"]:
        (out / f.name).write_bytes(f.read_bytes())
    (out / "evolve").mkdir(exist_ok=True)
    for f in battles.HERE.glob("*.js"):
        (out / "evolve" / f.name).write_bytes(f.read_bytes())
    worker, old = (out / "tournament_worker.js").read_text(), "mod: rules});"
    assert worker.count(old) == 1, "The debugging format shows exact health in the public log"
    (out / "tournament_worker.js").write_text(worker.replace(old, "mod: rules, debug: false});"))


def jobs(
    out: Path, teams: dict, players: dict, contests: int, think: dict | None = None
) -> list[dict]:
    """Every player on both sides of the same contests, in random teams that no search has touched."""
    rows = []
    # A folder made before the players' code was copied goes on with the live code.
    code = out / "code/evolve" if (out / "code/evolve").exists() else battles.HERE
    for g, t in teams.items():
        rng = np.random.default_rng([137, *g.encode()])
        for k in range(contests):
            a, b = ([t.pool.sets[i] for i in trio] for trio in t.draw(rng, 2))
            seed = rng.integers(2**16, size=4).tolist()
            luck, other = rng.integers(2**32, size=2).tolist()
            for i, file in players.items():
                # Battles are kept by name, so other settings need another name.
                more = None if think is None else think | dict(sets=t.pool.sets)
                name = str(i) if think is None else f"{i}-ahead-{sha256(json.dumps(think, sort_keys=True).encode()).hexdigest()[:8]}"  # fmt: skip
                local = out / f"{name}-{g}.js"
                local.write_text(f"module.exports = require({json.dumps(str(code / 'local'))})({json.dumps(str(file))}, {json.dumps(more)});\n")  # fmt: skip
                for seat, (mine, foe) in enumerate(((a, b), (b, a))):
                    request = dict(job="play", rules=t.pool.spec["rules"]["simulator"], turns=1000, choices="entrant", team=mine, rival=foe, seed=seed,
                                   player=f"local:{name}", localPlayers={f"local:{name}": str(local)}, aiSeed=luck, rivalPlayer="kakuna", rivalAiSeed=other)  # fmt: skip
                    rows.append(dict(job=[name, g, k, seat], request=request))
    return sorted(rows, key=lambda x: x["job"][2])


@contextmanager
def hub(code: Path) -> Generator[dict]:
    """One network for all workers of a job. Gives the environment that they need to find it."""
    place = Path(tempfile.mkdtemp(prefix="hub-"))
    os.mkfifo(place / "door", 0o600)
    home = os.environ["KAKUNA_HOME"]
    with (place / "log").open("w") as log:
        p = subprocess.Popen([f"{home}/metamon-env/bin/python", str(code / "kakuna_server.py"), home, str(place), os.environ.get("KAKUNA_DEVICE", "cpu")],
                             stdin=subprocess.PIPE, stdout=log, stderr=log)  # fmt: skip
    try:
        yield os.environ | {"KAKUNA_HUB": str(place)}
    finally:
        # It stops when nobody holds its input any more, so also when this process dies.
        assert p.stdin
        p.stdin.close()
        p.wait()


def play(code: Path, asked: Path, rows: Path, count: int, shared: bool = False) -> None:
    """Play the saved battles. Rows append as they finish and a rerun skips them.

    With `shared` one network decides for all workers at once, instead of one network for each.
    """
    with hub(code) if shared else nullcontext(dict(os.environ)) as env:
        _play(code, asked, rows, count, env)


def _play(code: Path, asked: Path, rows: Path, count: int, env: dict) -> None:
    done = {tuple(json.loads(x)["job"]) for x in rows.open()} if rows.exists() else set()
    todo = [j for j in map(json.loads, asked.open()) if tuple(j["job"]) not in done][::-1]
    print(len(todo), "battles to play", flush=True)
    lock = threading.Lock()

    def drive():
        p = subprocess.Popen(
            [
                "node",
                "--max-semi-space-size=64",
                str(code / "tournament_worker.js"),
                str(battles.DEPS / "showdown/dist/sim"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        assert p.stdin and p.stdout
        while True:
            with lock:
                if not todo:
                    break
                j = todo.pop()
            start = time.time()
            p.stdin.write(json.dumps(j["request"]) + "\n")
            p.stdin.flush()
            reply = json.loads(p.stdout.readline())
            with lock, rows.open("a") as f:
                if "error" in reply:
                    print(j["job"], reply["error"], flush=True)
                else:
                    r = reply["ok"]
                    f.write(
                        json.dumps(
                            dict(
                                job=j["job"],
                                won={"p1": 1, "p2": 0}.get(r["winner"], 0.5),
                                turns=r["turns"],
                                capped=r["capped"],
                                refused=r.get("fallbacks"),
                                seconds=round(time.time() - start, 1),
                            )
                        )
                        + "\n"
                    )
        p.kill()
        # Its processor time counts only once it has been waited for.
        p.wait()

    threads = [threading.Thread(target=drive) for _ in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("finished", flush=True)


def check(out: Path, teams: dict, players: dict, contests: int, count: int, think=None, over=None) -> dict:  # fmt: skip
    """The share of battles each player wins against Kakuna, its error and the contests behind it. Finished battles are kept.

    `over` names for some players the one they are compared with, contest by contest, as `[points, error]`.
    """
    if not contests:
        return {}
    if not os.environ.get("KAKUNA_HOME"):
        print("No contests against Kakuna: KAKUNA_HOME is not set", flush=True)
        return {}
    out.mkdir(exist_ok=True)
    players = {i: Path(f).resolve() for i, f in players.items()}
    if not (out / "code").exists():
        build(out / "code")
    asked, rows = out / "jobs.jsonl", out / "rows.jsonl"
    asked.write_text("".join(json.dumps(x) + "\n" for x in jobs(out.resolve(), teams, players, contests, think)))  # fmt: skip
    play(out / "code", asked, rows, count)
    wins: dict = {}
    wanted = {tuple(json.loads(x)["job"]) for x in asked.open()}
    for x in map(json.loads, rows.open()) if rows.exists() else ():
        name, g, k, _ = x["job"]
        if tuple(x["job"]) in wanted:
            wins.setdefault(name, {}).setdefault((g, k), []).append(100 * x["won"])
    # Both sides of a contest share their teams, so a contest is one observation.
    share = {n: {k: np.mean(x) for k, x in some.items() if len(x) == 2} for n, some in wins.items()}
    result: dict = {}
    for name, some in share.items():
        w = np.array(list(some.values()))
        if len(w) > 1:
            result[name] = dict(won=round(float(w.mean()), 1), error=round(float(w.std(ddof=1)) / len(w) ** 0.5, 1), contests=len(w))  # fmt: skip
    for i, j in (over or {}).items():
        mine, other = share.get(str(i), {}), share.get(str(j), {})
        d = np.array([mine[k] - other[k] for k in mine if k in other])
        if len(d) > 1:
            result[str(i)]["over"] = [round(float(d.mean()), 1), round(float(d.std(ddof=1)) / len(d) ** 0.5, 1)]  # fmt: skip
    return result
