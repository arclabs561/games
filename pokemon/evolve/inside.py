"""Put a program inside the look-ahead player and play it against today's look-ahead player.

python -m pokemon.evolve.inside build PROGRAM OUT | jobs OUT.jsonl MATCHUPS | follow OUT.jsonl MATCHUPS | play CODE JOBS ROWS WORKERS
"""

import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

from pokemon.evolve import battles


def build(program: Path, out: Path) -> None:
    """Copy the player code and add `fresh`: the same look-ahead, with `program` as its rule player."""
    out.mkdir(parents=True, exist_ok=True)
    source = battles.HERE.parent
    for f in [*source.glob("*.js"), *source.glob("*.json")]:
        (out / f.name).write_bytes(f.read_bytes())
    (out / "kakuna_server.py").write_bytes((source / "kakuna_server.py").read_bytes())
    (out / "plan_fresh.js").write_bytes(program.read_bytes())
    search = (out / "search_player.js").read_text()
    assert search.count('require("./plan_player")') == 1
    (out / "search_fresh.js").write_text(
        search.replace('require("./plan_player")', 'require("./plan_fresh")')
    )
    worker = (out / "tournament_worker.js").read_text()
    for old, new in (
        (
            "const PLAYERS = {",
            'const PLAYERS = {\n  fresh: q => require("./search_fresh").player(Battle, {pool: pool(q), seed: q.aiSeed ^ 0x5bd1e995, samples: 8}),\n  freshplan: () => require("./plan_fresh").choose,',
        ),
        ("mod: rules});", "mod: rules, debug: false});"),
    ):
        assert worker.count(old) == 1, old
        worker = worker.replace(old, new)
    (out / "tournament_worker.js").write_text(worker)


def follow(count: int) -> list:
    """The larger follow-up: three players against today's look-ahead player on the choosing trios."""
    out = []
    for game in battles.GAMES:
        teams, rng = battles.splits(game), random.Random(f"p121-follow-ai-{game}")
        games = battles.matchups(teams["choose"], count, f"p121-follow-{game}")
        for k in range(count):
            ai = rng.getrandbits(32)
            for name in ("fresh", "freshplan", "plan"):
                for seat in (0, 1):
                    out.append(
                        dict(
                            job=[name, game, k, seat],
                            request=dict(
                                job="play",
                                rules=teams["rules"],
                                turns=1000,
                                choices="entrant",
                                player=name,
                                rivalPlayer="search",
                                aiSeed=ai,
                                rivalAiSeed=ai ^ 0x55AA55AA,
                                **games[2 * k + seat],
                            ),
                        )
                    )
    return sorted(out, key=lambda r: r["job"][2])


def bar(count: int) -> list:
    """Our players against Kakuna: three at level 50, and six as the public generator makes them."""
    out = []
    worker = battles.Workers(battles.HERE, 1)
    for game in battles.GAMES:
        teams, rng = battles.splits(game), random.Random(f"p122-bar-{game}")
        seeds = [[rng.getrandbits(16) for _ in range(4)] for _ in range(300)]
        ask = dict(job="generated", rules=teams["rules"], seeds=seeds, size=6)
        full = worker.ask([ask])[0]["ok"]
        for size, pool in ((3, teams["choose"]), (6, full)):
            games = battles.matchups(pool, count, f"p122-bar-{game}-{size}")
            for k in range(count):
                ai = rng.getrandbits(32)
                for name in ("plan", "freshplan", "search", "fresh"):
                    for seat in (0, 1):
                        request = dict(
                            job="play",
                            rules=teams["rules"],
                            turns=1000,
                            choices="entrant",
                            player=name,
                            rivalPlayer="kakuna",
                            aiSeed=ai,
                            rivalAiSeed=ai ^ 0x55AA55AA,
                            **games[2 * k + seat],
                        )
                        out.append(dict(job=[name, game, size, k, seat], request=request))
    return sorted(out, key=lambda r: r["job"][3])


def jobs(count: int) -> list:
    out = []
    for game in battles.GAMES:
        teams, rng = battles.splits(game), random.Random(f"p121-inside-ai-{game}")
        for i, g in enumerate(battles.matchups(teams["test"], count, f"p121-inside-{game}")):
            ai = rng.getrandbits(32) if i % 2 == 0 else ai  # noqa: F821
            out.append(
                dict(
                    job=[game, i // 2, i % 2],
                    request=dict(
                        job="play",
                        rules=teams["rules"],
                        turns=1000,
                        choices="entrant",
                        player="fresh",
                        rivalPlayer="search",
                        aiSeed=ai,
                        rivalAiSeed=ai ^ 0x55AA55AA,
                        **g,
                    ),
                )
            )
    return sorted(out, key=lambda r: r["job"][1])


def play(code: Path, asked: Path, rows: Path, count: int) -> None:
    """Play the saved battles. Rows append as they finish and a rerun skips them."""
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


if __name__ == "__main__":
    os.nice(19)
    if sys.argv[1] == "play":
        play(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]))
    elif sys.argv[1] == "build":
        build(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        rows = dict(jobs=jobs, follow=follow, bar=bar)[sys.argv[1]](int(sys.argv[3]))
        Path(sys.argv[2]).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(len(rows), "battles")
