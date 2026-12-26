"""Score generated players: sandboxed battle workers, team splits and paired matchups."""

import hashlib
import json
import random
import subprocess
import threading
import weakref
from pathlib import Path

from pokemon import p97, tournament

HERE = Path(__file__).resolve().parent
DEPS = Path.home() / "Data/Pokemon/Simulator"
GAMES = ("emerald", "gold")
PUBLIC_LOG = """
function publicLog(log) { return log.filter((x, i) => !x.startsWith("|split|") && !log[i - 1]?.startsWith("|split|")); }
"""
# Generated code may read the simulator and players, and nothing else of the user's.
PROFILE = """(version 1)(allow default)(deny network*)(deny file-write*)
(allow file-write* (literal "/dev/null"))(deny process-fork)
(deny file-read* (subpath "{home}"))
(allow file-read-metadata)
{allow}"""


def stop(live: list) -> None:
    """Stop the processes still running."""
    for k, process in enumerate(live):
        if process:
            process.kill()
            process.wait()
            live[k] = None


class Workers:
    """A few worker processes that answer requests in any order."""

    def __init__(self, programs: Path, count: int = 3, code: Path = HERE.parent):
        node = subprocess.run(
            ["which", "node"], capture_output=True, text=True, check=True
        ).stdout.strip()
        reads = [DEPS, code, HERE, programs]
        allow = "\n".join(f'(allow file-read* (subpath "{p.resolve()}"))' for p in reads)
        profile = PROFILE.format(home=Path.home(), allow=allow)
        self.command = [
            "nice",
            "-n",
            "19",
            "sandbox-exec",
            "-p",
            profile,
            node,
            "--disallow-code-generation-from-strings",
            "--max-semi-space-size=64",
            str(HERE / "worker.js"),
            str(DEPS / "showdown/dist/sim"),
            str(code),
        ]
        self.count = count
        # Processor seconds of all replies so far.
        self.cpu = 0.0
        # Processes stay up between asks, so the simulator is loaded and compiled once.
        self.live: list = [None] * count
        weakref.finalize(self, stop, self.live)

    def ask(self, requests: list, limit: float = 600) -> list:
        """Reply to every request. A worker that hangs is stopped and its request fails."""
        out: list = [None] * len(requests)
        todo = list(range(len(requests)))[::-1]
        lock = threading.Lock()

        def drive(slot):
            process = self.live[slot]
            while True:
                with lock:
                    if not todo:
                        break
                    i = todo.pop()
                if process is None or process.poll() is not None:
                    process = subprocess.Popen(
                        self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
                    )
                assert process.stdin and process.stdout
                timer = threading.Timer(limit, process.kill)
                timer.start()
                try:
                    process.stdin.write(json.dumps(requests[i]) + "\n")
                    process.stdin.flush()
                    line = process.stdout.readline()
                except BrokenPipeError:
                    line = ""
                timer.cancel()
                out[i] = (
                    json.loads(line) if line else {"error": "Worker stopped or ran out of time"}
                )
                if not line:
                    process.kill()
                    process = None
            self.live[slot] = process

        threads = [threading.Thread(target=drive, args=(n,)) for n in range(self.count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.cpu += sum(x.get("cpu", 0) for x in out)
        return out


def splits(game: str) -> dict:
    """Trios for practice, choosing and the final test. Half of P97's 40 best are kept for the test."""
    spec = tournament.load(f"{game}-climb")
    trios = p97.pool(spec, DEPS, game)
    found = json.loads((HERE.parent / "results/p97.json").read_text())["found"][game]["rounds"][0]
    best = [n for n, _ in found]

    def key(n):
        return hashlib.sha256(f"p121-{game}-{n}".encode()).hexdigest()

    test = set(sorted(best, key=key)[:20])
    rest = sorted((n for n in trios if n not in test), key=key)
    choose = set(rest[: len(rest) // 5])

    def pick(names):
        return [trios[n] for n in sorted(names)]

    return dict(
        rules=spec["rules"]["simulator"],
        train=pick(set(rest) - choose),
        choose=pick(choose),
        test=pick(test),
    )


def matchups(teams: list, count: int, label: str) -> list:
    """Each pair of trios appears with both sides, so team strength cancels."""
    rng, games = random.Random(label), []
    for _ in range(count):
        a, b = rng.sample(teams, 2)
        seed = [rng.getrandbits(16) for _ in range(4)]
        games += [dict(team=a, rival=b, seed=seed), dict(team=b, rival=a, seed=seed)]
    return games


def score(
    workers: Workers,
    players: dict,
    teams: dict,
    split: str,
    against: tuple,
    count: int,
    label: str,
    chunk: int = 50,
) -> dict:
    """Matchup scores by player, game and opponent. A player that breaks a rule gets its error instead."""
    where, requests = [], []
    for game in teams:
        for rival in against:
            games = matchups(teams[game][split], count, f"{label}-{game}-{rival}")
            for name, path in players.items():
                for i in range(0, len(games), chunk):
                    where.append((name, game, rival))
                    requests.append(
                        dict(
                            job="match",
                            rules=teams[game]["rules"],
                            turns=300,
                            player=str(path),
                            against=str(rival),
                            games=games[i : i + chunk],
                        )
                    )
    out: dict = {n: dict(scores={}, cpu=0.0, error=None, slips=0, long=0) for n in players}
    for (name, game, rival), r in zip(where, workers.ask(requests), strict=True):
        mine = out[name]
        if "error" in r:
            if r.get("fault") == 1:
                raise RuntimeError(f"Opponent {rival} failed: {r['error']}")
            mine["error"] = mine["error"] or r["error"]
            continue
        mine["cpu"] += r["cpu"]
        won = [x[0] for x in r["ok"]]
        mine["scores"].setdefault((game, rival), []).extend(
            (won[i] + won[i + 1]) / 2 for i in range(0, len(won), 2)
        )
        mine["slips"] += sum(x[2] for x in r["ok"])
        mine["long"] += sum(x[1] > 300 for x in r["ok"])
    return out


def lesson_code(program: Path, out: Path) -> None:
    """Copy the player code, put `program` in the rule player's place and let the referee watch each choice."""
    out.mkdir(parents=True, exist_ok=True)
    source = HERE.parent
    for f in [*source.glob("*.js"), *source.glob("*.json")]:
        (out / f.name).write_bytes(f.read_bytes())
    for name in ("lessons.js", "decisions.js"):
        (out / name).write_bytes((HERE / name).read_bytes())
    # The simulator's own log also holds private lines, with exact HP. Evolution hides them, so hide them here too.
    text = program.read_text().replace("side.battle.log", "publicLog(side.battle.log)")
    (out / "plan_player.js").write_text(text + PUBLIC_LOG)

    def change(name, old, new):
        text = (out / name).read_text()
        assert text.count(old) == 1, (name, old)
        (out / name).write_text(text.replace(old, new))

    change(
        "search_player.js",
        "    return best;\n  };",
        "    globalThis.referee?.({side, options, usual, best, trial});\n    return best;\n  };",
    )
    change("tournament_worker.js", "mod: rules});", "mod: rules, debug: false});")
    change(
        "tournament_worker.js",
        "const jobs = {prepare,",
        'const lessons = q => require("./lessons")({play, stream}, q);\nconst decisions = q => require("./decisions")({play, stream}, q);\nconst jobs = {lessons, decisions, prepare,',
    )


def lessons(
    program: Path, code: Path, teams: dict, against: tuple, battles: int, label: str, count: int = 3
) -> tuple[list, dict]:
    """Costly choices the program made in lost practice battles, worst first."""
    lesson_code(program, code)
    workers = Workers(code, count)
    workers.command[-3:] = [str(code / "tournament_worker.js"), str(DEPS / "showdown/dist/sim")]
    requests, rng = [], random.Random(label)
    for game in teams:
        for rival in against:
            for g in matchups(teams[game]["train"], battles // 2, f"{label}-{game}-{rival}"):
                requests.append(
                    dict(
                        job="lessons",
                        rules=teams[game]["rules"],
                        turns=300,
                        game=game,
                        against=rival,
                        aiSeed=rng.getrandbits(32),
                        pick=rng.getrandbits(32),
                        most=6,
                        share=0.4,
                        screen=16,
                        check=48,
                        least=0.12,
                        **g,
                    )
                )
    replies = workers.ask(requests)
    errors = [r["error"] for r in replies if "error" in r]
    good = [r["ok"] for r in replies if "ok" in r]
    found = sorted((x for r in good for x in r["found"]), key=lambda x: -x["gain"])
    return found, dict(
        battles=len(replies),
        lost=sum(r["lost"] for r in good),
        judged=sum(r["judged"] for r in good),
        costly=len(found),
        errors=errors[:3],
        failed=len(errors),
    )
