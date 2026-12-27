"""What several tests of the players need: trios to play with, scores for them, and the fields a guide leaves out."""

import hashlib
import json
import random
import re

from pokemon import p97, tournament
from pokemon.evolve import battles, fields


def splits(game: str) -> dict:
    """Trios for practice, choosing and the final test. Half of P97's 40 best are kept for the test."""
    spec = tournament.load(f"{game}-climb")
    trios = p97.pool(spec, battles.DEPS, game)
    found = json.loads((battles.HERE.parent / "results/p97.json").read_text())["found"][game][
        "rounds"
    ][0]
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
    workers: battles.Workers,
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


def unexplained(states, text: str) -> list[str]:
    """Fields that the explanation never names."""
    said = set(re.findall(r"\w+", text))
    return [
        k
        for k in fields.gather(states)[0]
        if not {x for x in re.split(r"[.\[\]]+", re.sub(r"\[[^]]*\]", "", k)) if x not in ("", "*")}
        <= said
    ]
