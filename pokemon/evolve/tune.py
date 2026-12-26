"""P125: tune the numbers in a player by plain evolution, without a language model.

python -m pokemon.evolve.tune genes | run STEPS [WORKERS] | test [WORKERS]

A gene is one number that the program's author picked. Children come in pairs that move the
same genes by the same random factors in opposite directions. Both play the same battles, and the parent
moves toward whichever half of each pair won more. Facts of the game are not genes.
"""

import json
import os
import re
import sys
from pathlib import Path
from statistics import fmean

import numpy as np

from pokemon.evolve import battles
from pokemon.evolve.final import by_trio, summary

RUN = Path.home() / "Data/Pokemon/runs/p125"
BASE = battles.HERE / "programs/final.js"
AGAINST = (str(BASE), "plan", "estimate", "gen3")
PAIRS, MATCHUPS, SPREAD, RATE = 24, 10, 0.2, 0.15
# Paralysis speed, critical hits, damage rolls and healing amounts are rules of the game.
FACTS = ('=== "par" ? 0.25', "const crit", "const pko", "const back", "0.92", "key: j.heal.id")
# Exact numbers only: a gene that drifts to 0.92493 is still a gene.
FACT = re.compile("(?:" + "|".join(map(re.escape, FACTS)) + r")(?!\d)")
NUMBER = re.compile(r"(?<![\w.])\d*\.\d+(?![\w.])")


def genes(source: str) -> list[tuple[int, int]]:
    """Where each tunable number is. Only the decision itself is open, not the damage formula."""
    # A general player holds no facts of the game, so all of its numbers are open.
    out, at, inside = [], 0, bool(re.search(r"\bexports\b[^;]*\bact\b", source))
    for line in source.splitlines(keepends=True):
        inside = inside or line.startswith(("function plan(", "function choose("))
        code = line.split("//")[0]
        if inside and not FACT.search(code):
            out += [(at + m.start(), at + m.end()) for m in NUMBER.finditer(code)]
        at += len(line)
    return out


def decimal(value: float) -> str:
    """Four digits, always with a point and never as `6e-05`, or `genes` would not see a number to change.

    Zeros at the end stay: `0.92` is a fact of the game and could never change again, `0.9200` can.
    """
    text = np.format_float_positional(value, precision=4, unique=False, fractional=False, trim="k")
    return text + "0" * text.endswith(".")


def build(source: str, places: list, moves: np.ndarray) -> str:
    """The program with every gene multiplied by e to its move."""
    out, last = [], 0
    for (a, b), z in zip(places, moves, strict=True):
        out += [source[last:a], decimal(float(source[a:b]) * float(np.exp(z)))]
        last = b
    return "".join(out) + source[last:]


def run(steps: int, count: int) -> None:
    source, teams = BASE.read_text(), {g: battles.splits(g) for g in battles.GAMES}
    places, folder, log = genes(source), RUN / "programs", RUN / "log.jsonl"
    folder.mkdir(parents=True, exist_ok=True)
    workers = battles.Workers(RUN, count)
    done = [json.loads(x) for x in log.open()] if log.exists() else []
    mean = np.array(done[-1]["mean"]) if done else np.zeros(len(places))
    speed = np.array(done[-1]["speed"]) if done else np.zeros(len(places))
    for step in range(len(done), steps):
        z = np.random.default_rng([125, step]).standard_normal((PAIRS, len(places)))
        play = {}
        for i in range(PAIRS):
            for sign in (1, -1):
                path = folder / f"{i}{'+' if sign > 0 else '-'}.js"
                path.write_text(build(source, places, mean + sign * SPREAD * z[i]))
                play[path.stem] = path
        result = battles.score(
            workers, play, teams, "train", AGAINST, MATCHUPS, f"p125-{step}", chunk=MATCHUPS * 2
        )
        value = {}
        for n, r in result.items():
            if r["error"]:
                raise RuntimeError(f"step {step}, {n}: {r['error']}")
            value[n] = fmean(fmean(v) for v in r["scores"].values())
        gain = np.array([value[f"{i}+"] - value[f"{i}-"] for i in range(PAIRS)])
        slope = (gain[:, None] * z).mean(0) / (gain.std() + 1e-9)
        speed, mean_before = 0.8 * speed + 0.2 * slope, mean
        mean = np.clip(mean + RATE * speed, -1.5, 1.5)
        row = dict(step=step, score=fmean(value.values()), gain=float(np.abs(gain).mean()))
        # Every child and matchup is kept, so that later work can ask who was good at what.
        with (RUN / "history.jsonl").open("a") as f:
            for n, r in result.items():
                i, sign = int(n[:-1]), 1 if n[-1] == "+" else -1
                moves = (mean_before + sign * SPREAD * z[i]).round(4).tolist()
                scores = {"/".join((g, Path(a).stem)): v for (g, a), v in r["scores"].items()}
                f.write(json.dumps(dict(step=step, child=n, moves=moves, scores=scores)) + "\n")
        with log.open("a") as f:
            f.write(json.dumps(row | dict(mean=mean.tolist(), speed=speed.tolist())) + "\n")
        print(step, f"{100 * row['score']:.1f}", f"moved {np.abs(mean).mean():.3f}", flush=True)
    (RUN / "tuned.js").write_text(build(source, places, mean))


def test(count: int) -> None:
    """The tuned program against the original on trios that tuning never used."""
    teams, out = {g: battles.splits(g) for g in battles.GAMES}, {}
    workers, tuned = battles.Workers(RUN, count), RUN / "tuned.js"
    new = battles.score(workers, {"tuned": tuned}, teams, "choose", AGAINST, 1000, "p125-test")
    old = battles.score(workers, {"base": BASE}, teams, "choose", AGAINST[1:], 1000, "p125-test")
    draws = []
    for g in battles.GAMES:
        for rival in AGAINST:
            games = battles.matchups(teams[g]["choose"], 1000, f"p125-test-{g}-{rival}")
            scores = np.array(new["tuned"]["scores"][g, rival])
            # Against the original, compare with an even score. Otherwise with the original's.
            head = rival == str(BASE)
            gain = scores - (0.5 if head else np.array(old["base"]["scores"][g, rival]))
            x = by_trio(teams[g]["choose"], games, gain.tolist())
            out[f"{g}/{'base' if head else rival}"] = summary(x["draws"], x["mean"], 0.0)
            if head:
                draws.append(x)
    out["primary"] = summary(
        sum(x["draws"] for x in draws) / 2, fmean(x["mean"] for x in draws), 0.0
    )
    (RUN / "test.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    os.nice(19)
    part, numbers = sys.argv[1], [int(x) for x in sys.argv[2:]]
    if part == "genes":
        text = BASE.read_text()
        for a, b in genes(text):
            line = text[text.rfind("\n", 0, a) + 1 : text.find("\n", b)].strip()
            print(text[a:b], line[:110])
    elif part == "run":
        run(numbers[0], (numbers[1:] or [3])[0])
    else:
        test((numbers or [3])[0])
