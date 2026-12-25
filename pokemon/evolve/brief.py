"""P126: show a language model the run so far, and take in the programs it writes.

python -m pokemon.evolve.brief make RUN | take RUN

`make` fills RUN/writers/GENERATION/0 and /1 with the same material. `take` checks what was
written there and puts it in RUN/inbox, where the next generation picks it up.
"""

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from pokemon.evolve import battles, coevolve, rounds, tune

WRITERS, EACH = 2, 2
BRIEF = """# Write two better Pokémon battle players

Programs that play three-against-three singles at level 50, in Generation 3 (Emerald) and Generation 2 (Gold)
rules, compete with each other here. Every generation the best five stay and have children, which mix and nudge their
parents' numbers. That search is good at tuning numbers and cannot change a rule. You can. The teams evolve too.

A program's score is its win rate against the strongest mix of every player so far, so beating one weak opponent
many times earns nothing. 50% means as good as the mix.

## What you have

- `best/`: the best program of each of the leading kinds, named by player id. Read the first in full.
- `standings.md`: who beats whom, and each kind's history: who wrote it, the idea, how its score changed from its
  parents, and which numbers evolution moved since. Ideas that failed are there too.
- `battles.json`: battles two programs played with the same teams, luck and opponent, where they first acted differently
  and the results differed. `before` is the public log up to there, its last 60 lines.
  The teams are listed for you; a player sees only its own. `a` and `b` are the two actions, with what
  followed over the next three choices. p1 is the program being compared. One battle can turn on luck. Look for
  causes that several share.

## What to write

Write `1.js` and `2.js` in this folder, two programs with different main ideas. Change anything: rules, structure, how
choices are weighed. You can combine two programs' ideas, but say which. Keep numbers that evolution may want to tune as plain decimals such
as `0.35`, because those are what children can change. Each should be a program you expect to beat the best one here, not a small
variation on it.

Then write `ideas.json`: {{"1": {{"parents": [ids you built on], "idea": "one or two sentences: what changed, and what
in the material made you expect it to help"}}, "2": ...}}. Later writers will read this next to the result.

{rules}
Run the check on each: `{check} FILE`. It plays a few battles and prints only errors. Fix what it reports.

Use nothing outside this folder except that check. Do not run other battles or read other folders. Do not commit anything.
"""


def moved(old: str, new: str, most: int = 6) -> list[str]:
    """The numbers that differ most between two programs of a kind, with their line of code."""
    a, b = tune.genes(old), tune.genes(new)
    rows = []
    for (i, j), (k, m) in zip(a, b, strict=True):
        x, y = float(old[i:j]), float(new[k:m])
        if x > 0 and y > 0 and abs(np.log(y / x)) > 0.1:
            line = old[old.rfind("\n", 0, i) + 1 : old.find("\n", j)].strip()
            rows.append((abs(np.log(y / x)), f"{x:g} to {y:.3g} in `{line[:110]}`"))
    return [t for _, t in sorted(rows, reverse=True)[:most]]


def standings(world, values, error, weights, kinds: dict, leaders: list) -> str:
    players = world.players
    pairs, scores = world.judged()
    w, _ = coevolve.ratings(pairs, scores, coevolve.prior(players))
    rates = coevolve.table(pairs, scores, w)

    def label(i):
        return players[i].get("old") or str(i)

    show = leaders + [
        int(i) for i in np.argsort(-weights) if weights[i] > 0.03 and i not in leaders
    ]
    out = [
        "# Who beats whom",
        "",
        "Win rate of the row against the column, in percent. The last row is each player's share of the strongest mix.",
        "",
        "| | " + " | ".join(map(label, show)) + " | score |",
        "|---" * (len(show) + 2) + "|",
    ]
    for i in show:
        cells = ["" if i == j else f"{100 * rates[i, j]:.0f}" for j in show]
        out.append(f"| {label(i)} | " + " | ".join(cells) + f" | {100 * values[i]:.1f} |")
    out += ["| share | " + " | ".join(f"{100 * weights[i]:.0f}" for i in show) + " | |", ""]
    out += ["# Kinds, best first", ""]
    for members in sorted(kinds.values(), key=lambda m: -max(values[m])):
        first, top = members[0], max(members, key=lambda i: values[i])
        p = players[first]
        text = f"- **{first}** ({p['how']}, generation {p.get('born', 0)}): scores {100 * values[first]:.1f}."
        if p["parents"]:
            gain = values[first] - np.mean([values[q] for q in p["parents"]])
            text += (
                f" Written from {p['parents']}, {100 * gain:+.1f} points on them"
                f" (error about {25 * error[first]:.1f})."
            )
        if p.get("idea"):
            text += f" Idea: {p['idea']}"
        if p.get("broken"):
            text += f" It broke a rule: {p['broken']}"
        if top != first:
            text += f" {len(members) - 1} children by number changes. The best, {top}, scores {100 * values[top]:.1f}."
            text += "".join(f"\n  - {x}" for x in moved(world.source(first), world.source(top)))
        out.append(text)
    return "\n".join(out) + "\n"


def shown(team: list) -> list[str]:
    return [f"{m['species']} @ {m.get('item') or 'nothing'}: {', '.join(m['moves'])}" for m in team]


def differences(world, teams: dict, couples: list, rivals: list, count: int = 24) -> list:
    """Battles where two programs met the same situation, acted differently and fared differently."""
    out = []
    for a, b in couples:
        asked, facts = [], []
        for game, t in teams.items():
            rng = np.random.default_rng([126, a, b])
            for r in rivals:
                if r in (a, b):
                    continue
                trios = [t.now[rng.choice(len(t.now), 2, replace=False)] for _ in range(count)]
                games = [
                    dict(
                        team=t.pool.team(x),
                        rival=t.pool.team(y),
                        seed=rng.integers(0, 65536, 4).tolist(),
                    )
                    for x, y in trios
                ]
                facts.append((game, r, games))
                asked.append(
                    dict(job="trace", rules=t.pool.spec["rules"]["simulator"], turns=300, games=games,
                         player=world.path(a), parent=world.path(b), against=world.path(r))
                )  # fmt: skip
        found: dict = {}
        for (game, r, games), reply in zip(facts, world.workers.ask(asked), strict=True):
            for g, x in zip(games, reply.get("ok") or [], strict=False):
                if x and {x["childWon"], x["parentWon"]} == {0, 1}:
                    found.setdefault((game, x["childWon"]), []).append(
                        (r, x | dict(teams=[shown(g["team"]), shown(g["rival"])]))
                    )
        for (game, won), rows in found.items():
            # Some that part at once, some in the middle and some late.
            rows.sort(key=lambda y: y[1]["turn"])
            for k in sorted({0, len(rows) // 2, len(rows) - 1}):
                r, x = rows[k]
                out.append(
                    dict(game=game, a=a, b=b, opponent=world.players[r].get("old") or r, turn=x["turn"],
                         winner="a" if won else "b", p1Team=x["teams"][0], p2Team=x["teams"][1], before=x["before"][-60:],
                         aDid=x["child"], bDid=x["parent"], afterA=x["childAfter"], afterB=x["parentAfter"])
                )  # fmt: skip
    return out


def make(run: Path) -> None:
    s = pickle.loads((run / "state.pkl").read_bytes())
    world, generation = s["world"], s["generation"]
    world.out, world.workers = run, battles.Workers(run)
    values, weights, error = coevolve.judge(s["rng"], world.players, *world.judged())
    kinds: dict = {}
    for i, p in enumerate(world.players):
        if not p.get("old"):
            kinds.setdefault(coevolve.species(world.source(i)), []).append(i)
    tops = sorted(
        (max(m, key=lambda i: values[i]) for m in kinds.values()), key=lambda i: -values[i]
    )
    leaders = tops[:4]
    couples = [(leaders[0], x) for x in leaders[1:3]]
    # What the last writers changed, against what they started from.
    fresh = [i for i, p in enumerate(world.players) if p.get("written", -99) >= generation - 10]
    couples += [
        (i, world.players[i]["parents"][0]) for i in fresh if not world.players[i].get("broken")
    ]
    rivals = [int(i) for i in np.argsort(-weights)[:4]]
    text = standings(world, values, error, weights, kinds, leaders)
    found = differences(world, s["teams"], couples, rivals)
    rules = rounds.BRIEF[
        rounds.BRIEF.index("## Rules for a program") : rounds.BRIEF.index("## How to work")
    ]
    check = f"{sys.executable} {battles.HERE / 'check.py'}"
    for k in range(WRITERS):
        out = run / f"writers/{generation}/{k}"
        (out / "best").mkdir(parents=True)
        for n, i in enumerate(leaders):
            (out / f"best/{n + 1}-player{i}.js").write_text(world.source(i))
        # The check compares speed with this one.
        (out / "parent.js").write_text(world.source(leaders[0]))
        (out / "standings.md").write_text(text)
        (out / "battles.json").write_text(json.dumps(found, indent=1))
        (out / "brief.md").write_text(BRIEF.format(rules=rules, check=check))
    print(
        f"generation {generation}: leaders {leaders}, {len(found)} battles, {len(text)} characters"
    )


def take(run: Path) -> None:
    generation = pickle.loads((run / "state.pkl").read_bytes())["generation"]
    for k in range(WRITERS):
        folder = run / f"writers/{generation}/{k}"
        ideas = json.loads((folder / "ideas.json").read_text())
        for n in range(1, EACH + 1):
            rounds.check(folder / f"{n}.js")
            (run / f"inbox/{k}-{n}.js").write_bytes((folder / f"{n}.js").read_bytes())
            (run / f"inbox/{k}-{n}.json").write_text(json.dumps(ideas[str(n)]))


if __name__ == "__main__":
    os.nice(19)
    dict(make=make, take=take)[sys.argv[1]](Path(sys.argv[2]))
