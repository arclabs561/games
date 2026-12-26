"""P126: show a language model the run so far, and take in the programs it writes.

python -m pokemon.evolve.brief first RUN | make RUN | take RUN

`make` fills RUN/writers/GENERATION/0 and /1 with the same material. `take` checks what was
written there and puts it in RUN/inbox, where the next generation picks it up.
Edits for P130's loop are asked for in `talk.py`.
"""

import difflib
import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np

from pokemon.evolve import battles, check_general, coevolve, ledger, tune

WRITERS, EACH = 2, 2
# Times both programs play on from their first different choice: a first look, then new luck for the largest gaps.
# SHOWN is how many go on to the second look, per game and per side.
LOOK, CONFIRM, SHOWN = 8, 40, 3
GUIDE, STATE = battles.HERE / "writer.md", battles.HERE / "state.md"
# Each writer works on a different part of the game, because P126's kept returning to the same two ideas.
PARTS = (
    "One scale for everything. Estimate the chance to win the battle after each action, by thinking one full turn ahead over the opponent's "
    "likely replies, so that attacking, healing, boosting and switching are compared in the same unit.",
    "The team. Work out which of your Pokémon answers which opponent, seen or unseen, what must be kept healthy to win the endgame, and "
    "what can be spent. Let that decide moves as well as switches.",
    "The opponent as a player. Predict what it will do from its options, its habits and what you learn in `notes` during the battle, and "
    "choose what does well against that prediction without being ruined when it is wrong.",
    "Tempo and risk. Know who gains from a long battle and who from a short one. When ahead, choose the safe line; when behind, find the "
    "line that can still win, however unlikely.",
)


MATERIAL = """## What you have

- `best/`: the best program of each of the leading kinds, named by player id. Read the first in full. `parent.js` is the same file.
- `standings.md`: who beats whom, and each kind's history: who wrote it, the idea, how its score changed from its
  parents, and which numbers evolution moved since. Ideas that failed are there too.
- `choices.md`: all positions where two programs part, added up by situation and by kind of choice. Start here to see where the points are.
  A situation that adds little is not worth a rule, however bad one battle in it looks.
- `battles.json`: single positions where two programs chose differently and one choice clearly won more. Both programs played on from there
  `replays` times each with new luck, and won `aWins` and `bWins` percent. The names there are for you; a program never sees them.
  `before` is the public log up to there, its last 60 lines. `a` and `b` are the two actions, with what followed in one of the battles over the next
  three choices. p1 is the program being compared. The gap belongs to the choice and to how each program plays on after it.
  These are the largest gaps, not typical ones. Look for what several of them share before you write a rule.
"""


# The first program is a patch, so its gain can be put down to one idea. The second is free, because small edits alone return to the same few programs.
FRESH = "Copy whatever you use from `parent.js` with `cp` and edit the copy, or start from an empty file."
PATCH = (
    "Make `1.js` a patch: `cp parent.js 1.js`, then edit the copy in place. Change one rule and what it needs. Leave every other line and "
    "number as it is, because evolution has tuned them. Taking a rule out is a good patch too: all sixteen programs written before made their "
    "parent longer. `2.js` is free: start from any program here, combine two, or begin afresh."
)


def guide(material: str, best: str, parents: list, part: int, how: str) -> str:
    check = f"{sys.executable} {battles.HERE / 'check_general.py'}"
    return GUIDE.read_text().format(
        price=100 * coevolve.PRICE, best=best, material=material, part=PARTS[part], how=how,
        parents=", ".join(map(str, parents)), check=check, state=STATE.read_text().strip(),
    )  # fmt: skip


def first(run: Path) -> None:
    """Folders for the writers of the starting programs."""
    base = battles.HERE / "general/race.js"
    material = "## What you have\n\n`parent.js` is the 60-line program mentioned above. Improve on it or start afresh.\n"
    best = f"`parent.js`, size {coevolve.size(base.read_text())}. It wins about 55% against an old rule player"
    for k in range(len(PARTS)):
        out = run / f"writers/start/{k}"
        out.mkdir(parents=True)
        (out / "parent.js").write_bytes(base.read_bytes())
        (out / "brief.md").write_text(guide(material, best, ['"race"'], k, FRESH))


def moved(old: str, new: str, most: int = 6) -> list[str]:
    """How a program differs from the written one it descends from.

    Rules that differ come first. If there are none, the numbers that moved most.
    """
    if coevolve.species(old) != coevolve.species(new):
        # Only the shape counts here, so a line whose numbers moved is not listed.
        a, b = ([re.sub(r"\d*\.\d+", "#", x).strip() for x in t.splitlines()] for t in (old, new))
        rows = [x for x in difflib.unified_diff(a, b, n=0, lineterm="") if x[1:].strip()]
        rows = [x for x in rows if not x.startswith(("---", "+++", "@@"))]
        return [f"{'removed' if x[0] == '-' else 'added'} `{x[1:111]}`" for x in rows[: 2 * most]]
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
    w, _ = coevolve.ratings(pairs, scores, coevolve.prior(players), coevolve.expected(players))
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
            text += f" {len(members) - 1} descendants without a writer. The best, {top}, scores {100 * values[top]:.1f}."
            text += "".join(f"\n  - {x}" for x in moved(world.source(first), world.source(top)))
        out.append(text)
    return "\n".join(out) + "\n"


def shown(team: list) -> list[str]:
    return [f"{m['species']} @ {m.get('item') or 'nothing'}: {', '.join(m['moves'])}" for m in team]


def differences(
    world, teams: dict, couples: list, rivals: list, count: int = 24
) -> tuple[list, str]:
    """Positions where one program's choice clearly wins more than the other's.

    One battle turns mostly on luck. So both programs play on from the first different choice several times, and the
    largest gaps are played again with new luck. Only what the second look shows is reported, because the
    largest of many gaps are partly luck. The text beside them adds up all the gaps of the first look, by situation.
    """
    out, sums = [], []
    for a, b in couples:
        games = []
        for game, t in teams.items():
            rng = np.random.default_rng([126, a, b])
            for r in rivals:
                if r in (a, b):
                    continue
                for _ in range(count):
                    x, y = t.now[rng.choice(len(t.now), 2, replace=False)]
                    g = dict(
                        team=t.pool.team(x),
                        rival=t.pool.team(y),
                        seed=rng.integers(0, 65536, 4).tolist(),
                    )
                    games.append((game, r, t.pool.spec["rules"]["simulator"], g))  # fmt: skip

        def ask(job, some, player, **more):
            return world.workers.ask([
                dict(job=job, rules=rules, turns=300, games=[g], player=world.path(player), against=world.path(r), **more)
                for _, r, rules, g in some
            ])  # fmt: skip

        def played(some, samples, skip, a=a, b=b):
            """Where the two part, with each side's wins from there on, or None if they do not."""
            replies = ask("forks", some, b, children=[world.path(a)], samples=samples, skip=skip)
            forks = [r["ok"]["games"][0]["forks"][0] if "ok" in r else None for r in replies]
            return [
                f | dict(wins=(np.mean(f["child"]), np.mean(f["parent"])))
                if f and "child" in f
                else None
                for f in forks
            ]

        parted = played(games, LOOK, 0)
        gaps = [x and x["wins"][0] - x["wins"][1] for x in parted]
        facts = [
            dict(a=x["did"][0], b=x["did"][1], state=x["state"], gap=g)
            for x, g in zip(parted, gaps, strict=True)
            if x
        ]
        sums.append(ledger.choices(facts, len(games), f"player {a}", f"player {b}"))
        picked = []
        for game in teams:
            own = [k for k, g in enumerate(games) if g[0] == game and gaps[k]]
            own.sort(key=lambda k: gaps[k])
            picked += [k for k in own[:SHOWN] if gaps[k] < 0] + [
                k for k in own[-SHOWN:] if gaps[k] > 0
            ]
        picked = [games[k] for k in dict.fromkeys(picked)]
        again = played(picked, CONFIRM, LOOK)
        traces = ask("trace", picked, a, parent=world.path(b))
        for (game, r, _, g), fork, reply in zip(picked, again, traces, strict=True):
            x = (reply.get("ok") or [None])[0]
            if not x or not fork or not clear(*(wins := fork["wins"]), CONFIRM):
                continue
            out.append(
                dict(game=game, a=a, b=b, opponent=world.players[r].get("old") or r, turn=x["turn"],
                     better="a" if wins[0] > wins[1] else "b", replays=CONFIRM,
                     aWins=round(100 * wins[0]), bWins=round(100 * wins[1]),
                     p1Team=shown(g["team"]), p2Team=shown(g["rival"]), before=x["before"][-60:],
                     aDid=x["child"], bDid=x["parent"], afterA=x["childAfter"], afterB=x["parentAfter"])
            )  # fmt: skip
    return out, "\n".join(sums)


def clear(p: float, q: float, n: int) -> bool:
    """Whether two win rates over n battles each differ by more than two errors, with one win and one loss added to each."""
    p, q = (p * n + 1) / (n + 2), (q * n + 1) / (n + 2)
    return abs(p - q) > 2 * ((p * (1 - p) + q * (1 - q)) / (n + 2)) ** 0.5


def make(run: Path) -> None:
    s = pickle.loads((run / "state.pkl").read_bytes())
    world, generation = s["world"], s["generation"]
    world.out, world.workers = run, battles.Workers(run)
    values, weights, error = coevolve.judge(s["rng"], world)
    kinds: dict = {}
    for i, p in enumerate(world.players):
        if not p.get("old"):
            kinds.setdefault(coevolve.line(world, i), []).append(i)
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
    found, sums = differences(world, s["teams"], couples, rivals)
    material = MATERIAL
    top = leaders[0]
    best = f"player {top}, {100 * values[top]:.1f}% against the mix, size {coevolve.size(world.source(top))}"
    for k in range(WRITERS):
        out = run / f"writers/{generation}/{k}"
        (out / "best").mkdir(parents=True)
        for n, i in enumerate(leaders):
            (out / f"best/{n + 1}-player{i}.js").write_text(world.source(i))
        # The check compares speed with this one.
        (out / "parent.js").write_text(world.source(leaders[0]))
        (out / "standings.md").write_text(text)
        (out / "battles.json").write_text(json.dumps(found, indent=1))
        (out / "choices.md").write_text(sums)
        (out / "brief.md").write_text(
            guide(material, best, leaders, (generation // 10 + k) % len(PARTS), PATCH)
        )
    print(
        f"generation {generation}: leaders {leaders}, {len(found)} battles, {len(text)} characters"
    )


def patch(old: str, new: str) -> tuple[str, int]:
    """The change as a patch, and how many lines it adds or removes."""
    lines = list(
        difflib.unified_diff(old.splitlines(), new.splitlines(), "parent", "child", lineterm="")
    )
    return "\n".join(lines) + "\n", sum(x[0] in "+-" for x in lines[2:])


def missing(note: object, players: int) -> str | None:
    """What a writer's note lacks. The evolution stops on a program without parents or an idea."""
    if not isinstance(note, dict):
        return "no note"
    parents = note.get("parents")
    if not isinstance(parents, list) or not parents:
        return "no parents"
    if not all(type(p) is int and 0 <= p < players for p in parents):
        return "a parent that does not exist"
    return None if isinstance(note.get("idea"), str) and note["idea"].strip() else "no idea"


def take(run: Path) -> None:
    state = pickle.loads((run / "state.pkl").read_bytes())
    generation, players = state["generation"], len(state["world"].players)
    for k in range(WRITERS):
        folder = run / f"writers/{generation}/{k}"
        ideas = json.loads((folder / "ideas.json").read_text())
        for n in range(1, EACH + 1):
            found = check_general.report(folder / f"{n}.js", folder / "parent.js")
            print(k, n, found, flush=True)
            change, lines = patch(
                (folder / "parent.js").read_text(), (folder / f"{n}.js").read_text()
            )
            (folder / f"{n}.patch").write_text(change)
            print("  lines added or removed:", lines)
            if found["faults"]:
                continue
            note = ideas.get(str(n))
            if note and n == 1 and list(folder.glob("best/1-player*.js")):
                # The first program is a patch of the leader, whatever its note says.
                note["parents"] = [
                    int(re.findall(r"\d+", p.stem)[-1]) for p in folder.glob("best/1-player*.js")
                ]
            if lack := missing(note, players):
                print("  left out:", lack)
                continue
            (run / f"inbox/{k}-{n}.js").write_bytes((folder / f"{n}.js").read_bytes())
            (run / f"inbox/{k}-{n}.json").write_text(json.dumps(note))


if __name__ == "__main__":
    os.nice(19)
    dict(first=first, make=make, take=take)[sys.argv[1]](Path(sys.argv[2]))
