"""P121's rounds: brief the writers, check a program, judge a round.

python -m pokemon.evolve.rounds brief ROUND | check FILE | judge ROUND
"""

import json
import os
import re
import sys
from pathlib import Path
from statistics import fmean

from pokemon.evolve import battles

RUN = Path.home() / "Data/Pokemon/runs/p121"
AGAINST = ("plan", "estimate", "gen3")
BRIEF = """# Improve a Pokémon battle player

`parent.js` is a rule-based player for three-against-three singles at level 50, in Generation 3
(Emerald) and Generation 2 (Gold) rules. Write five better versions: `1.js` to `5.js` in this folder.

Win rates of the parent now, against three other players (50% is even):
{rates}
{tried}
## Rules for a program

- Export at least `choose(side)`, plus the parent's other exports unchanged in meaning. It returns "move N", "switch N"
  (1-based, as in the parent), or null.
- It must work for any team in both games. Do not write rules for one named team.
- It sees only public facts. Allowed on the opponent's Pokémon: name, species, baseSpecies, level, gender, types, hp (0 to 48),
  maxhp (always 48), status, boosts, volatiles, fainted, isActive, side, getTypes(), hasType(), position. Your own Pokémon also have
  set, moveSlots, baseMoveSlots, storedStats, item, ability, baseAbility, lastItem, hpType, hpPower, happiness, trapped,
  activeTurns, getStat(). A side has id, n, name, pokemon, active, pokemonLeft, sideConditions, foe, battle, and your own has
  activeRequest. `side.foe.pokemon` lists only opponents that have appeared. A battle has dex, field.weather,
  field.effectiveWeather(), turn, gen, log. Reading or writing anything else ends the program's trial, even inside try/catch.
- `battle.log` is Showdown's public log. HP there is a percentage for both sides, as in "|-damage|p2a: Snorlax|63/100 brn", unlike the
  opponent's `hp` field, which is in 48ths. Private "|split|" lines are already removed.
- Not allowed: require, process, eval, Function, constructor, prototype, Date, Math.random, async, console. Keep it deterministic.
- Keep it fast: at most about twice the parent's time per choice. No battle simulation of whole games.
- Strength comes first, and a longer program is fine if it wins more. Do not add code that you do not expect to win battles,
  and delete rules that do not earn their place.
- Leave the comments that explain why a rule exists, and add one where your change needs it.

## How to work

1. Read `parent.js` in full{lesson_step}.
2. For each version, copy the parent and edit it. Make the five different from each other in idea, not only in numbers.
   One clear change or a few that belong together is better than a rewrite. Look for real errors of game knowledge in the parent too.
3. Run the check on each: `{check} FILE`. It plays a few battles and prints only errors. Fix what it reports.
4. Write `ideas.json`: {{"1": "one sentence", ...}} saying what each version changes and why.

Use nothing outside this folder except that check. Do not run other battles or read other folders. Do not commit anything.
"""
LESSONS = """

`lessons.json` holds costly choices the parent made in battles it lost. For each, every option was played out many times in guessed
battles that fit what the player had seen. `chose` is the parent's option, `better` the best one, `gain` how much more often `better`
won, `error` its standard error. `before` is the public battle log up to the choice, `foeMovesSeen` the moves each
opponent had shown, and `after` what happened next in the real battle, which the player could not know. The playouts continue with the parent's own rules, so a gain can partly reflect those.
Find causes that several of them share and fix those causes. Do not patch single positions."""


def tried(number: int) -> str:
    """Every earlier idea and what it gained, shown to all writers alike."""
    lines = []
    for r in range(1, number):
        result = rows(f"round{r}.json")
        for folder in sorted((RUN / f"programs/r{r}").iterdir()):
            ideas = (
                json.loads((folder / "ideas.json").read_text())
                if (folder / "ideas.json").is_file()
                else {}
            )
            parent = result["parents"][int(folder.name[0])]
            for k in range(1, 6):
                name = f"r{r}/{folder.name}/{k}"
                table = result["second"] if name in result["second"] else result["screen"]
                mine = table.get(name, {})
                if mine.get("score") is None:
                    note = "failed: " + str(mine.get("error", "missing"))
                else:
                    note = f"{100 * (mine['score'] - table[parent]['score']):+.1f} points against its parent"
                lines.append(
                    f"- {name}: {note}. {' '.join(str(ideas.get(str(k), 'no note')).split())[:400]}"
                )
    if not lines:
        return ""
    return (
        "\n## Tried so far\n\nGains under about 2 points may be luck. Build on what worked and do not repeat what failed.\n\n"
        + "\n".join(lines)
        + "\n"
    )


def rows(name: str) -> dict:
    return json.loads((RUN / name).read_text())


def save(name: str, value) -> None:
    (RUN / name).write_text(json.dumps(value, indent=1))


def total(result: dict) -> float | None:
    return None if result["error"] else fmean(fmean(v) for v in result["scores"].values())


def size(path: Path) -> int:
    """Words and symbols in the code. Comments and layout are free."""
    code = re.sub(r"/\*.*?\*/|(?<![:\"'])//[^\n]*", "", path.read_text(), flags=re.S)
    return len(re.findall(r"\w+|[^\w\s]", code))


def table(result: dict) -> dict:
    cells = {"/".join(k): round(fmean(v), 4) for k, v in result["scores"].items()}
    return dict(
        score=total(result),
        error=result["error"],
        cpu=round(result["cpu"], 1),
        slips=result["slips"],
        long=result["long"],
        cells=cells,
    )


def parents(number: int) -> list[str]:
    return ["gen0", "gen0"] if number == 1 else rows(f"round{number - 1}.json")["next"]


def brief(number: int) -> None:
    teams = {g: battles.splits(g) for g in battles.GAMES}
    names = parents(number)
    workers = battles.Workers(RUN / "programs")
    play = {n: RUN / f"programs/{n}.js" for n in set(names)}
    rates = battles.score(workers, play, teams, "train", AGAINST, 300, f"p121-brief-{number}")
    for i, name in enumerate(names):
        found, info = battles.lessons(
            play[name],
            RUN / f"lessons/r{number}-{i}",
            teams,
            AGAINST,
            30,
            f"p121-lessons-{number}-{i}",
        )
        # One lesson per position, so a single long battle cannot fill the list.
        seen, chosen = set(), []
        for x in found:
            key = (x["me"]["species"], x["foe"]["species"])
            if key not in seen:
                seen.add(key)
                chosen.append(x)
        print(name, info, len(chosen), "lessons", flush=True)
        for arm in ("lessons", "none"):
            out = RUN / f"programs/r{number}/{i}-{arm}"
            out.mkdir(parents=True, exist_ok=True)
            (out / "parent.js").write_bytes(play[name].read_bytes())
            cells = "\n".join(
                f"- {k}: {100 * v:.1f}%" for k, v in table(rates[name])["cells"].items()
            )
            check = f"{sys.executable} {battles.HERE / 'check.py'}"
            step = " and `lessons.json`" if arm == "lessons" else ""
            text = BRIEF.format(rates=cells, check=check, lesson_step=step, tried=tried(number))
            if arm == "lessons":
                text = text.replace("\n## How to work", LESSONS + "\n\n## How to work")
                (out / "lessons.json").write_text(json.dumps(chosen[:14], indent=1))
            (out / "brief.md").write_text(text)


def check(path: Path) -> None:
    teams = {g: battles.splits(g) for g in battles.GAMES}
    r = battles.score(
        battles.Workers(path.resolve().parent, 2),
        {"it": path.resolve()},
        teams,
        "train",
        AGAINST,
        20,
        "p121-check",
    )["it"]
    old = battles.score(
        battles.Workers(path.resolve().parent, 2),
        {"it": path.resolve().parent / "parent.js"},
        teams,
        "train",
        AGAINST,
        20,
        "p121-check",
    )["it"]
    print(
        r["error"]
        or f"No errors. Time per battle: {r['cpu'] / old['cpu']:.1f} times the parent's. Refused commands: {r['slips']}."
    )


def judge(number: int) -> None:
    teams = {g: battles.splits(g) for g in battles.GAMES}
    names = parents(number)
    fresh = {
        f"r{number}/{i}-{arm}/{k}": RUN / f"programs/r{number}/{i}-{arm}/{k}.js"
        for i in (0, 1)
        for arm in ("lessons", "none")
        for k in range(1, 6)
    }
    absent = [n for n, p in fresh.items() if not p.is_file()]
    old = {n: RUN / f"programs/{n}.js" for n in names}
    play = old | {n: p for n, p in fresh.items() if n not in absent}
    workers = battles.Workers(RUN / "programs")
    screen = {
        n: table(r)
        for n, r in battles.score(
            workers, play, teams, "train", AGAINST, 150, f"p121-screen-{number}"
        ).items()
    }
    ranked = sorted(
        (n for n in fresh if n not in absent and screen[n]["score"] is not None),
        key=lambda n: -screen[n]["score"],
    )
    second = {n: play[n] for n in [*old, *ranked[:6]]}
    again = {
        n: table(r)
        for n, r in battles.score(
            workers, second, teams, "train", AGAINST, 600, f"p121-second-{number}"
        ).items()
    }
    scores = {n: r["score"] for n, r in again.items() if r["score"] is not None}
    sizes = {n: size(p) for n, p in play.items()}

    def writer(n):
        return n.rsplit("/", 1)[0]

    order = sorted(scores, key=lambda n: -scores[n])
    following = [order[0], next(n for n in order if writer(n) != writer(order[0]))]
    save(
        f"round{number}.json",
        dict(
            sizes=sizes, parents=names, screen=screen, second=again, absent=absent, next=following
        ),
    )
    for n in [*old, *fresh]:
        print(
            n,
            screen.get(n, {}).get("error") or f"{100 * screen[n]['score']:.1f}"
            if n in screen
            else "absent",
            f"{100 * again[n]['score']:.1f}" if n in again else "",
            "size",
            sizes.get(n),
            flush=True,
        )
    print("next parents", following)


if __name__ == "__main__":
    os.nice(19)
    {
        "brief": lambda x: brief(int(x)),
        "check": lambda x: check(Path(x)),
        "judge": lambda x: judge(int(x)),
    }[sys.argv[1]](sys.argv[2])
