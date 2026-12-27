"""P130: players and teams evolve against each other, and every edit is judged on its own.

python -m pokemon.evolve.bank OUT START.json UNTIL [WORKERS]

Each line has one leader and a bank of a few hundred edits to it. An edit is a few pieces of text to replace, so
many edits fit in one program. The leader plays, and at each of its choices every edited copy is asked what it would do.
A copy that agrees all the way through would have played the same battle, so only the others play it themselves.
The gap in health left at the end, over all battles, is what an edit adds. The worse half of the edits drops out each round, and
the clearly good ones go into the program, so that later rounds judge the rest beside them.
They were picked for good results, and good results are partly luck. So they go in again one after another in new battles,
and an edit stays if it still adds more than its length costs. Asking for a clear gain from each would drop most small, real ones.
The result leads the line if it also beats the old leader in new battles, by wins. One such check cannot prove a small gain, so luck
gets in as well. The way back to earlier leaders is therefore judged in every cycle, whole and in parts, and what does not hold up goes out.

Text that never changes a choice cannot win a battle, but it costs length. So edits that only shorten the program are tried last,
all together, in new battles, and stay out only if one of these battles goes differently (`cut`).

The bank has four sources. A language model writes edits, tries them on battles and revises them (`talk.py`). Pairs of copies
with all numbers moved in opposite directions show which way each number should go (`tuned`). An edit in several places is also judged in parts (`parts`).
The rest are random edits.
After the lines, the teams evolve.
OUT/costs.jsonl holds what each part of a cycle cost.
Every few cycles the leaders meet a trained network that never breeds (`outside.py`), as a check from outside, and the best teams
are sought, also under random conditions (`questions.py`).
OUT/settings.json may change any constant below, from the next cycle on. To try a change, copy OUT and change one there.

START.json maps each line's name to {"program": path, "edits": [paths of edited copies]}.
"""

import json
import os
import pickle
import re
import sys
import time
from contextlib import contextmanager
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from pokemon import tournament
from pokemon.evolve import battles, coevolve, ledger, outside, questions, table, tune
from pokemon.evolve.coevolve import PRICE, Teams, World, evolve_teams, size, trees

# The games whose rules and Pokémon the programs must play well with. A game that joins later starts with random teams.
GAMES = list(tournament.GAMES)
BANK, ROUNDS, BATTLES, CHECK = 400, 10, 96_000, 2500
# New contests in which each edit that went in must show its worth again.
AGAIN = 1000
# How many errors above zero an edit must be to go in before the last round, and in it.
CLEAR, LAST = 3, 0
# How many edits may go in per round before the last. Two cures for one fault both look good until one of them is in.
# The last round takes all that look good and fit together: many small gains show in their sum, and `steps` sorts them out.
MOST = 2
# How many leaders back the way back is tried, whole and in parts.
BACK = 3
# Edits per cycle that only shorten the program, and parts per edit that are judged next to the whole.
CUTS, PARTS = 12, 12
# Asking a copy about every choice of a battle takes this share of the time that playing the battle takes.
ASKING = 0.025
# The spread of true effects between edits, in points, and the variance of one contest's gap in health. Both only keep
# an edit that changed few battles so far from looking surer than it is.
SPREAD, NOISE = 1.2, 200
# Generations of teams per cycle. One generation is only 62 contests per game, against 100,000 for the programs.
BREEDS = 80
# The language model that writes edits, "" for none, or "replay:RUN" for the replies saved in another run, and the contests that it may try each edit on.
MODEL, TALK = "sonnet", 6000
# Pairs of copies that show which way to move the numbers, and the contests each copy plays.
PAIRS, TUNING = 48, 125
# How far to move a number per error that its slope is above zero, as a power of e. Each is an edit of its own.
STEPS = (0.1, 0.2, 0.4)
# Cycles between the checks that the run does not learn from, 0 for none, and in them the contests per game for each leader, alone and looking ahead.
OUTSIDE, MEET, MEET_AHEAD = 3, 50, 10
# The share of contests that may fail through a player that is already in the run before the run stops.
FAULTS = 0.05
# The settings of the look-ahead, see `ahead.js`.
THINK = dict(guesses=8, turns=300, margin=0.05, slip=0.2, sure=1.0)
# Random conditions per game for which the best team is sought whenever Kakuna is met, next to the best team without any. 0 for neither.
QUESTIONS = 1
# Whether the model sees what strong people do. This is a hint from outside, so a fork without it shows what a run finds alone.
PEOPLE = 1
# Battles per game that supply those choices. With 6, two in five edits seemed to change nothing, among them a useful one.
WATCH = 60
# Contests from which a table of what each of the leader's choices is worth is made, see `table.py`, 0 for no table. With
# it, MANY times BANK new edits are written and the table picks those that play battles, but for a share UNRANKED of them,
# taken by chance so that the two can be compared. A table of a quarter of this size could not tell good edits from bad.
TABLE, POSITIONS, REPEATS, MANY, UNRANKED = 0, 4, 2, 10, 0.2
TOKEN = re.compile(r"\s+|\d*\.?\d+|\w+|[^\w\s]")

Span = tuple[int, int, str]


def spans(base: str, child: str) -> list[Span]:
    """What to replace in `base` to get `child`: (from, to, new text)."""
    a, b = TOKEN.findall(base), TOKEN.findall(child)
    head = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    if head is None:
        head = min(len(a), len(b))
    tail = 0
    while tail < min(len(a), len(b)) - head and a[-1 - tail] == b[-1 - tail]:
        tail += 1
    places = np.cumsum([0, *map(len, a)]).tolist()
    ops = SequenceMatcher(None, a[head : len(a) - tail], b[head : len(b) - tail], autojunk=False)
    return [
        (places[head + i], places[head + j], "".join(b[head + k : head + m]))
        for tag, i, j, k, m in ops.get_opcodes()
        if tag != "equal"
    ]


def apply(base: str, edit: list[Span]) -> str:
    out, last = [], 0
    for a, b, new in sorted(edit):
        out += [base[last:a], new]
        last = b
    return "".join(out) + base[last:]


def clash(one: list[Span], other: list[Span]) -> bool:
    """Whether two edits touch the same or neighbouring text."""
    return any(a <= d and c <= b for a, b, _ in one for c, d, _ in other)


def move(edit: list[Span], taken: list[Span]) -> list[Span]:
    """The same edit after `taken` went into the program."""
    return [
        (a + (d := sum(len(new) - (y - x) for x, y, new in taken if y < a)), b + d, s)
        for a, b, s in edit
    ]


def parts(base: str, edit: list[Span]) -> list[list[Span]]:
    """Each place of an edit alone, and the edit without each place, as far as they are whole programs.

    Changes on one line, or on lines that follow each other, count as one place.
    """
    places: list = []
    for x in sorted(edit):
        if places and "\n" not in base[places[-1][-1][1] : x[0]].rstrip(" "):
            places[-1].append(x)
        else:
            places.append([x])
    if len(places) < 2:
        return []
    some = [[p] for p in places]
    if len(places) > 2:
        some += [[p for p in places if p is not q] for q in places]
    out = [[x for p in group for x in p] for group in some]
    whole = trees([dict(how="whole", mother=apply(base, e)) for e in out])
    return [spans(base, x["child"]) for x in whole if "child" in x]


def estimate(n, total, squares) -> tuple:
    """The mean gap of `n` contests and its error, from their sum and their sum of squares."""
    return total / n, np.sqrt(((squares + 4 * NOISE) / n - (total / n) ** 2) / n)


def judge(clashes: np.ndarray, cost: np.ndarray, measure, runs, known=0) -> tuple:
    """Find the edits that help, for BATTLES battles in all.

    `measure(live, contests, taken)` plays the program with the edits `taken` against the same program with one more
    edit, for each edit in `live`. It returns each edit's gap per contest, the share of battles it changed, and whether it
    crashed. `runs(taken)` tells whether those edits work in one program.
    `known` holds what earlier contests showed of each edit: their number, the sum of its gaps and the sum of their squares.
    Returns the edits taken, those still in the running, and each edit's last estimate with its error.
    """
    live, taken, spent = np.arange(len(cost)), [], 0.0
    sums, changed = np.zeros((3, len(cost))) + known, np.full(len(cost), 0.25)
    m, s = np.zeros(len(cost)), np.full(len(cost), np.inf)
    for r in range(ROUNDS):
        if not len(live):
            break
        share = (BATTLES - spent) / (ROUNDS - r)
        contests = max(4, int(share / 2 / (1 + (changed[live] + ASKING).sum())))
        gaps, changed[live], crashed = measure(live, contests, taken)
        spent += 2 * contests * (1 + (changed[live] + ASKING).sum())
        sums[:, live] += [np.full(len(live), contests), gaps.sum(1), (gaps**2).sum(1)]
        n, total, squares = sums[:, live]
        m[live], s[live] = estimate(n, total, squares)
        live = live[~crashed]
        gain, last = m - cost, r == ROUNDS - 1
        new = []
        for i in live[np.argsort(-(gain / s)[live])]:
            if (len(new) == MOST and not last) or gain[i] <= (LAST if last else CLEAR) * s[i]:
                break
            if not clashes[i, taken + new].any() and runs([*taken, *new, int(i)]):
                new.append(int(i))
        if new:
            taken += new
            live = live[~np.isin(live, taken)]
            live = live[~clashes[np.ix_(live, taken)].any(1)]
            # The others now stand beside a different program, so they start again from what was known before.
            sums[:] = known
        if not last:
            # An uncertain edit counts for less, as its estimate is partly luck.
            order = np.argsort(-(gain / np.sqrt(1 + (s / SPREAD) ** 2))[live])
            live = np.sort(live[order[: max(12, len(order) // 2)]])
    return taken, live, m, s


def fight(workers, rows: list[tuple], limit: float = 600) -> np.ndarray:
    """Each program's win rate in percent on each of its slots. A program that breaks a rule gets NaN.

    So does one whose opponent fails, but if that happens often, the run stops.
    """
    asked = [
        dict(
            job="match", rules=slots[0]["rules"], turns=300, player=str(player), against=against,
            games=[
                g for s in slots
                for g in (dict(team=s["x"], rival=s["y"], seed=s["seed"]),
                          dict(team=s["y"], rival=s["x"], seed=s["seed"]))
            ],
        )
        for player, against, slots in rows
    ]  # fmt: skip
    out, bad = [], []
    for q, r in zip(asked, workers.ask(asked, limit), strict=True):
        if "ok" not in r:
            who = "against" if r.get("fault") == 1 else "player"
            print(f"{q[who]} failed in a battle: {r['error']}", flush=True)
            bad += [q[who]] * (who == "against")
        won = [w for w, *_ in r["ok"]] if "ok" in r else [np.nan] * len(q["games"])
        out.append([50 * (won[i] + won[i + 1]) for i in range(0, len(won), 2)])
    if len(bad) > FAULTS * len(rows):
        raise RuntimeError(f"Opponents failed in {len(bad)} of {len(rows)} requests: {bad[0]}")
    return out


class Arena(World):
    """Leaders and old players, with the slots in which edited programs are compared."""

    def slots(self, rng, teams: dict, weights: np.ndarray, count: int, chosen: bool = True) -> list[dict]:  # fmt: skip
        """Opponents, teams and luck. Half the teams are today's, or none without `chosen`. The others are random."""
        out = []
        for k in range(count):
            t = teams[[*teams][k % len(teams)]]
            pair = (
                t.now[rng.choice(len(t.now), 2, replace=False)]
                if chosen and k // len(teams) % 2 == 0
                else t.draw(rng, 2)
            )
            x, y = (t.pool.team(p) for p in pair)
            out.append(
                dict(rules=t.pool.spec["rules"]["simulator"], x=x, y=y,
                     seed=rng.integers(0, 65536, 4).tolist(),
                     rival=int(rng.choice(len(weights), p=weights)))
            )  # fmt: skip
        return out

    def scores(self, players: list[Path], slots: list[dict]) -> np.ndarray:
        """Every player on every slot, one row per player."""
        return self.each([(p, slots) for p in players])

    def each(self, games: list[tuple[Path, list[dict]]]) -> np.ndarray:
        rows, where = [], []
        for n, (p, slots) in enumerate(games):
            kinds: dict = {}
            for k, s in enumerate(slots):
                kinds.setdefault((s["rival"], s["rules"]), []).append(k)
            for (rival, _), ks in kinds.items():
                for i in range(0, len(ks), 20):
                    part = ks[i : i + 20]
                    rows.append((p, self.path(rival), [slots[k] for k in part]))
                    where.append((n, part))
        out = np.full((len(games), max(len(s) for _, s in games)), np.nan)
        for (n, part), won in zip(where, fight(self.workers, rows), strict=True):
            out[n, part] = won
        return out

    def watched(
        self,
        player: Path,
        copies: list[Path],
        slots: list[dict],
        keep: bool = False,
    ) -> tuple:
        """What each copy of `player` adds, playing only the battles that it changes.

        Returns the gaps in health left per contest, in points, the share of battles changed, each copy's error or None,
        and one row for each changed battle: the first choice that differs, the situation there and the gap that followed.
        With `keep`, a row also holds the whole position.
        A contest in which the player itself or its opponent fails shows no gap. If that happens often, the run stops.
        """

        def games(x: dict) -> list[dict]:
            return [
                dict(team=a, rival=b, seed=x["seed"])
                for a, b in ((x["x"], x["y"]), (x["y"], x["x"]))
            ]

        def job(x: dict, **more) -> dict:
            return (
                dict(rules=x["rules"], turns=300, against=self.path(x["rival"]), player=str(player))
                | more
            )

        asked, about = [], []
        for k, x in enumerate(slots):
            asked.append(job(x, job="match", games=games(x)))
            about.append((k, None))
            for i in range(0, len(copies), 100):
                part = range(i, min(i + 100, len(copies)))
                asked.append(
                    job(
                        x,
                        job="forks",
                        samples=0,
                        keep=keep,
                        children=[str(copies[c]) for c in part],
                        games=games(x),
                    )
                )
                about.append((k, part))
        own = np.zeros((len(slots), 2))
        changed = np.zeros((len(copies), len(slots), 2), bool)
        errors, facts = [None] * len(copies), {}
        lost: dict = {}
        for (k, part), r in zip(about, self.workers.ask(asked, 600), strict=True):
            if "ok" not in r:
                lost[k] = f"{player} failed against {self.path(slots[k]['rival'])}: {r['error']}"
                continue
            if part is None:
                own[k] = [left for *_, left in r["ok"]]
                continue
            for c, e in zip(part, r["ok"]["errors"], strict=True):
                errors[c] = errors[c] or e
            for side, g in enumerate(r["ok"]["games"]):
                for c, f in zip(part, g["forks"], strict=True):
                    if f:
                        changed[c, k, side] = True
                        facts[c, k, side] = dict(
                            copy=c, contest=k, a=f["did"][0], b=f["did"][1], state=f["state"]
                        )
                        if keep:
                            facts[c, k, side] |= dict(seen=f["seen"], picks=f["picks"])
        changed[:, [*lost]] = False
        facts = {at: x for at, x in facts.items() if at[1] not in lost}
        wanted: dict = {}
        for c, k, side in np.argwhere(
            changed & np.array([e is None for e in errors])[:, None, None]
        ):
            wanted.setdefault((int(k), int(side)), []).append(int(c))
        parts = [
            (at, some[i : i + 100]) for at, some in wanted.items() for i in range(0, len(some), 100)
        ]
        asked = [job(slots[k], job="family", children=[str(copies[c]) for c in some], games=[games(slots[k])[side]]) for (k, side), some in parts]  # fmt: skip
        got: dict = {}
        for ((k, side), some), r in zip(parts, self.workers.ask(asked, 600), strict=True):
            if r.get("fault") == 1:
                lost[k] = f"{self.path(slots[k]['rival'])} failed: {r['error']}"
                continue
            if "ok" not in r:
                # One copy may stop the worker, so ask for each on its own.
                alone = [job(slots[k], job="match", player=str(copies[c]), games=[games(slots[k])[side]]) for c in some]  # fmt: skip
                for c, one in zip(some, self.workers.ask(alone, 600), strict=True):
                    got[c, k, side] = {"ok": one["ok"][0]} if "ok" in one else one
                continue
            for c, x in zip(some, r["ok"]["games"][0], strict=True):
                got[c, k, side] = x
        if lost:
            print(
                f"{len(lost)} of {len(slots)} contests lost:", next(iter(lost.values())), flush=True
            )
        if len(lost) > FAULTS * len(slots):
            raise RuntimeError(next(iter(lost.values())))
        gaps = np.zeros((len(copies), len(slots)))
        for (c, k, side), x in got.items():
            if "ok" in x:
                facts[c, k, side]["gap"] = gap = x["ok"][3] - own[k, side]
                gaps[c, k] += 50 * gap
            else:
                errors[c] = errors[c] or x["error"]
        rows = [x for x in facts.values() if "gap" in x and errors[x["copy"]] is None]
        return gaps, changed.mean((1, 2)), errors, rows


def rivals(world: World, leaders: dict) -> np.ndarray:
    """Half the contests are against the starting and old players, a quarter against today's leaders and a quarter against past ones."""
    p = np.zeros(len(world.players))
    old = [i for i, x in enumerate(world.players) if x["how"] in ("anchor", "start")]
    now = list(leaders.values())
    past = [i for i in range(len(p)) if i not in old and i not in now] or now
    for some, share in ((old, 0.5), (now, 0.25), (past, 0.25)):
        p[some] += share / len(some)
    return p


def acts(world: World, states: Path, files: list[Path]) -> list:
    """What each program chooses in the same positions, or its error."""
    parts = [files[i : i + 8] for i in range(0, len(files), 8)]
    asked = [dict(job="choices", states=str(states), players=list(map(str, p))) for p in parts]
    return [
        x
        for part, r in zip(parts, world.workers.ask(asked), strict=True)
        for x in r.get("ok", ["stopped"] * len(part))
    ]


def key(edit) -> str:
    return json.dumps(edit)


def judged(world: World, name: str, leader: int) -> set[str]:
    """Edits that earlier cycles judged against this same leader. Those worth another look are in the bank already."""
    log, tried = world.out / "log.jsonl", world.out / "edits.jsonl"
    if not log.exists():
        return set()
    rows = map(json.loads, log.open())
    cycles = {x["cycle"] for x in rows if x["line"] == name and x["leader"] == leader}
    return {key(x["edit"]) for x in map(json.loads, tried.open()) if x["line"] == name and x["cycle"] in cycles}  # fmt: skip


def ranked(world: World, rng, made: dict, base: str, new: list, count: int) -> list[dict]:
    """The `count` new edits that the bank looks at, in turn: the best by the table, and some taken by chance."""
    files = [world.out / f"trial/t{k}.js" for k in range(len(new))]
    for f, x in zip(files, new, strict=True):
        f.write_text(apply(base, x["edit"]))
    got = table.scores(world, made, files)
    some = [x | dict(score=round(float(g), 3)) for x, g in zip(new, got, strict=True) if not np.isnan(g)]  # fmt: skip
    queues = dict(
        table=iter(sorted(some, key=lambda x: -x["score"])),
        random=iter([some[i] for i in rng.permutation(len(some))]),
    )
    out, placed = [], set()
    for n in range(min(count, len(some))):
        how = "random" if int((n + 1) * UNRANKED) > int(n * UNRANKED) else "table"
        x = next((x for x in queues[how] if id(x) not in placed), None)
        if x is None:
            break
        placed.add(id(x))
        out.append(x | dict(pick=how))
    return out


def supply(world: World, rng, teams: dict, leader: int, others: list[int], old: list, weights: np.ndarray) -> tuple[list, list]:  # fmt: skip
    """A full bank: edits that were not settled last time, then new ones that run and act differently.

    Also returns edits that only seem to shorten the program, those that save most first.
    """
    base, bank = world.source(leader), list(old)
    states, trial = coevolve.meet(world, rng, teams, leader, WATCH), world.out / "trial"
    trial.mkdir(exist_ok=True)
    seen: set = set()
    cuts, length = [], size(base)
    waiting, bank, done = bank, [], judged(world, world.players[leader]["line"], leader)
    made = None
    if TABLE:
        slots = world.slots(rng, teams, weights, TABLE)
        seed = int(rng.integers(2**31))
        made = table.make(world, Path(world.path(leader)), slots, POSITIONS, REPEATS, seed)
    for _ in range(8):
        want = BANK - len(bank)
        if want <= 0:
            break
        # About one in five moves a number. The others change the syntax tree, and may copy a part of another line's leader.
        asks = [
            dict(how="change", mother=base, seed=int(rng.integers(2**31)), times=1,
                 father=world.source(int(rng.choice(others))) if others else base)
            for _ in range((MANY if made else 2) * want)
        ]  # fmt: skip
        new = [
            dict(edit=spans(base, x["child"]), did=x["did"])
            for x in trees(asks) if x.get("did")
        ]  # fmt: skip
        places = tune.genes(base)
        for k in rng.integers(0, len(places), len(asks) // 4 if places else 0):
            a, b = places[k]
            value = tune.decimal(float(base[a:b]) * float(np.exp(rng.normal(0, 0.5))))
            did = [dict(edit="number", old=base[a:b], new=value)]
            new.append(dict(edit=[(a, b, value)], did=did))
        new = [x for x in new if key(x["edit"]) not in done]
        rng.shuffle(new)
        if made:
            # As many are asked what they would do as without a table.
            new = ranked(world, rng, made, base, new, 5 * want // 2)
        tries, waiting = waiting + new, []
        files = [trial / f"s{k}.js" for k in range(len(tries))]
        for f, x in zip(files, tries, strict=True):
            f.write_text(apply(base, x["edit"]))
        own, *all_acts = acts(world, states, [Path(world.path(leader)), *files])
        assert isinstance(own, list), own
        for x, p in zip(tries, all_acts, strict=True):
            if not isinstance(p, list) or not x["edit"] or str(p) in seen:
                if x["did"][0]["edit"] == "model":
                    why = p if not isinstance(p, list) else "same choices as another edit"
                    print("left out", x["did"][0]["new"], why, flush=True)
                continue
            moved = float(np.mean([i != j for i, j in zip(own, p, strict=True)]))
            if moved and len(bank) < BANK:
                seen.add(str(p))
            # These states can miss a rare effect that a conversation or an earlier cycle has seen.
            moved = moved or x.get("moved") or 0
            if not moved and size(apply(base, x["edit"])) < length:
                cuts.append(x)
            if moved and len(bank) < BANK:
                bank.append(x | dict(moved=round(moved, 4)))
    some: list = []
    for x in sorted(cuts, key=lambda x: size(apply(base, x["edit"]))):
        if len(some) < CUTS and not any(clash(x["edit"], y["edit"]) for y in some):
            some.append(x)
    return bank, some


def pieces(world: World, name: str, leader: int, old: list) -> list[dict]:
    """Parts of the edits a language model wrote, and of the way back from the leader to those before it."""
    base, done, out = world.source(leader), judged(world, name, leader), []
    whole = [(x["edit"], x["did"][0].get("idea", x["did"][0]["new"])) for x in old if x["did"][0]["edit"] == "model"]  # fmt: skip
    # Edits get in on a good estimate, so each must hold up in new battles. A leader that was only trimmed has the leader
    # before it as its parent, so one step back is not enough.
    older, back = world.players[leader]["parents"], []
    while older and len(back) < BACK:
        back.append(older[0])
        older = world.players[older[0]]["parents"]
    whole += [(spans(base, world.source(p)), "back to an earlier leader") for p in back]
    for edit, idea in whole:
        some = [e for e in parts(base, edit) if key(e) not in done]
        done |= {key(e) for e in some}
        for n in np.random.default_rng(len(base)).permutation(len(some))[:PARTS] if len(some) > PARTS else range(len(some)):  # fmt: skip
            out.append(dict(edit=some[n], did=[dict(edit="part", new=idea)]))
    return out


def shorter(world: World, slots: list[dict], name: str, text: str, cuts: list[dict]) -> tuple:
    """The program `text` with those `cuts` that change none of the battles of `slots`, and the list of them.

    No change in 2,000 battles means, with 95% confidence, a change in fewer than 0.15% of all.
    """
    program, trial = world.out / f"trial/{name}.js", world.out / "trial"
    program.write_text(text)
    good, left = [], list(cuts)
    # Each copy has one more cut than the one before. The first that differs names the bad one, and the rest go on without it.
    while left:
        copies = [trial / f"{name}-cut{n}.js" for n in range(len(left))]
        for n, f in enumerate(copies, 1):
            f.write_text(apply(text, [t for x in good + left[:n] for t in x["edit"]]))
        _, share, errors, _ = world.watched(program, copies, slots)
        same = [e is None and s == 0 for e, s in zip(errors, share, strict=True)]
        n = same.index(False) if False in same else len(left)
        good, left = good + left[:n], left[n + 1 :]
    return apply(text, [t for x in good for t in x["edit"]]), good


def tuned(world: Arena, rng, teams: dict, leaders: dict, name: str) -> list[dict]:
    """Edits that move many numbers at once, each the way that did better in copies with all numbers moved.

    One number alone adds too little to show in a few hundred battles. Here every battle tells something about every number.
    """
    base = world.source(leaders[name])
    places, trial = tune.genes(base), world.out / "trial"
    if not places or not PAIRS:
        return []
    trial.mkdir(exist_ok=True)
    z = rng.standard_normal((PAIRS, len(places)))
    files = [trial / f"{name}-{k}{sign}.js" for k in range(PAIRS) for sign in ("up", "down")]
    for k, f in enumerate(files):
        f.write_text(tune.build(base, places, tune.STEP * (1 - 2 * (k % 2)) * z[k // 2]))
    slots = world.slots(rng, teams, rivals(world, leaders), TUNING)
    gaps, _, errors, _ = world.watched(Path(world.path(leaders[name])), files, slots)
    whole = np.array(
        [a is None and b is None for a, b in zip(errors[::2], errors[1::2], strict=True)]
    )
    if whole.sum() < 3:
        return []
    slope = (gaps[::2] - gaps[1::2]).mean(1)[whole, None] * z[whole]
    # A number that no battle depends on has slope 0 and stays.
    surer = slope.mean(0) / (slope.std(0, ddof=1) / len(slope) ** 0.5 + 1e-9)
    moves = np.where(abs(surer) >= 1, surer.clip(-2, 2), 0)
    out = []
    for step in STEPS:
        new = [(a, b, tune.decimal(float(base[a:b]) * float(np.exp(step * x)))) for (a, b), x in zip(places, moves, strict=True) if x]  # fmt: skip
        if new:
            out.append(dict(edit=new, did=[dict(edit="tuned", new=f"{len(new)} numbers, step {step}")]))  # fmt: skip
    return out


def letters(out: Path, name: str) -> list[Path]:
    """The edits that wait in the inbox for one line."""
    return [f for f in sorted((out / "inbox").glob("*.json")) if json.loads(f.read_text()).get("line") == name]  # fmt: skip


def converse(world: Arena, teams: dict, leaders: dict, name: str, number: int, model: str, contests: int) -> dict:  # fmt: skip
    """Let a language model work on one leader. Its edits go to the inbox. Returns the tokens used."""
    from pokemon.evolve import talk

    log = world.out / "talks.jsonl"
    if log.exists() and any((x["cycle"], x["line"]) == (number, name) for x in map(json.loads, log.open())):  # fmt: skip
        # A cycle that was cut short keeps its conversation.
        return {}
    rng = np.random.default_rng([133, number, *name.encode()])
    slots = world.slots(rng, teams, rivals(world, leaders), contests)
    if model.startswith("replay:"):
        say = talk.saved(Path(model.removeprefix("replay:")) / f"talks/{number}-{name}")
    else:
        say = talk.claude(model)
    try:
        talk.talk(world, name, leaders[name], slots, say, number)
    except (talk.NoReplyError, ValueError) as e:
        # The cycle goes on with the other sources.
        print(number, name, "no conversation:", e, flush=True)
    return dict(say.used)


def known(world: World, leaders: dict, leader: int) -> dict:
    """Whom a looking leader takes its opponent for: itself, the old players and the other leaders."""
    others = [str(Path(world.path(i)).resolve()) for i in leaders.values() if i != leader]
    return dict(library=["", *coevolve.ANCHORS, *others])


def abroad(world: Arena, teams: dict, leaders: dict, number: int, count: int) -> None:
    """Log how the leaders and the programs they began as do against Kakuna, and the leaders looking ahead.

    Nothing in the run reads it. The starting programs play once, since battles are kept.
    """
    starts = {x["line"]: i for i, x in enumerate(world.players) if x["how"] == "start"}
    players = {i: Path(world.path(i)) for i in (*starts.values(), *leaders.values())}
    pairs = {i: starts[name] for name, i in leaders.items() if i != starts[name]}
    found = outside.check(world.out / "outside", teams, players, MEET, count, over=pairs)
    for i in leaders.values() if MEET_AHEAD else ():
        more = known(world, leaders, i) | THINK
        found |= outside.check(world.out / "outside", teams, {i: players[i]}, MEET_AHEAD, count, more)  # fmt: skip
    if found:
        print(number, "against Kakuna", found, flush=True)
        with (world.out / "outside.jsonl").open("a") as f:
            f.write(json.dumps(dict(cycle=number, starts=starts, leaders=leaders, found=found)) + "\n")  # fmt: skip


def wondered(world: Arena, teams: dict, weights, number: int) -> None:
    """Log the best team of each game, without a condition and with random ones."""
    for game, t in teams.items() if QUESTIONS else ():
        rng = np.random.default_rng([139, number, *game.encode()])
        wanted = [{}, *(questions.invent(rng, questions.known(t)) for _ in range(QUESTIONS))]
        for question in wanted:
            try:
                row = questions.answer(world, rng, t, weights, number, question)
            except ValueError as e:
                row = dict(cycle=number, game=game, question=question, failed=str(e))
            print(number, "best team", row, flush=True)
            with (world.out / "questions.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")


@contextmanager
def spending(world: Arena, number: int, part: str, line: str | None = None):
    """Log the time and processor seconds of one part of a cycle, with what the caller adds to the row."""

    def cpu():
        # Other programs count once they have ended: Kakuna's battles, the tree tool and the language model's client.
        ended = os.times()
        return world.workers.cpu + ended.children_user + ended.children_system

    row, start, before = dict(cycle=number, part=part, line=line), time.time(), cpu()
    yield row
    row |= dict(seconds=round(time.time() - start, 1), cpu=round(cpu() - before, 1))
    with (world.out / "costs.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def ideas(world: World, name: str, leader: int) -> list[dict]:
    """Edits a language model wrote for this leader since the last cycle. See `talk.py`."""
    out, base = [], world.source(leader)
    for note in letters(world.out, name):
        x, file = json.loads(note.read_text()), note.with_suffix(".js")
        # An edit to an older leader does not fit this one.
        copy = (
            trees([dict(how="clean", mother=file.read_text())])[0] if x["leader"] == leader else {}
        )
        if "child" in copy:
            did = [dict(edit="model", new=file.stem, idea=x["idea"])]
            out.append(
                dict(
                    edit=spans(base, copy["child"]),
                    did=did,
                    known=x.get("known"),
                    moved=x.get("moved"),
                )
            )
        else:
            print(name, "left out", file.stem, copy.get("error", "written for another leader"))
    return out


def cycle(world: Arena, rng, teams: dict, leaders: dict, name: str, old: list, number: int) -> list:
    """Judge one line's bank and put the good edits in. Returns the edits still worth a look."""
    leader = leaders[name]
    base, weights = world.source(leader), rivals(world, leaders)
    old = ideas(world, name, leader) + old
    old += pieces(world, name, leader, old)
    bank, cuts = supply(
        world, rng, teams, leader, [i for n, i in leaders.items() if n != name], old, weights
    )
    edits = [x["edit"] for x in bank]
    clashes = np.array([[i != j and clash(e, f) for j, f in enumerate(edits)] for i, e in enumerate(edits)])  # fmt: skip
    trial, broken = world.out / "trial", set()
    program, file = trial / f"{name}.js", trial / f"{name}-new.js"

    def measure(live, contests, taken):
        own = [t for i in taken for t in edits[i]]
        program.write_text(apply(base, own))
        copies = [trial / f"{name}-{i}.js" for i in live]
        for f, i in zip(copies, live, strict=True):
            f.write_text(apply(base, own + edits[i]))
        gaps, share, errors, facts = world.watched(
            program, copies, world.slots(rng, teams, weights, contests)
        )
        if len(live) == len(bank) and not taken:
            # Every edit counts here, good or bad, so nothing in this table was picked for its luck.
            (world.out / f"swaps-{name}.md").write_text(ledger.swaps(facts))
        crashed = np.array([e is not None for e in errors])
        broken.update(np.array(live)[crashed].tolist())
        return gaps, share, crashed

    def steps(taken):
        """What each edit adds to those that went in before it, in new contests, or None if it cannot be told."""
        program.write_text(base)
        copies = [trial / f"{name}-{i}.js" for i in taken]
        for n, f in enumerate(copies, 1):
            f.write_text(apply(base, [t for i in taken[:n] for t in edits[i]]))
        gaps, _, errors, _ = world.watched(program, copies, world.slots(rng, teams, weights, AGAIN))
        bad = [False, *(e is not None for e in errors)]
        gains = np.diff(gaps, axis=0, prepend=0)
        return [None if bad[k] or bad[k + 1] else g for k, g in enumerate(gains)]

    def runs(taken):
        file.write_text(apply(base, [t for i in taken for t in edits[i]]))
        return isinstance(acts(world, world.out / "states.json", [file])[0], list)

    # Longer programs pay for their length, as in P126.
    cost = np.array([100 * PRICE * (size(apply(base, e)) - size(base)) / 1000 for e in edits])
    known = np.array([x.get("known") or (0, 0, 0) for x in bank], float).T
    picked, live, m, s = judge(clashes, cost, measure, runs, known)
    for i, g in zip(picked, steps(picked) if picked else [], strict=True):
        if g is not None:
            m[i], s[i] = estimate(len(g), g.sum(), (g**2).sum())
    take = [i for i in picked if m[i] > cost[i]]
    row: dict = dict(cycle=number, line=name, leader=leader, bank=len(bank), picked=len(picked), hoped=float(m[take].sum()),
                     error=float(s[take].mean()) if take else None, taken=[bank[i]["did"] for i in take], won=False)  # fmt: skip
    if take:
        file.write_text(apply(base, [t for i in take for t in edits[i]]))
        both = world.scores(
            [file, Path(world.path(leader))], world.slots(rng, teams, weights, CHECK)
        )
        gap = both[0] - both[1]
        gap = gap[~np.isnan(gap)]
        gain, error = float(gap.mean()), float(gap.std() / max(1, len(gap)) ** 0.5)
        # Any gain will do. To ask for a clear one would lose most small gains, and what got in by luck can go out again (`pieces`).
        # The leader or an opponent may fail as well, which is not the new program's fault.
        crashed = bool(np.isnan(both[0]).sum() > np.isnan(both[1]).sum())
        row |= dict(gain=gain, gain_error=error, won=not crashed and gain > float(cost[take].sum()), crashed=crashed)  # fmt: skip
    left = [i for i in [*live, *picked] if m[i] > 0]
    if row["won"]:
        leaders[name] = world.add(
            file.read_text(), born=number, parents=[leader], how="tree", line=name
        )
        taken = [t for i in take for t in edits[i]]
        left = [i for i in left if i not in take and not clashes[i, take].any()]
        edits = [move(e, taken) for e in edits]
        # What was known of an edit was its gain over the old leader.
        for x in bank:
            x["known"] = None
        cuts = [x | dict(edit=move(x["edit"], taken)) for x in cuts if not clash(x["edit"], taken)]
    text = world.source(leaders[name])
    short, cuts = shorter(world, world.slots(rng, teams, weights, AGAIN), name, text, cuts) if cuts else (text, [])  # fmt: skip
    if cuts:
        leaders[name] = world.add(
            short, born=number, parents=[leaders[name]], how="tree", line=name
        )
        # The program plays as before, so what is known of the other edits still holds.
        gone = [t for x in cuts for t in x["edit"]]
        left = [i for i in left if not clash(edits[i], gone)]
        edits = [move(e, gone) for e in edits]
    row["cut"] = [x["did"] for x in cuts]
    row |= dict(new=leaders[name], size=size(world.source(leaders[name])))
    with (world.out / "log.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    with (world.out / "edits.jsonl").open("a") as f:
        for i, x in enumerate(bank):
            facts = dict(
                cycle=number,
                line=name,
                m=round(m[i], 2),
                s=round(s[i], 2),
                taken=i in take,
                crashed=i in broken,
            )
            f.write(json.dumps(x | facts) + "\n")
    print(number, name, {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items() if k not in ("taken", "cut")}, f"took {len(take)}, cut {len(cuts)}", flush=True)  # fmt: skip
    # Next to a new leader an edit may have lost its effect, so what was seen of it no longer counts.
    return [bank[i] | dict(edit=edits[i], moved=0 if row["won"] else bank[i].get("moved")) for i in left]  # fmt: skip


def begin(out: Path, start: Path, label: int) -> dict:
    (out / "players").mkdir(parents=True, exist_ok=True)
    world, rng = Arena(out), np.random.default_rng(label)
    for name in coevolve.ANCHORS:
        world.add("", old=name, how="anchor", parents=[])
    leaders, banks = {}, {}
    for name, x in json.loads(start.read_text()).items():
        first, *copies = trees(
            [dict(how="clean", mother=Path(p).read_text()) for p in (x["program"], *x["edits"])]
        )
        leaders[name] = world.add(first["child"], how="start", parents=[], name=name, line=name)
        if x.get("before"):
            # The program that an earlier run began with, so that a model can see what evolution has changed since.
            (whole,) = trees([dict(how="clean", mother=Path(x["before"]).read_text())])
            (out / f"before-{name}.js").write_text(whole["child"])
        banks[name] = [
            dict(edit=spans(first["child"], c["child"]), did=[dict(edit="model", new=Path(p).stem)])
            for p, c in zip(x["edits"], copies, strict=True) if "child" in c
        ]  # fmt: skip
    s = dict(world=world, rng=rng, leaders=leaders, banks=banks, teams={}, cycle=0)
    playing(s)
    return s


def playing(s: dict) -> dict:
    """The teams of each game in GAMES. A game that is new to the run starts with random teams."""
    for g in GAMES:
        if g not in s["teams"]:
            s["teams"][g] = Teams(g, s["rng"])
    return {g: s["teams"][g] for g in GAMES}


def tidy(out: Path, number: int) -> None:
    """Drop what a cycle that was cut short wrote to the logs. It runs again from the last saved state."""
    # What was spent stays spent, so the costs are kept.
    for name in ("log", "edits", "outside", "questions"):
        if (file := out / f"{name}.jsonl").exists():
            lines = file.read_text().splitlines(keepends=True)
            whole = [x for x in lines if x.endswith("\n") and json.loads(x)["cycle"] < number]
            file.write_text("".join(whole))


def settings(out: Path, number: int) -> None:
    """Take the constants of this run from OUT/settings.json, and log each change."""
    file, log = out / "settings.json", out / "changes.jsonl"
    new = json.loads(file.read_text()) if file.exists() else {}
    for k in new:
        if not k.isupper() or k not in globals():
            raise ValueError(f"settings.json: there is no constant {k}")
    globals().update(new)
    now = {k: v for k, v in globals().items() if k.isupper() and k != "TOKEN"}
    last = json.loads(log.read_text().splitlines()[-1]) if log.exists() else {}
    if last.get("constants") != json.loads(json.dumps(now)):
        with log.open("a") as f:
            f.write(json.dumps(dict(cycle=number, constants=now)) + "\n")


def run(out: Path, start: Path, until: int, count: int, label: int = 130) -> None:
    """Continue a run to cycle `until`. The state is saved after every cycle."""
    saved = out / "state.pkl"
    if saved.exists():
        s = pickle.loads(saved.read_bytes())
        # Runs saved before December 2026 carry a list of contests that nothing reads.
        s["world"].__dict__.pop("contests", None)
    else:
        # The settings say which games to begin with.
        out.mkdir(parents=True, exist_ok=True)
        settings(out, 0)
        s = begin(out, start, label)
    world = s["world"]
    world.out = out
    tidy(out, s["cycle"])
    for number in range(s["cycle"], until):
        settings(out, number)
        teams = playing(s)
        mail, args = [], (teams, s["leaders"])
        world.workers = battles.Workers(out, count)
        for name in s["leaders"]:
            if MODEL:
                with spending(world, number, "talk", name) as row:
                    row |= converse(world, *args, name, number, MODEL, TALK)
            with spending(world, number, "tune", name):
                moves = tuned(world, s["rng"], *args, name)
            mail += letters(out, name)
            with spending(world, number, "bank", name):
                s["banks"][name] = cycle(world, s["rng"], *args, name, moves + s["banks"][name], number)  # fmt: skip
        # Teams evolve with today's leaders playing them, each leader on both sides.
        weights = np.zeros(len(world.players))
        weights[list(s["leaders"].values())] = 1 / len(s["leaders"])
        with spending(world, number, "teams"):
            for t in teams.values():
                for _ in range(BREEDS):
                    evolve_teams(world, s["rng"], t, weights)
        if OUTSIDE and number % OUTSIDE == 0:
            with spending(world, number, "questions"):
                wondered(world, teams, weights, number)
            with spending(world, number, "outside"):
                abroad(world, *args, number, min(count, 3))
        s["cycle"] = number + 1
        world.workers = None
        (out / "state.tmp").write_bytes(pickle.dumps(s))
        (out / "state.tmp").replace(saved)
        # Only now are the edits from the inbox safe in the banks.
        (out / "adopted").mkdir(exist_ok=True)
        for note in mail:
            for f in (note.with_suffix(".js"), note):
                if f.exists():
                    f.rename(out / "adopted" / f.name)


if __name__ == "__main__":
    os.nice(19)
    # The saved state must name this module, not `__main__`, so that other programs can open it.
    from pokemon.evolve.bank import run

    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int((sys.argv[4:] or [3])[0]))
