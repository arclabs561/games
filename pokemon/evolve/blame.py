"""Which choices cost a program the battles that it lost, measured by playing on.

`blame.js` plays a recorded battle once more and tries other actions in copies of it. In each copy a guess that fits what the program had seen stands for what is hidden,
and both programs play on as they are. What an action is worth is the health left at the end, ours less theirs, in full teams.

One battle takes one of three ways, and the largest of many uncertain numbers is mostly luck. So a few guesses for every action find the choices worth a closer look, more
guesses find the best of those, and only new guesses, which had no part in that, say how much was lost. What they do not confirm is not called a mistake.
"""

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import LifoQueue

import numpy as np

from pokemon.evolve import arena, battles
from pokemon.evolve.record import dump

# Guesses for every action at every choice. Then for the best actions of so many choices, so many actions of each, and how many guesses. Last the guesses that decide, for so many choices.
FIRST, CLOSER, OF_EACH, MORE, LAST, AGAIN = 2, 8, 2, 10, 3, 48
# A mistake is one that costs more than so many errors, and at least so much of a full team.
SURE, WORTH = 2, 0.05
# Choices in one question to a worker, and how many of a kind are needed to speak of it.
PIECE, FEW = 6, 8
# The most turns in a round of a loop, and the fewest rounds.
LOOP, ROUNDS = 6, 3


def middle(x) -> tuple[float, float]:
    """The mean and its error."""
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / len(x) ** 0.5) if len(x) > 1 else float("inf")


def shares(base: list, gain: list) -> list[float]:
    """The share of copies that are won as it was, and with the other action."""
    return [float(np.mean(np.add(base, x) > 0)) for x in (np.zeros(len(gain)), gain)]


def is_mistake(gain: list) -> bool:
    mean, error = middle(gain)
    return mean >= WORTH and mean > SURE * error


def best(rows: list[dict], choices: int, each: int, alike: dict[int, tuple], idle: dict[int, set] | None = None) -> list[tuple[int, list[int]]]:  # fmt: skip
    """The choices where some action looks best beside the one taken, with those actions. Of choices that are `alike` only the best counts, as they teach the same.

    `idle` are actions that do nothing. One of them can come out better, as the opponent always answers in the same way, but nobody learns from that what to do."""
    found = []
    for r in rows:
        some = [k for k in r["gain"] if int(k) not in (idle or {}).get(r["choice"], ())]
        if not some:
            continue
        order = sorted(some, key=lambda k: -np.mean(r["gain"][k]))[:each]
        found.append((float(np.mean(r["gain"][order[0]])), r["choice"], [int(k) for k in order]))
    once: dict = {}
    for _, k, some in sorted(found, key=lambda x: -x[0]):
        once.setdefault(alike.get(k, (k,)), (k, some))
    return [*once.values()][:choices]


def joined(rows: list[dict], more: list[dict]) -> list[dict]:
    """For the choices of `more` the gains of both, action by action."""
    old = {r["choice"]: r for r in rows}
    return [r | dict(gain={k: old[r["choice"]]["gain"][k] + x for k, x in r["gain"].items()}) for r in more]  # fmt: skip


def recorded(file: Path) -> dict:
    """A battle as `Record.battle` wrote it. Everything here reads battles through this."""
    return json.loads(file.read_text())


def choices(b: dict, me: int) -> list[dict]:
    """What `me` could do each time in a recorded battle, and what it did."""
    return [c for t in b["turns"] for c in t["choices"] if b[c["side"]] == me]


def did(c: dict) -> int | None:
    return next((k for k, o in enumerate(c["options"]) if o.get("picked")), None)


def loops(b: dict, me: int) -> list[tuple[int, int, int]]:
    """Stretches in which both sides did the same again and again and `me` switched in each round, as (first turn, last turn, turns in a round)."""
    acts = lambda t, mine: [next(iter(c["options"][did(c) or 0].items()))[:2] for c in t["choices"] if (b[c["side"]] == me) == mine and not c["forced"]]  # noqa: E731  # fmt: skip
    done = [(acts(t, True), acts(t, False)) for t in b["turns"]]
    out: list = []
    at = 1
    while at < len(done):
        found = (0, 0)
        for p in range(1, LOOP + 1):
            end = at + p
            while end < len(done) and done[end] == done[end - p]:
                end += 1
            if end - at >= ROUNDS * p and any(x[0] == "switch" for t in done[at : at + p] for x in t[0]):  # fmt: skip
                found = max(found, (end - at, -p))
        if found[0]:
            out.append((b["turns"][at]["turn"], b["turns"][at + found[0] - 1]["turn"], -found[1]))
        at += found[0] or 1
    return out


class Blame:
    """Asks `blame.js`. `cpu` counts the processor seconds, and nothing new is asked once there are more than `most`.

    Any number of threads may ask about battles at the same time. They share the workers, as one battle keeps only some of them busy."""

    def __init__(self, programs: Path, workers: int, sets: list[dict], most: float = float("inf")):
        # Each a process of its own. The one used last comes first, so that few battles start few processes.
        self.lanes = [battles.Workers(programs, 1, "blame.js") for _ in range(workers)]
        self.free: LifoQueue = LifoQueue()
        for x in self.lanes:
            self.free.put(x)
        self.programs, self.sets, self.most = programs, sets, most

    @property
    def cpu(self) -> float:
        return sum(x.cpu for x in self.lanes)

    @property
    def spent(self) -> bool:
        return self.cpu > self.most

    def one(self, question: dict) -> dict:
        """The reply of the next worker that is free."""
        lane = self.free.get()
        try:
            return lane.ask([question])[0]
        finally:
            self.free.put(lane)

    def ask(self, file: Path, me: int, tests: list, luck: int, **more) -> dict:
        """The battle in `file` again, with these tests of choices of the entity `me`. They are shared out among the workers."""
        b = recorded(file)
        seat = "ab"[b["b"] == me]
        asked = dict(rules=b["rules"], seed=b["seed"], teams=[b["teams"][k] for k in "ab"], players=[str(self.programs / f"entities/{b[k]}/player.js") for k in "ab"],
                     me="ab".index(seat), turns=arena.TURNS, sets=self.sets, luck=luck) | more  # fmt: skip
        pieces = [asked | dict(tests=tests[k : k + PIECE]) for k in range(0, max(1, len(tests)), PIECE)]  # fmt: skip
        with ThreadPoolExecutor(len(pieces)) as pool:
            got = [*pool.map(self.one, pieces)]
        if fault := next((r["error"] for r in got if "error" in r), None):
            raise RuntimeError(f"{file.name}: {fault}")
        if got[0]["ok"]["picks"] != [did(c) for c in choices(b, me)]:
            raise RuntimeError(f"{file.name}: it does not go as it was written down")
        return got[0]["ok"] | dict(
            rows=[x for r in got for x in r["ok"]["rows"]], cpu=sum(r.get("cpu", 0) for r in got)
        )

    def battle(self, file: Path, me: int) -> dict | None:
        """What `me` could have done better in a battle that it lost. Nobody changes after its birth, so it is worked out once and kept beside the battles of the run."""
        kept = file.parent.with_name("blame") / f"{file.stem}-{me}.json"
        if kept.exists():
            return json.loads(kept.read_text())
        if self.spent:
            return None
        b = recorded(file)
        could, rounds = choices(b, me), loops(b, me)
        count = len(could)
        # The same action with the same two in front is the same choice again, above all in a loop.
        alike = {k: (c["names"][0], c["names"][1], c["forced"], did(c)) for k, c in enumerate(could)}  # fmt: skip
        idle = {k: {n for n, o in enumerate(c["options"]) if o.get("works") is False} for k, c in enumerate(could)}  # fmt: skip
        first = self.ask(file, me, [[k, FIRST] for k in range(count)], 1, marks=True)
        near = [[k, MORE, some] for k, some in best(first["rows"], CLOSER, OF_EACH, alike, idle)]
        closer = self.ask(file, me, near, 2)
        more = joined(first["rows"], closer["rows"])
        last = self.ask(file, me, [[k, AGAIN, some] for k, some in best(more, LAST, 1, alike)], 3)
        checked = []
        for r in last["rows"]:
            ((option, gain),) = r["gain"].items()
            mean, error = middle(gain)
            checked.append(dict(choice=r["choice"], option=int(option), gain=round(mean, 3), error=round(error, 3), won=shares(r["base"], gain), guesses=len(gain), mistake=is_mistake(gain)))  # fmt: skip
        found = dict(battle=file.name, me=me, length=first["length"], choices=count, loops=rounds, checked=sorted(checked, key=lambda x: -x["gain"]), first=first["rows"], rated=first["told"], cpu=round(sum(x["cpu"] for x in (first, closer, last)), 1))  # fmt: skip
        kept.parent.mkdir(exist_ok=True)
        dump(kept, found)
        return found

    def what_if(self, file: Path, me: int, choice: int, option: int, guesses: int = AGAIN) -> tuple[float, float, list[float]]:  # fmt: skip
        """What `me` would have gained with another action there, its error, and the share of copies won without and with it."""
        rows = self.ask(file, me, [[choice, guesses, [option]]], 4)["rows"]
        if not rows or not rows[0]["gain"]:
            raise ValueError("that action was taken, or the position cannot be played on")
        ((gain,), base) = rows[0]["gain"].values(), rows[0]["base"]
        return *middle(gain), shares(base, gain)


def number(x: float) -> str:
    return f"{x:.0f}" if abs(x) >= 100 else f"{x:.3g}"


def ratings(rated: list) -> dict[int, str]:
    """How the program rated each action, as notes for `Record.told`. Empty if that cannot be read from it."""
    return {k: f"  rated {number(v)}" for k, v in enumerate(rated) if v is not None}


def notes(found: dict, which: list[dict]) -> dict[int, dict[int, str]]:
    """For `Record.told`: how the program rated each action at these choices, and which was better by how much."""
    out: dict = {}
    for x in which:
        some = ratings(found["rated"][x["choice"]])
        some[x["option"]] = some.get(x["option"], "") + f"  <- better by {x['gain']:.2f} ± {x['error']:.2f}, wins {100 * x['won'][1]:.0f}% of the copies in place of {100 * x['won'][0]:.0f}%"  # fmt: skip
        out[x["choice"]] = some
    return out


def usual(options: list[dict]) -> dict[str, int]:
    """Two actions that anybody would name without knowing how it ends: the attack that does most, and the switch that gives more than it takes by most."""
    hits = {k: o.get("damage", 0) * o.get("accuracy", 1) for k, o in enumerate(options) if o.get("damage") and not o.get("spendsUser")}  # fmt: skip
    trades = {k: o.get("deals", 0) - o.get("takes", 0) for k, o in enumerate(options) if "switch" in o}  # fmt: skip
    return {k: max(some, key=some.__getitem__) for k, some in (("hit", hits), ("trade", trades)) if some}  # fmt: skip


HIT, TRADE = "its attack that does most", "the switch with the most `deals` less `takes`"


def habits(some: list[tuple[list[dict], dict]]) -> list[tuple[str, str, int, float, float]]:
    """Kinds of choices, over all of them and not only the bad ones: what was done, what else could be done, how often, and what that would have gained, with its error.

    The other action is fixed beforehand, so no luck was chosen here. Choices of one battle are alike, so the error is also taken from battle to battle, and the larger one counts.
    """
    found = defaultdict(list)
    for n, (could, blamed) in enumerate(some):
        for r in blamed["first"]:
            c = could[r["choice"]]
            o, other = c["options"][r["picked"]], usual(c["options"])
            kinds = [("sent another one in after a faint", "trade")] if c["forced"] else \
                [("switched", "hit")] if "switch" in o else \
                [("attacked", "trade"), ("attacked, but not with the move that does most", "hit")] if o.get("attack") else [("used a move that does no damage", "hit")]  # fmt: skip
            for what, to in kinds:
                gain = r["gain"].get(str(other.get(to)))
                if gain:
                    found[what, to].append((n, float(np.mean(gain))))
    out = []
    for (what, to), x in found.items():
        gains = np.array([y for _, y in x])
        mean, error = middle(gains)
        sums = [sum(y - mean for m, y in x if m == n) for n in {m for m, _ in x}]
        if len(gains) >= FEW and len(sums) > 1:
            between = (np.square(sums).sum() * len(sums) / (len(sums) - 1)) ** 0.5 / len(gains)
            out.append((what, HIT if to == "hit" else TRADE, len(gains), mean, max(error, float(between))))  # fmt: skip
    return sorted(out, key=lambda x: -x[3])


def mistakes(some: list[dict], most: int) -> list[tuple[int, dict]]:
    """The dearest of all confirmed mistakes in these battles, with the place of its battle."""
    found = [(n, x) for n, r in enumerate(some) for x in r["checked"] if x["mistake"]]
    return sorted(found, key=lambda x: -x[1]["gain"])[:most]


def table(some: list[tuple]) -> str:
    """The rows of `habits` in words. Those that are not clear are only named."""
    out, unclear = [], []
    for what, other, n, mean, error in some:
        if abs(mean) > SURE * error:
            out.append(f"- It {what} {n} times. With {other} instead: {mean:+.3f} ± {error:.3f} each time, so {'that was better' if mean > 0 else 'what it did was better'} on average.")  # fmt: skip
        else:
            unclear.append(f"where it {what} ({n} times, {mean:+.2f} ± {error:.2f})")
    if unclear:
        out.append(f"- Nothing clear {', '.join(unclear)}.")
    return "\n".join(out)
