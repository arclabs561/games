"""One decision at a time. A policy receives only a View and legal actions."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import combinations
from random import Random

from .rules import ENV, LEADERS, TACTICS, TROOPS, VALUE, WILD, best, won


@dataclass(frozen=True)
class Flag:
    sides: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())
    environment: tuple[str, ...] = ()
    owner: int = -1

    @property
    def size(self) -> int:
        return 4 if "Mud" in self.environment else 3

    @property
    def fog(self) -> bool:
        return "Fog" in self.environment

    def cards(self) -> tuple[str, ...]:
        return self.sides[0] + self.sides[1] + self.environment

    def change(self, p: int, side: tuple[str, ...]) -> "Flag":
        return replace(self, sides=(self.sides[0], side) if p else (side, self.sides[1]))


@dataclass(frozen=True)
class Move:
    card: str
    target: int = -1
    source: int = -1
    subject: str = ""


@dataclass(frozen=True)
class View:
    player: int
    turn: int
    phase: str
    hand: tuple[str, ...]
    flags: tuple[Flag, ...]
    discards: tuple[str, ...]
    played: tuple[int, ...]
    leaders: tuple[bool, ...]
    counts: tuple[int, ...]
    opponent_size: int
    advanced: bool
    placements: tuple[tuple[str, int, int], ...]

    def unseen(self) -> tuple[str, ...]:
        visible = set(self.discards)
        for f in self.flags:
            visible.update(f.cards())
        return tuple(c for c in TROOPS if c not in visible)


class Game:
    def __init__(self, seed: int = 0, *, advanced: bool = False, tactics: bool = True):
        rng = Random(seed)
        self.decks = [list(TROOPS), list(TACTICS) if tactics else []]
        for deck in self.decks:
            rng.shuffle(deck)
        self.hands = [[self.decks[0].pop() for _ in range(7)] for _ in range(2)]
        self.flags = [Flag() for _ in range(9)]
        self.discards: list[str] = []
        self.played = [0, 0]
        self.leaders = [False, False]
        self.controller: dict[str, int] = {}
        self.skip_draw = False
        self.placed: dict[str, int] = {}
        self.player = 0
        self.turn = 1
        self.advanced = advanced
        self.phase = "claim" if advanced else "play"
        self.remaining = 0
        self.stalled = False
        self.winner: int | None = None

    def view(self) -> View:
        return View(
            self.player,
            self.turn,
            self.phase,
            tuple(self.hands[self.player]),
            tuple(self.flags),
            tuple(self.discards),
            tuple(self.played),
            tuple(self.leaders),
            tuple(map(len, self.decks)),
            len(self.hands[1 - self.player]),
            self.advanced,
            tuple((c, self.controller[c], self.placed[c]) for f in self.flags for c in f.cards()),
        )

    def claims(self) -> Iterator[Move]:
        p = self.player
        pool = self.view().unseen()
        for i, f in enumerate(self.flags):
            mine, other = f.sides[p], f.sides[1 - p]
            if f.owner != -1 or len(mine) != f.size:
                continue
            a = best(mine, (), f.size, f.fog)
            b = best(other, pool, f.size, f.fog)
            if a > b or (
                a == b
                and (
                    len(other) < f.size
                    or max(self.placed[c] for c in mine) < max(self.placed[c] for c in other)
                )
            ):
                yield Move("claim", i)

    def plays(self) -> Iterator[Move]:
        p = self.player
        opened = [i for i, f in enumerate(self.flags) if f.owner == -1]
        slots = [i for i in opened if len(self.flags[i].sides[p]) < self.flags[i].size]
        troop = False
        for c in self.hands[p]:
            if c in VALUE:
                troop = bool(slots)
                for i in slots:
                    yield Move(c, i)
                continue
            if self.played[p] > self.played[1 - p]:
                continue
            if c in WILD:
                if c in LEADERS and self.leaders[p]:
                    continue
                for i in slots:
                    yield Move(c, i)
            elif c in ENV:
                for i in opened:
                    yield Move(c, i)
            elif c == "Scout":
                if sum(map(len, self.decks)) >= 3:
                    yield Move(c)
            else:
                who = p if c == "Redeploy" else 1 - p
                for j in opened:
                    f = self.flags[j]
                    for subject in f.cards():
                        if self.controller[subject] != who:
                            continue
                        if c != "Traitor":
                            yield Move(c, -1, j, subject)
                        if c == "Deserter" or (c == "Traitor" and subject not in VALUE):
                            continue
                        for i in opened if subject in ENV else slots:
                            if c == "Traitor" or i != j:
                                yield Move(c, i, j, subject)
        if not troop:
            yield Move("pass")

    def legal(self) -> tuple[Move, ...]:
        if self.winner is not None or self.stalled:
            return ()
        if self.phase == "claim":
            return (*self.claims(), Move("done"))
        if self.phase == "play":
            return tuple(self.plays())
        if self.phase == "return":
            return tuple(Move(c) for c in self.hands[self.player])
        return tuple(
            Move(name) for name, d in zip(("troop", "tactic"), self.decks, strict=True) if d
        )

    def _put(self, i: int, c: str) -> None:
        f = self.flags[i]
        p = self.player
        self.controller[c] = p
        self.placed[c] = self.turn
        self.flags[i] = (
            replace(f, environment=f.environment + (c,))
            if c in ENV
            else f.change(p, f.sides[p] + (c,))
        )

    def _remove(self, j: int, c: str) -> None:
        f = self.flags[j]
        who = self.controller[c]
        if c in ENV:
            f = replace(f, environment=tuple(x for x in f.environment if x != c))
            for p, side in enumerate(f.sides):
                if len(side) > f.size:
                    keep = max(combinations(side, f.size), key=lambda s: best(s, (), f.size, f.fog))
                    self.discards.extend(x for x in side if x not in keep)
                    f = f.change(p, keep)
        else:
            f = f.change(who, tuple(x for x in f.sides[who] if x != c))
        self.flags[j] = f

    def _end(self) -> None:
        self.player = 1 - self.player
        self.turn += 1
        self.phase = "claim" if self.advanced else "play"

    def _draw_or_end(self) -> None:
        if self.skip_draw or not any(self.decks):
            self._end()
        else:
            self.phase = "draw"

    def _after_play(self) -> None:
        if self.advanced:
            self._draw_or_end()
        else:
            self.phase = "claim"

    def step(self, m: Move) -> None:
        if m not in self.legal():
            raise ValueError(f"Illegal {self.phase} move: {m}")
        p = self.player
        hand = self.hands[p]
        c = m.card
        if self.phase == "claim":
            if c == "done":
                if self.advanced:
                    self.phase = "play"
                else:
                    self._draw_or_end()
            else:
                self.flags[m.target] = replace(self.flags[m.target], owner=p)
                if won(tuple(f.owner for f in self.flags), p):
                    self.winner = p
            return
        if self.phase == "draw":
            hand.append(self.decks[int(c == "tactic")].pop())
            self._end()
            return
        if self.phase == "scout":
            hand.append(self.decks[int(c == "tactic")].pop())
            self.remaining -= 1
            if not self.remaining:
                self.phase = "return"
                self.remaining = 2
            return
        if self.phase == "return":
            hand.remove(c)
            self.decks[int(c in TACTICS)].append(c)
            self.remaining -= 1
            if not self.remaining:
                self._after_play()
            return
        self.skip_draw = c in ("Scout", "pass")
        if c == "pass":
            self._after_play()
            return
        hand.remove(c)
        if c in TACTICS:
            self.played[p] += 1
            if c in LEADERS:
                self.leaders[p] = True
        if c in VALUE or c in WILD or c in ENV:
            self._put(m.target, c)
        else:
            self.discards.append(c)
            if c == "Scout":
                self.phase = "scout"
                self.remaining = 3
                return
            self._remove(m.source, m.subject)
            if m.target < 0:
                self.discards.append(m.subject)
            else:
                self._put(m.target, m.subject)
        self._after_play()
