"""Players and teams that evolve together, from random beginnings.

    python -m pokemon.evolve.entities OUT SEED WORKERS [generations=6] [size=30] [cups=6] [islands=1 or main,challengers,young,gold] [team=6] [games=emerald,gold] [model=haiku] [critic=sonnet] [by=strength] [luck]

An entity is a player with its own team for each game. The player's genome is a tree of small blocks (`grow.py`), the team's genome is its members, each any
Pokémon of the game with any legal moves, item, ability, nature, training and inborn values (`universe.py`). Nothing says how to play or what is strong.

    beginning     DRAW times as many random entities as an island holds; whoever loses a match is out, until the island is full
    each generation, on each island
        a few knockouts, each with its own draw. In half of them everyone plays with its own team, in the others the teams are dealt out evenly (`deal`).
            champions of the past take part as guests, so that nobody gets by with beating only its relatives
        fitness   the mean of the rounds that the player won, with whatever team, and the rounds won with its team, by whatever player
        the two that got furthest live on, the others die, and children take their places
            parents   two for the player, drawn by the rounds of players, and two for the team, drawn by the rounds of teams. One more round won makes a
                      parent `pull` times as likely
            child     a pair of player and team that stays together, or both halves mated. Then one change, in the player or in the team, never in both
    every EPOCH generations the best of all islands meet. The last island takes over the settings of the first, a little changed, and gets its best entity

What a person has to set wrong, an island sets for itself: how likely each kind of change is, how strongly winners are preferred and how often pairs stay together.
The rules of the game, the blocks, winning as the goal and the exam at the end are fixed, and the exam is never used for breeding.

A run also watches itself. Dummy genes do nothing and are inherited like the others, so a gene that spreads no faster than they do has only been lucky. If changes
or matings do not happen as often as they should, `progress.jsonl` has an alarm. Every run leaves a trace of itself in OUT: `record.py` lists the files.
"""

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.evolve import battles, coevolve, grow, talk
from pokemon.evolve.record import Record, dump
from pokemon.evolve.universe import Universe

# Battles in a match: each seat, with own teams and with swapped ones. Health left settles a tie. With 12, strengths agree hardly better with separate battles
# (0.93 instead of 0.92 for players, 0.84 instead of 0.81 for teams), and three times as many entities do more against luck.
MATCH = 4
# With as many battles won as lost, a match is even if the health left differs by less than this share.
EVEN = 0.02
# A tournament battle stops after so many turns, and the health left decides. Random players often never attack: a third of their battles
# went on to turn 300, at 30 times the cost of a normal one, which takes about 10 turns.
TURNS = 80
# Pokémon in a team. With random sets of three, the best player that we have does not beat one that always takes the strongest move (50.2 +- 1.8%), so nothing
# better could be selected. With six it wins 60.0 +- 1.9%.
TEAM = 6
# Entities that live on, and random entities drawn for each place at the beginning.
STAY, DRAW = 2, 4
# What each island sets for itself: how much likelier one more round won makes a parent, the chance that a pair stays together, that a child changes at all, that the
# change is in the player rather than the team, and the weight of each kind of change. Never below LEAST, as most changes hurt and rates would shrink to nothing.
SETTINGS = {
    "pull": 4.0,
    "pair": 0.3,
    "change": 0.8,
    "player": 0.7,
    **dict.fromkeys(grow.CHANGES, 1.0),
}
LEAST, SHIFT = 0.1, 0.4
# Generations between two meetings of the islands, guests in each knockout, and dummy genes of an entity.
EPOCH, GUESTS, DUMMIES = 3, 2, 20
# Battles with arbitrary choices before the beginning, which show what there is to see and what it tells.
LOOK = 240
# The share of new Pokémon among the changes of a team. The others change one part of a member.
MEMBER = 0.3
# The share of changes of a team that only let another one begin.
LEAD = 0.1
# What an island is for. On a `main` one everybody plays everybody. `challengers` only play the latest champions of the main ones, and so look for their weak spots.
# `young` begins anew after each meeting, so that new blood grows up among its own kind. An island with the name of a game only plays that game.
ROLES = ("main", "challengers", "young")
# Champions that the challengers face.
RIVALS = 4
# With a language model, the branches that it writes in each generation, and the share of changes that stay random all the same.
IDEAS, BLIND = 5, 0.5


def strengths(rows: list[tuple], kin: tuple = ({}, {})) -> tuple[dict, dict]:
    """How good each player and each team is, from rows of (player, its team, rival, its team, battles won, battles).

    The log-odds of a win are player + team - rival - its team. Before any battle each is 0, give or take 1, so few battles move it little.
    With `kin`, the parents of each player and of each team, a child is expected to be like the mean of its parents instead, give or take 1.
    """
    ids = sorted({x for r in rows for x in r[:4]})
    at, n = {x: k for k, x in enumerate(ids)}, len(ids)
    signs = np.zeros((len(rows), 2 * n))
    for row, (p, x, q, y, _, _) in zip(signs, rows, strict=True):
        for k, sign in ((at[p], 1), (n + at[x], 1), (at[q], -1), (n + at[y], -1)):
            row[k] += sign
    won, played = np.array([r[4:] for r in rows], float).T
    prior = np.zeros((2 * n, 2 * n))
    for k, of in enumerate(kin):
        off = np.eye(n)
        for x in ids:
            old = [at[p] for p in of.get(x, ()) if p in at]
            off[at[x], old] -= 1 / max(1, len(old))
        prior[k * n : (k + 1) * n, k * n : (k + 1) * n] = off.T @ off
    b = np.zeros(2 * n)
    for _ in range(20):
        chance = 1 / (1 + np.exp(-signs @ b))
        bend = (signs.T * (played * chance * (1 - chance))) @ signs + prior
        b += np.linalg.solve(bend, signs.T @ (won - played * chance) - prior @ b)
    return dict(zip(ids, b[:n].tolist(), strict=True)), dict(zip(ids, b[n:].tolist(), strict=True))


def alike(some: dict, like: dict) -> dict:
    """The numbers of `some` for everyone in `like`, moved and stretched to the mean and spread of `like`."""
    x, y = np.array([some.get(i, 0.0) for i in like]), np.array([*like.values()])
    return dict(zip(like, (y.mean() + y.std() * (x - x.mean()) / (x.std() or 1)).tolist(), strict=True))  # fmt: skip


def meaning() -> str:
    """The parts of state.md that hold in the language of trees as well."""
    parts = (battles.HERE / "state.md").read_text().strip().split("\n\n")
    return "\n\n".join(x for x in parts if not any(y in x for y in ("module.exports", "against[", "!==")))  # fmt: skip


def deal(rng, live: list[dict], count: int) -> list[dict]:
    """Whose team each player gets in each of `count` knockouts: its own once, and otherwise other ones, as evenly as can be.

    All sit in a random circle, and in each knockout everyone takes the team so many seats further on. With no more knockouts than
    entities, nobody has a team twice, and no team has a player twice.
    """
    n, circle = len(live), rng.permutation(len(live))
    steps: list = []
    while len(steps) < count:
        steps += [0, *(1 + rng.permutation(n - 1))]
    return [
        {live[circle[k]]["id"]: live[circle[(k + step) % n]] for k in range(n)}
        for step in steps[:count]
    ]


def parents(rng, play: dict, team: dict, pull: float) -> tuple[tuple, tuple, int]:
    """Two for the player of a child, drawn by what players did, two for its team, drawn by what teams did, and one by both, for a pair that stays together.

    Each genome has parents of its own. With one parent drawn by its player, one by its team, and both genomes mated from the two, children were
    no better than the middle of a good and an average parent.
    """

    def draw(by: dict, count: int) -> tuple:
        p = np.array([pull**x for x in by.values()])
        return tuple(rng.choice([*by], count, replace=False, p=p / p.sum()).tolist())

    return draw(play, 2), draw(team, 2), draw({i: (play[i] + team[i]) / 2 for i in play}, 1)[0]


def settings(rng, old: dict) -> dict:
    """The same settings, each a little changed."""
    new = {k: v * float(np.exp(rng.normal(0, SHIFT))) for k, v in old.items()}
    top = {"pull": 16.0, "pair": 0.9, "change": 1.0, "player": 0.9}
    low = {"pull": 1.5, "change": 0.4}
    return {k: round(min(max(v, low.get(k, LEAST)), top.get(k, 10.0)), 3) for k, v in new.items()}


class World:
    def __init__(
        self, out: Path, workers: int, seed: int, games: tuple, team: int = TEAM, **settings
    ):
        self.out, self.rng, self.all = out, np.random.default_rng(seed), []
        self.ideas: list[tuple] = []
        # The coins that fell and the changes that were tried for the current child.
        self.coins: list[dict] = []
        self.tried: list[dict] = []
        self.rows: list[tuple] = []
        # Where the next entities are born, and who lives there.
        self.island, self.near = 0, []  # fmt: skip
        self.now, self.set, self.by = 0, dict(SETTINGS), settings.get("by", "rounds")
        # What was meant to happen and what did, for the alarms.
        self.meant: Counter = Counter()
        # What each player would choose in the positions of positions.json.
        self.does: dict[int, list[int]] = {}
        numbers = {
            k: v for k, v in globals().items() if k.isupper() and isinstance(v, int | float | dict)
        }
        self.record = Record(out, dict(seed=seed, games=games, team=team) | settings | numbers)
        self.games = {g: Universe(g, team) for g in games}
        self.workers = battles.Workers(out, workers)
        self.grower = grow.Grower(self.facts(), self.rng)

    def facts(self) -> grow.Facts:
        """What there is to see, from battles of random teams between players that choose without looking."""
        walker = self.out / "walker.js"
        walker.write_text("module.exports = { act: (s, notes) => { notes.n = (notes.n || 0) + 7; return (s.turn * 5 + notes.n) % s.actions.length; } };\n")  # fmt: skip
        asked = []
        for game, seed in self.seeds(LOOK):
            team, rival = (self.games[game].team(self.rng) for _ in range(2))
            asked.append(dict(job="states", rules=self.games[game].rules, turns=30, picks=True, player=str(walker), against=str(walker), games=[dict(team=team, rival=rival, seed=seed)]))  # fmt: skip
        met = [battle for r in self.workers.ask(asked, 60) for battle in r["ok"]]
        told = grow.told(met)
        for s in (s for battle in met for s in battle):
            del s["picked"]
        found = grow.Facts([s for battle in met for s in battle], told)
        # Some whole battles, in which all players are asked what they would do.
        dump(self.out / "positions.json", met[::16])
        dump(self.out / "facts.json", {f"{v}.{k}": x for (v, k), x in sorted(found.known.items())})
        return found

    def born(self, tree: list, teams: dict, generation: int, parents: tuple = (), how: str = "random", **made) -> dict:  # fmt: skip
        n = len(self.all)
        if not parents:
            made |= dict(player_parents=[], team_parents=[], dummies=[f"{n}.{k}" for k in range(DUMMIES)], birth="random")  # fmt: skip
        e = dict(id=n, born=generation, died=None, island=self.island, parents=list(parents), how=how, **made, tree=tree, teams=teams, fit={}, skill={}, power={}, habits={}, children=[])  # fmt: skip
        file = self.file(e)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(grow.program(tree))
        self.all.append(e)
        old = [self.all[i] for i in parents]
        self.record.birth(e, old)
        for p in old:
            p["children"].append(e["id"])
        return e

    def file(self, e: dict) -> Path:
        return self.record.program(e)

    def play(self, matches: list, limit: float = 120, turns: int = TURNS) -> list[np.ndarray]:
        """Plays (player, its teams, rival, its teams, [(game, seed), ...]). Rows of (won, health left) per battle, and a lost battle for a fault."""
        asked, where = [], []
        for n, (a, x, b, y, some) in enumerate(matches):
            for game in dict.fromkeys(g for g, _ in some):
                team, rival = (z[game] if isinstance(z[game][0], list) else [z[game]] for z in (x, y))  # fmt: skip
                seeds = [s for g, s in some if g == game]
                rows = [dict(team=self.shuffled(team[k % len(team)]), rival=self.shuffled(rival[k % len(rival)]), seed=s) for k, s in enumerate(seeds)]  # fmt: skip
                asked.append(dict(job="match", rules=self.games[game].rules, turns=turns, player=str(a), against=str(b), games=rows))  # fmt: skip
                where.append(n)
        # The first battle of each match, so that it can be replayed.
        self.samples = {
            n: dict(q, job="trace", games=q["games"][:1])
            for n, q in reversed([*zip(where, asked, strict=True)])
        }
        out: list = [[] for _ in matches]
        for n, q, r in zip(where, asked, self.workers.ask(asked, limit), strict=True):
            if "ok" in r:
                out[n] += [(g[0], g[3]) for g in r["ok"]]
            elif r.get("fault") == 1 and q["against"] in coevolve.ANCHORS:
                raise RuntimeError(f"{q['against']} failed: {r['error']}")
            elif r["error"].startswith(("EPERM", "ENOENT", "EACCES")):
                raise RuntimeError(f"A player cannot be read, which is no lost battle: {r['error']}")  # fmt: skip
            else:
                # Whoever breaks a rule loses these battles. A mutation can do so in rare positions only, which no check at birth sees.
                out[n] += [(1, 1) if r.get("fault") == 1 else (0, -1)] * len(q["games"])
        return [np.array(x, float) for x in out]

    def shuffled(self, team: list[dict]) -> list[dict]:
        """The order of moves means nothing in the game, but a program that rates two alike takes the first."""
        return [m | dict(moves=self.rng.permutation(m["moves"]).tolist()) for m in team]

    def behave(self, some: list[dict]) -> None:
        """What each would choose in the same recorded positions, and in how many percent of them that differs from each parent."""
        parts = [some[k : k + 10] for k in range(0, len(some), 10)]
        asked = [dict(job="choices", states=str(self.out / "positions.json"), players=[str(self.file(e)) for e in x]) for x in parts]  # fmt: skip
        for x, r in zip(parts, self.workers.ask(asked, 60), strict=True):
            for e, got in zip(x, r["ok"], strict=True):
                if isinstance(got, str):
                    raise RuntimeError(f"#{e['id']}: {got}")
                self.does[e["id"]] = got
                e["differs"] = {p: round(100 * float(np.mean(np.array(got) != self.does[p])), 1) for p in e["player_parents"]}  # fmt: skip
                self.record.save(e)

    def seeds(self, count: int, rng=None, first: int = 0, game: str | None = None) -> list:
        rng, games = rng or self.rng, [game] if game else [*self.games]
        return [
            (games[(first + k) % len(games)], rng.integers(0, 65536, 4).tolist())
            for k in range(count)
        ]

    def cups(
        self, live: list[dict], count: int, name: str = "", until: int = 1, guests: tuple = (), duels: bool = False, game: str | None = None,
    ) -> dict:  # fmt: skip
        """Mean rounds won in `count` knockouts that are played at the same time. With an odd number one has a bye, which is no win.

        The knockouts end when `until` are left. `self.left` has who that was in each.
        Nothing is noted in the lives of `guests`. With `duels`, each of the others plays one of them instead, `count` times. With `game`, only that one is played.
        """
        won = Counter({e["id"]: 0 for e in live})
        fields = [[live[i] for i in self.rng.permutation(len(live))] for _ in range(count)]
        # The entity whose team each one plays with in each knockout.
        if duels:
            hosts = [e for e in live if not any(e is x for x in guests)]
            fields = [[x for e in hosts for x in (e, self.grower.pick(guests))] for _ in range(count)]  # fmt: skip
        breeds = until == 1
        until = len(fields[0]) // 2 if duels else until
        dealt = count // 2 if breeds else 0
        owner = [{e["id"]: e for e in live}] * (count - dealt) + deal(self.rng, live, dealt + 1)[1:]
        carried = Counter({e["id"]: 0 for e in live})
        level, met = 0, []
        while len(fields[0]) > until:
            self.record.tell("", f"Round of {len(fields[0])}", "")
            pairs = [(f[k], f[k + 1]) for f in fields for k in range(0, len(f) - 1, 2)]
            matches = []
            for n, (a, b) in enumerate(pairs):
                own = owner[n // (len(pairs) // count)]
                # Both seats play, as the first seat can matter, each with its own team and with the other's.
                for p, q in ((a, b), (b, a)):
                    for x, y in ((p, q), (q, p)):
                        matches.append((self.file(p), own[x["id"]]["teams"], self.file(q), own[y["id"]]["teams"], self.seeds(MATCH // 4, first=n, game=game)))  # fmt: skip
            played = self.play(matches)
            rows = [x.mean(0) for x in played]
            shown = []
            winners = []
            for n, (a, b) in enumerate(pairs):
                # Share won and health left: A against B with own teams, with swapped teams, then from the other seat.
                own, lent, own2, lent2 = rows[4 * n : 4 * n + 4]
                flip = np.array([1, 0])
                mine, swapped = (own + flip - own2) / 2, (lent + flip - lent2) / 2
                # When neither gets anywhere, a coin decides who goes on, and nobody has won a round.
                even = bool(mine[0] == 0.5 and abs(mine[1]) < EVEN)
                winners.append(
                    a if (self.rng.random() < 0.5 if even else tuple(mine) > (0.5, 0)) else b
                )
                cup = n // (len(pairs) // count)
                won[winners[-1]["id"]] += not even
                carried[owner[cup][winners[-1]["id"]]["id"]] += not even
                first, last = (a, b) if winners[-1] is a else (b, a)
                share = mine[0] if first is a else 1 - mine[0]
                left = mine[1] if first is a else -mine[1]
                total = (mine + swapped)[0] / 2 if first is a else 1 - (mine + swapped)[0] / 2
                met.append(dict(cup=cup, round=level, a=a["id"], b=b["id"], winner=first["id"], even=even, own=round(float(mine[0]), 3), health=round(float(mine[1]), 3), swapped=round(float(swapped[0]), 3),
                                # Per block of battles: whose team each side had, and won and health left for the first side.
                                blocks=[dict(first=p["id"], first_team=owner[cup][x["id"]]["id"], second=q["id"], second_team=owner[cup][y["id"]]["id"], battles=played[4 * n + k].round(3).tolist()) for k, (p, x, q, y) in enumerate(((a, a, b, b), (a, b, b, a), (b, b, a, a), (b, a, a, b)))],
                                battle=f"battles/{name}cup{cup}-round{level}-{a['id']}v{b['id']}.json"))  # fmt: skip
                shown.append(self.samples[4 * n])
                self.record.tell(f"- #{first['id']} {'and neither won against' if even else 'beat'} #{last['id']}: {100 * share:.0f}% with own teams, health {100 * left:+.0f}, {100 * total:.0f}% with teams swapped half the time")  # fmt: skip
            self.replay(met[-len(pairs) :], shown, {e["id"] for e in guests})
            level += 1
            step = len(pairs) // count
            # Whoever had the bye plays first in the next round.
            fields = [f[2 * step :] + winners[c * step : (c + 1) * step] for c, f in enumerate(fields)]  # fmt: skip
        self.left = fields
        self.record.matches(self.now, met)
        self.met = met
        blocks = [x for m in met for x in m["blocks"]]
        rows = [(x["first"], x["first_team"], x["second"], x["second_team"], sum(b[0] for b in x["battles"]), len(x["battles"])) for x in blocks]  # fmt: skip
        self.rows += rows
        skill, power = strengths(rows)
        for e in live:
            if any(e is x for x in guests):
                continue
            e["skill"][self.now], e["power"][self.now] = (round(100 / (1 + float(np.exp(-x[e["id"]]))), 1) for x in (skill, power))  # fmt: skip
        self.halves = tuple({i: n / count for i, n in x.items()} for x in (won, carried))
        if self.by == "strength" and breeds:
            self.halves = tuple(alike(x, y) for x, y in zip((skill, power), self.halves, strict=True))  # fmt: skip
        play, team = self.halves
        return {i: (play[i] + team[i]) / 2 for i in play}

    def replay(self, met: list[dict], asked: list[dict], guests: set) -> None:
        """The first battle of each match once more, this time writing down what each side could do, how it rated that, and what happened."""
        for m, q, r in zip(met, asked, self.workers.ask(asked), strict=True):
            got = r["ok"][0] if "ok" in r else dict(error=r["error"], turns=[], habits=[{}, {}])
            m["turns"] = got.get("length")
            turns, habits = got.pop("turns"), got.pop("habits")
            (game,) = q["games"]
            self.record.battle(self.now, m["battle"], dict(a=m["a"], b=m["b"], rules=q["rules"], seed=game["seed"], teams=dict(a=game["team"], b=game["rival"])) | got | dict(habits=dict(zip("ab", habits, strict=True))), turns)  # fmt: skip
            for i, h in zip((m["a"], m["b"]), habits, strict=True):
                if i not in guests:
                    now = self.all[i]["habits"].setdefault(self.now, {})
                    now.update({k: now.get(k, 0) + v for k, v in h.items()})

    def chosen(self, trees: list[list], **how) -> list[list]:
        """What each tree would choose in the recorded positions, or with `rated=True` how it rates the actions."""
        files = [self.out / f"try{k}.js" for k in range(len(trees))]
        for file, x in zip(files, trees, strict=True):
            file.write_text(grow.program(x))
        (r,) = self.workers.ask([dict(how, job="choices", states=str(self.out / "positions.json"), players=[*map(str, files)])], 60)  # fmt: skip
        return r["ok"]

    def idea(self, tree: list) -> list[tuple[list, dict]]:
        """The next branch that the language model wrote, in place of the one that it was written for, if this player has that."""
        if not self.ideas or self.rng.random() < BLIND:
            return []
        old, new = self.ideas.pop(0)
        places = [at for at, x, scope in grow.walk(tree) if x == old and grow.free(new) <= {*scope}]
        if not places:
            # Another child may have it.
            self.ideas.append((old, new))
            return []
        at = self.grower.pick(places)
        child = grow.put(tree, at, new)
        return [(child, dict(kind="idea", at=[*at], old=grow.show(old), new=grow.show(new)))]

    def telling(self, tree: list, tries: int = 8) -> tuple[list, dict]:
        """A change after which the player chooses otherwise in some recorded position. Most random changes do nothing, and a tournament cannot tell them apart."""
        weights = {k: self.set[k] for k in grow.CHANGES}
        ideas = self.idea(tree)
        some = ideas + [self.grower.mutate(tree, weights) for _ in range(tries)]
        before, *after = map(np.array, self.chosen([tree, *(t for t, _ in some)]))
        share = np.array([np.mean(x != before) for x in after])
        first = bool(ideas and share[0])
        # A change of twice as many choices is half as likely. Of 105 children with over 40% of their choices changed, 90% were much worse than their parent and 3%
        # better. With up to 2% changed, 2% were much worse and 39% better.
        chance = np.divide(1, share, out=np.zeros(len(share)), where=share > 0)
        if first or not chance.any():
            chance = np.eye(len(some))[0]
        chance /= chance.sum()
        n = int(self.rng.choice(len(some), p=chance))
        self.tried = [x | dict(changes=round(100 * s, 1), chance=round(100 * p, 1), took=k == n) for k, ((_, x), s, p) in enumerate(zip(some, share.tolist(), chance.tolist(), strict=True))]  # fmt: skip
        return some[n]

    def place(self, tree: list, tries: int = 8, probes: int = 3) -> tuple[tuple, list, tuple, list[int]]:  # fmt: skip
        """A place whose branch matters, and the recorded positions where random other branches there change the choice."""
        some = [w for w in grow.walk(tree) if grow.size(w[1]) > 1] or [*grow.walk(tree)]
        some = [some[k] for k in self.rng.permutation(len(some))[:tries]]
        others = [grow.put(tree, at, self.grower.grow(grow.kind(old), scope)) for at, old, scope in some for _ in range(probes)]  # fmt: skip
        before, *after = map(np.array, self.chosen([tree, *others]))
        moved = [np.flatnonzero(np.any([x != before for x in after[probes * n : probes * (n + 1)]], 0)) for n in range(len(some))]  # fmt: skip
        good = [n for n, x in enumerate(moved) if len(x)] or [0]
        n = self.grower.pick(good)
        return *some[n], moved[n].tolist()

    def examples(self, tree: list, at: tuple, old: list, which: list[int], count: int = 3) -> str:
        """Some recorded positions with every fact that differs between the actions, on the scale of the program, and how a larger number in the place would move each rating."""
        met = [s for battle in json.loads((self.out / "positions.json").read_text()) for s in battle]  # fmt: skip
        number = grow.kind(old) == grow.NUM
        more = grow.put(tree, at, ["+", old, ["number", 1.0]] if number else old)
        now, then = self.chosen([tree, more], rated=True)
        size = lambda k, v: round(v / self.grower.facts.known.get(tuple(k.split(".", 1)), {}).get("size", 1), 2) if isinstance(v, int | float) and not isinstance(v, bool) else v  # noqa: E731  # fmt: skip
        out = []
        for k in self.rng.permutation(which)[:count]:
            s = met[k]
            some = []
            for a in s["actions"]:
                x = {f"a.{x}": v for x, v in grow.Facts.flat(a) if x != "to"}
                if "to" in a:
                    x |= {f"to.{y}": v for y, v in grow.Facts.flat(s["mine"][a["to"]])}
                    x |= {f"{t}[to,foe]": s[t][a["to"]][s["foeActive"]] for t in grow.TABLES if s["foes"]}  # fmt: skip
                some.append(x)
            differ = [x for x in dict.fromkeys(x for a in some for x in a) if len({str(a.get(x)) for a in some}) > 1]  # fmt: skip
            out += ["", f"A position{' where a replacement must be sent in' if s['forced'] else ''}. For all actions alike: "
                    + ", ".join(f"{t}[me,foe] {size(t, s[t][s['active']][s['foeActive']])}" for t in grow.TABLES if s["foes"])]  # fmt: skip
            for n, a in enumerate(some):
                facts = ", ".join(f"{x} {size(x, a[x])}" for x in differ if a.get(x) not in (None, 0, False, "none"))  # fmt: skip
                rating = "not rated" if now[k][n] is None else f"rated {now[k][n]:.2f}"
                if number and None not in (now[k][n], then[k][n]):
                    rating += f", and {then[k][n]:.2f} if this place gave 1 more"
                out.append(f"- {rating}: {facts or 'nothing that the others do not have'}")
        return "\n".join(out).strip() or "None was found."

    def ask(self, say, best: dict, generation: int, name: str = "") -> None:
        """Let a language model write other branches for one place of the player that got furthest. `say` takes a text and returns the reply.

        A branch with which that player chooses like before, or like with another one, is refused. The model is told once, and may send others.
        """
        tree = best["tree"]
        at, old, scope, moved = self.place(tree)
        tried = []
        for e in self.all:
            if e.get("mutation", {}).get("kind") == "idea" and e["fit"]:
                before = [self.all[i]["fit"][e["born"] - 1] for i in e["player_parents"]]
                tried.append(f"- {e['fit'][e['born']]:.1f} rounds, parents {' and '.join(f'{x:.1f}' for x in before)}: {e['mutation']['new']} instead of {e['mutation']['old']}")  # fmt: skip
        parts = dict(program=grow.show(tree), branch=grow.show(old), kind=grow.kind(old), scope=", ".join(scope) or "none", blocks=grow.manual(self.grower.facts),
                     given="\n".join(f"- {x}" for x in grow.given(tree, at)) or "- nothing special", often=f"{len(moved)} of {len(self.does[best['id']])}", examples=self.examples(tree, at, old, moved),
                     state=meaning(), lost=self.record.lost(best, generation), tried="\n".join(tried[-20:]) or "Nothing yet.", count=str(IDEAS))  # fmt: skip
        text = (battles.HERE / "idea.md").read_text()
        for k, v in parts.items():
            text = text.replace("{" + k + "}", v)
        kept, faults, seen, replies = [], [], [self.chosen([tree])[0]], []
        for again in (False, True):
            if again:
                missing = IDEAS - len(kept)
                if missing <= 0 or not faults:
                    break
                text += "\n\n# Second question\n\n" + (more := "Refused:\n\n" + "\n".join(f"- {x}" for x in faults) + f"\n\nWrite {missing} others in the same form, for the same place.")  # fmt: skip
            try:
                replies.append(say(more if again else text))
            except talk.NoReplyError as e:
                print("no ideas:", e, flush=True)
                break
            found, wrong = grow.read(replies[-1], grow.kind(old), scope, self.grower.facts)
            faults += wrong
            trees = [grow.put(tree, at, x) for x in found]
            for x, whole, does in zip(found, trees, self.chosen(trees) if trees else [], strict=True):  # fmt: skip
                if not grow.sound(whole):
                    faults.append(f"{grow.show(x)}: a block around it needs its variable")
                elif does in seen:
                    faults.append(f"{grow.show(x)}: chooses in all recorded positions like {'the branch that is there now' if does == seen[0] else 'another of your branches'}")  # fmt: skip
                else:
                    seen.append(does)
                    kept.append(x)
        self.ideas = [(old, x) for x in kept[:IDEAS]]
        if replies:
            self.record.ideas(generation, name, text, "\n\n# Second reply\n\n".join(replies), [grow.show(x) for _, x in self.ideas], faults)  # fmt: skip

    def team(self, game: str, a: list[dict], b: list[dict]) -> list[dict]:
        """As many members, two in three from `a`, the better team. Where both have the same Pokémon, a child of the two takes its place."""
        u, rng = self.games[game], self.rng
        pool = {u.number(m): m for m in b}
        for m in a:
            n = u.number(m)
            same = n in pool and pool[n]["species"] == m["species"] and pool[n] != m
            pool[n] = u.blend(rng, m, pool[n]) if same else m
        first = rng.permutation([u.number(m) for m in a])[: round(len(a) * 2 / 3)].tolist()
        rest = rng.permutation([n for n in pool if n not in first])[: len(a) - len(first)].tolist()
        # Everyone from `a` keeps its place, as the first one begins the battle.
        places = [u.number(m) for m in a]
        new = [n for n in rest if n not in places]
        return [pool[n if n in first or n in rest else new.pop()] for n in places]

    def vary(self, game: str, team: list[dict]) -> tuple[list[dict], str, dict]:
        """The team with one new Pokémon, one new part for a member, or another one that begins. Also what that was in words and as data."""
        u, rng, out = self.games[game], self.rng, [*team]
        if len(out) > 1 and rng.random() < LEAD:
            place = int(rng.integers(1, len(out)))
            out[0], out[place] = out[place], out[0]
            return out, f"{out[0]['species']} begins", dict(kind="begins", places=[0, place])
        for _ in range(50):
            place = int(rng.integers(len(out)))
            if rng.random() < MEMBER:
                new = u.member(rng)
                if u.number(new) not in [u.number(m) for i, m in enumerate(out) if i != place]:
                    out[place], was = new, out[place]
                    return out, f"new {new['species']}", dict(kind="new Pokémon", place=place, was=was, now=new)  # fmt: skip
            else:
                near = [(e["id"], m) for e in self.near for m in e["teams"][game]]
                new, part, source = u.vary(rng, out[place], [m for _, m in near])
                if part:
                    key, was = "moves" if part == "move" else part, out[place]
                    out[place] = new
                    of = None if source is None else dict(entity=near[source][0], species=near[source][1]["species"])  # fmt: skip
                    return out, f"{new['species']} new {part}", dict(kind="new part", place=place, part=part, was=was[key], now=new[key], copied_from=of)  # fmt: skip
        return out, "nothing", {}

    def happens(self, what: str, chance: float) -> bool:
        """A coin that the alarms check afterwards."""
        self.meant[what, "tries"] += 1
        self.meant[what, "expected"] += chance
        came = bool(self.rng.random() < chance)
        self.coins.append(dict(what=what, chance=chance, came=came))
        return came

    def child(self, players: tuple, teamed: tuple, whole: int, generation: int) -> dict:
        """A new entity. `birth` has all that happened, so that the child can be worked out again from its parents."""
        now, how = self.set, []
        self.coins, self.tried, team_change = [], [], {}
        pair = self.happens("pair stays together", now["pair"])
        if pair:
            players = teamed = (whole, whole)
            a = b = self.all[whole]
            tree, teams, genes = a["tree"], a["teams"], []
            mated = tree
            how.append(f"player and team of #{whole}")
        else:
            a, b = (self.all[i] for i in players)
            tree, genes = self.grower.mate(a["tree"], b["tree"])
            mated = tree
            # Before any change, so that the change falls on something that matters.
            tree = grow.simplify(tree)
            first, second = sorted((self.all[i] for i in teamed), key=lambda e: 0 if self.record.settings.get("luck") else -e["power"][generation - 1])  # fmt: skip
            teams = {g: self.team(g, first["teams"][g], second["teams"][g]) for g in self.games}
            how.append(f"player of #{a['id']} with {sum(x['fate'] == 'taken' for x in genes)} of {len(genes)} differences from #{b['id']}, team of #{first['id']} and #{second['id']}")  # fmt: skip
        mutation, varied = dict(kind="none", old="", new=""), ""
        tidied, joined = tree, teams
        if self.happens("change", now["change"]):
            if self.happens("change in the player", now["player"]):
                tree, mutation = self.telling(tree)
                how.append(f"{mutation['kind']} {mutation['old']} -> {mutation['new']}")
                self.meant["change in the player", "done"] += mutation["kind"] != "none"
            else:
                g = self.grower.pick([*self.games])
                new, varied, team_change = self.vary(g, teams[g])
                team_change = dict(game=g) | team_change
                teams = teams | {g: new}
                how.append(f"{g}: {varied}")
            self.meant["change", "done"] += mutation["kind"] != "none" or varied not in ("", "nothing")  # fmt: skip
        self.meant["pair stays together", "done"] += pair
        self.meant["difference taken", "tries"] += len(genes)
        self.meant["difference taken", "expected"] += len(genes) / 2
        self.meant["difference taken", "done"] += sum(x["fate"] == "taken" for x in genes)
        birth = dict(settings=now, coins=self.coins, mated=grow.show(mated), tidied=grow.show(tidied), changes_tried=self.tried,
                     team_better=None if pair else first["id"], team_other=None if pair else second["id"], teams_mated=joined, team_change=team_change)  # fmt: skip
        dummies = [x if self.rng.random() < 0.5 else y for x, y in zip(a["dummies"], b["dummies"], strict=True)]  # fmt: skip
        if mutation["kind"] != "none":
            # A new dummy beside each new gene, so that both have had the same time to spread.
            dummies[self.rng.integers(DUMMIES)] = f"{len(self.all)}.new"
        return self.born(tree, teams, generation, tuple(dict.fromkeys((*players, *teamed))), "; ".join(how), player_parents=[*dict.fromkeys(players)], team_parents=[*dict.fromkeys(teamed)], genes=genes, mutation=mutation, team_mutation=varied, dummies=dummies, birth=birth)  # fmt: skip

    def alarms(self) -> list[str]:
        """What happened much more or less often than it should. By luck alone there is one in some thousand runs."""
        out = []
        for what in dict.fromkeys(k for k, _ in self.meant):
            n, want, did = (self.meant[what, k] for k in ("tries", "expected", "done"))
            spread = (want * (1 - want / n)) ** 0.5 if n else 0
            if abs(did - want) > 4 * spread + 1:
                out.append(f"{what}: {did} of {n}, but {want:.0f} expected")
        return out

    def exam(self, some: list[dict], rival: str, count: int = 240) -> list[dict]:
        """Wins in percent against `rival`, in the same battles for all: the player with random teams, the team with `rival` playing it, and both together."""
        rng = np.random.default_rng(4242)
        seeds = self.seeds(count, rng)
        mine, foes = ({g: [u.team(rng) for _ in range(count)] for g, u in self.games.items()} for _ in range(2))  # fmt: skip
        parts = [seeds[k : k + 60] for k in range(0, count, 60)]
        cut = lambda t, k: {g: x[60 * k : 60 * k + 60] for g, x in t.items()}  # noqa: E731
        kinds = {"player": lambda e, k: (self.file(e), cut(mine, k)), "team": lambda e, _: (rival, e["teams"]), "both": lambda e, _: (self.file(e), e["teams"])}  # fmt: skip
        asked = [(*kind(e, k), rival, cut(foes, k), part) for e in some for kind in kinds.values() for k, part in enumerate(parts)]  # fmt: skip
        got = np.array([x[:, 0].mean() for x in self.play(asked, turns=300)]).reshape(len(some), len(kinds), -1).mean(2)  # fmt: skip
        return [dict(zip(kinds, (100 * row).round(1).tolist(), strict=True)) for row in got]


def run(out: Path, seed: int, workers: int, generations: int = 6, size: int = 30, cups: int = 6, islands: int | tuple = 1, team: int = TEAM, games: tuple = ("emerald",), luck: bool = False, by: str = "rounds", say=None, critic=None) -> World:  # fmt: skip
    """`say` asks the language model that writes branches, and `critic` a better one that reads all that work every EPOCH generations and at the end.

    With `luck`, who lives on and breeds does not depend on fitness: what happens then is not evolution's merit.

    With `by="strength"`, fitness is not the rounds won but how good player and team each seem from all battles of the same knockouts, whoever they met.
    """
    start = time.time()
    roles = ("main",) * islands if isinstance(islands, int) else tuple(islands)
    if "main" not in roles or {*roles} - {*ROLES, *games}:
        raise ValueError(f"islands: {ROLES} or a game, at least one main, not {roles}")
    w = World(out, workers, seed, games, team, generations=generations, size=size, cups=cups, islands=roles, luck=luck, by=by)  # fmt: skip
    rng, places, champions = w.rng, range(len(roles)), []
    # The furthest of each generation on the main islands.
    tops: list[dict] = []

    only = [r if r in games else None for r in roles]

    def begin(i: int, g: int) -> list[dict]:
        w.island = i
        some = [w.born(w.grower.player(), {k: u.team(rng) for k, u in w.games.items()}, g) for _ in range(DRAW * size)]  # fmt: skip
        w.record.tell(
            "", f"# Island {i}, {roles[i]}: {len(some)} random entities play for {size} places"
        )
        now, w.now = w.now, "start" if not g else f"{g}-start"
        w.behave(some)
        w.cups(some, 1, f"island{i}-", size, game=only[i])
        w.now, stay = now, w.left[0][:size]
        for e in some:
            if not any(e is x for x in stay):
                e["died"] = g
        for e in some:
            e["skill"], e["power"], e["habits"] = {}, {}, {}
            w.record.save(e)
        return stay

    live = [begin(i, 0) for i in places]
    # The islands begin with different settings, or there would be nothing to choose from.
    sets = [settings(rng, SETTINGS) if i else dict(SETTINGS) for i in places]
    for g in range(generations + 1):
        w.now = g
        for i in places:
            w.set, w.island, w.near = sets[i], i, live[i]
            w.record.tell("", f"# Generation {g}, island {i}")
            duels = roles[i] == "challengers"
            guests = tops[-RIVALS:] if duels else [w.grower.pick(champions) for _ in range(GUESTS)] if champions else []  # fmt: skip
            guests = [e for e in {x["id"]: x for x in guests}.values() if not any(e is x for x in live[i])]  # fmt: skip
            fit = w.cups(
                [*live[i], *guests],
                cups,
                f"island{i}-",
                guests=tuple(guests),
                duels=duels,
                game=only[i],
            )
            play, teams = w.halves
            fit = {e["id"]: fit[e["id"]] for e in live[i]}
            for e in live[i]:
                e["fit"][g] = fit[e["id"]]
                w.record.save(e)
            w.record.progress(g, i, live[i], w.met, sets[i], w.alarms(), {e["id"]: play[e["id"]] for e in guests}, len({tuple(w.does[e["id"]]) for e in live[i]}))  # fmt: skip
            order = sorted(live[i], key=lambda e: (-fit[e["id"]], rng.random()))
            champions.append(order[0])
            tops += order[:1] if roles[i] == "main" else []
            if g == generations:
                continue
            if luck:
                fit = play = teams = {e["id"]: 2 * rng.random() for e in live[i]}
                order.sort(key=lambda e: -fit[e["id"]])
            play, teams = ({e["id"]: x[e["id"]] for e in live[i]} for x in (play, teams))
            # In percent, how likely each is the first parent of a player, of a team, and of a pair.
            both = {k: (play[k] + teams[k]) / 2 for k in play}
            pulls = [np.array([w.set["pull"] ** x[e["id"]] for e in order]) for x in (play, teams, both)]  # fmt: skip
            chances = [dict(zip(("player", "team", "pair"), row, strict=True)) for row in zip(*((100 * x / x.sum()).round(1).tolist() for x in pulls), strict=True)]  # fmt: skip
            w.record.choice(g, i, [dict(id=e["id"], rounds=round(fit[e["id"]], 3), as_player=round(play[e["id"]], 3), as_team=round(teams[e["id"]], 3), skill=e["skill"][g], power=e["power"][g], chance=c, lives=n < STAY) for n, (e, c) in enumerate(zip(order, chances, strict=True))])  # fmt: skip
            if say:
                w.ask(say, order[0], g, f"island{i}-")
            next_ = order[:STAY]
            while len(next_) < size:
                next_.append(w.child(*parents(rng, play, teams, w.set["pull"]), g + 1))
            for e in order[STAY:]:
                e["died"] = g
                w.record.save(e)
            live[i] = next_
            w.behave(next_[STAY:])
        w.record.genes(w.all)
        w.record.mutations(w.all)
        w.record.winner(g, w.all, max(tops[-roles.count("main") :], key=lambda e: e["fit"][g]))  # fmt: skip
        if critic and (g == generations or g % EPOCH == EPOCH - 1):
            w.record.critique(g, w.all, critic)
        w.record.ratings(
            w.all,
            *strengths(
                w.rows,
                tuple({e["id"]: e[k] for e in w.all} for k in ("player_parents", "team_parents")),
            ),
        )
        print(g, "furthest:", [(champions[i - len(roles)]["id"], round(champions[i - len(roles)]["fit"][g], 2)) for i in places], flush=True)  # fmt: skip
        if len(roles) > 1 and g % EPOCH == EPOCH - 1 and g < generations and not luck:
            meet(w, g, live, champions[-len(roles) :], sets, cups, roles)
            for i in places:
                if roles[i] == "young":
                    for e in live[i]:
                        e["died"] = g
                        w.record.save(e)
                    live[i] = begin(i, g + 1)
    w.record.finish(seconds=round(time.time() - start), used=dict(getattr(say, "used", {})), used_by_critic=dict(getattr(critic, "used", {})), settings=sets)  # fmt: skip
    return w


def meet(w: World, g: int, live: list[list], best: list[dict], sets: list[dict], cups: int, roles: tuple) -> None:  # fmt: skip
    """The best of each island play. The last main island gets the winner of the main ones and its settings, a little changed.

    The best of the other islands come to all main ones, whatever they won: they have what is missing there. The challengers get the main winner.
    """
    w.record.tell("", f"# The islands meet after generation {g}")
    fit = w.cups(best, 2 * cups, "meeting-", guests=tuple(best))
    order = sorted(range(len(best)), key=lambda i: -fit[best[i]["id"]])
    main = [i for i in order if roles[i] == "main"]
    moves = [(main[0], main[-1])] if len(main) > 1 else []
    if moves:
        sets[main[-1]] = settings(w.rng, sets[main[0]])
    moves += [(i, m) for i in order if roles[i] != "main" for m in main]
    moves += [(main[0], i) for i in order if roles[i] == "challengers"]
    # Each takes the place of a child, which has not played yet.
    places = Counter()
    for a, b in moves:
        places[b], w.island = places[b] + 1, b
        x = best[a]
        lost = live[b][-places[b]]
        lost["died"] = g
        w.record.save(lost)
        live[b][-places[b]] = moved = w.born(x["tree"], x["teams"], g + 1, (x["id"],), f"moved from island {a} to {b}",
                                             player_parents=[x["id"]], team_parents=[x["id"]], genes=[], mutation=dict(kind="none", old="", new=""), team_mutation="", dummies=[*x["dummies"]], birth=dict(copy_of=x["id"], island=a))  # fmt: skip
        w.behave([moved])
    w.record.meeting(g, [dict(island=i, role=roles[i], entity=best[i]["id"], rounds=round(fit[best[i]["id"]], 3)) for i in order], [dict(entity=best[a]["id"], of=a, to=b) for a, b in moves], sets)  # fmt: skip


if __name__ == "__main__":
    os.nice(19)
    more: dict = dict(x.split("=") for x in sys.argv[4:] if "=" in x)
    games_ = tuple(more.pop("games", "emerald").split(","))
    model, by_ = more.pop("model", None), more.pop("by", "rounds")
    # Whenever a model writes, a better one reads what it did, unless critic=none.
    critic_ = more.pop("critic", "sonnet")
    say_, read_ = (talk.claude(x) if model and x != "none" else None for x in (model, critic_))
    islands_ = more.pop("islands", "1")
    done = run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3]), games=games_, islands=int(islands_) if islands_.isdigit() else tuple(islands_.split(",")), luck="luck" in sys.argv, by=by_, say=say_, critic=read_, **{k: int(v) for k, v in more.items()})  # fmt: skip
    old = [e for e in done.all if e["fit"]]
    # A plain hard hitter, and a stronger player that a language model improved over many rounds.
    exam = {n: dict(zip([e["id"] for e in old], done.exam(old, r, 120), strict=True)) for n, r in (("plain", "estimate"), ("strong", str(battles.HERE / "general/race.js")))}  # fmt: skip
    dump(done.out / "exam.json", exam)
    for g_ in range(max(g for e in old for g in e["fit"]) + 1):
        for n, marks in exam.items():
            some = [marks[e["id"]] for e in old if g_ in e["fit"]]
            print(g_, n, {k: round(float(np.mean([m[k] for m in some])), 1) for k in some[0]}, flush=True)  # fmt: skip
