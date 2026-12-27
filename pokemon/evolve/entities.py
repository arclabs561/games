"""Players and teams that evolve together, from random beginnings.

    python -m pokemon.evolve.entities OUT SEED WORKERS [generations=3] [size=10] [cups=6] [games=emerald,gold] [model=haiku] [mixed] [luck]

An entity is a player with its own team for each game. The player's genome is its program, the team's genome is its three members, each any
Pokémon of the game with any legal moves, item, ability, nature, training and inborn values (`universe.py`).
They win, breed and die together:

    each generation
        a few knockouts, each with its own draw       fitness = mean number of rounds won
        the two that got furthest live on
        the others die, and children take their places
            parents    drawn by fitness: one more round won makes a parent four times as likely
            player     the program of the parent that plays better, with each part in which the other differs taken over by a coin, then perhaps a mutation
            team       two members of the parent with the better team and one of the other, then perhaps one new Pokémon, or one new part for a member

In half the battles of a match the two swap teams. The match goes to whoever wins more with its own team. All battles of a generation together
give each player and each team a strength (`strengths`), so winning with a weak team counts for more, and whom one happened to meet does not matter.

With `mixed`, each knockout deals the teams out anew (`deal`). A player's fitness is then the rounds it won with whatever team, a team's the rounds
won with it by whatever player, and an entity's the mean of its two. The best player and the best team live on, and of two parents one is drawn for its play and
the other for its team.

Every run leaves a trace of itself in OUT, as structured files and in words: `record.py` lists them. The exam at the end is never used for breeding.
"""

import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.evolve import battles, coevolve, talk, tune
from pokemon.evolve.record import Record, dump
from pokemon.evolve.universe import Universe

# Battles in a match, half in each seat. With an even number, health left settles a tie.
MATCH = 12
# With as many battles won as lost, a match is even if the health left differs by less than this share.
EVEN = 0.02
# A tournament battle stops after so many turns, and the health left decides. Random players often never attack: a third of their battles
# went on to turn 300, at 30 times the cost of a normal one, which takes about 10 turns.
TURNS = 40
# Entities that live on, and how much likelier one more round won makes a parent.
STAY, PULL = 2, 4
# The chance of a mutation in a child's program, of a new member in each of its teams, and of one new part for a member.
CHANGE, MEMBER, PART = 0.7, 0.3, 0.5
# With a language model, the ideas that it writes in each generation, and the share of mutations that stay random all the same.
IDEAS, BLIND = 5, 0.5
# The terms of a random program. With four, most of ten programs never look at damage.
TERMS = 6
# What a random term multiplies: something about the action, and something about the position. Most are 0 for most actions.
# All are about 0 to 1. The uses left of a move go up to 64, so in plain numbers a term with them outweighed all others together.
ACTION = (
    "a.damage", "a.knockout", "a.accuracy", "a.heal", "a.cost", "a.inflictChance", "a.priority", "a.statChance", "a.flinch", "a.uses / 40",
    '(a.kind === "switch" ? 1 : 0)', "(a.hazard ? 1 : 0)", "(a.blocks ? 1 : 0)", "(a.to === undefined ? 0 : s.mine[a.to].hp)",
    "(a.to === undefined ? 0 : s.give[a.to][s.foeActive])", "(a.to === undefined ? 0 : s.take[a.to][s.foeActive])",
)  # fmt: skip
POSITION = (
    "1", "me.hp", "(1 - me.hp)", "foe.hp", "(1 - foe.hp)", "s.unseen", "(s.forced ? 1 : 0)", "s.take[s.active][s.foeActive]",
    "s.give[s.active][s.foeActive]", "s.faster[s.active][s.foeActive]",
)  # fmt: skip
HEAD = """function act(s) {
  const me = s.mine[s.active], foe = s.foes[s.foeActive] || { hp: 1 };
  let best = 0, top = -1e9;
  s.actions.forEach((a, k) => {
    let v = 0;
"""
TAIL = """    if (v > top) {
      top = v;
      best = k;
    }
  });
  return best;
}
module.exports = { act };
"""
# Where a program compares an action with the best one so far. New terms go before it.
LAST = re.compile(r"^[ \t]*if \(v [<>]=? top\) \{", re.M)


def term(rng) -> str:
    return f"    v += {rng.normal():.3f} * ({rng.choice(ACTION)} || 0) * ({rng.choice(POSITION)} || 0);\n"


def tidy(text: str) -> str:
    """The same program laid out alike whatever was done to it: no empty lines, and two spaces for each line that is still open."""
    out: list[str] = []
    opened: list[int] = []
    for line in filter(None, map(str.strip, text.split("\n"))):
        more = sum(map(line.count, "([{")) - sum(map(line.count, ")]}"))
        # Closing brackets end the latest open lines.
        while more < 0 and opened:
            more += opened.pop()
        out.append("  " * (len(opened) - (line[0] in ")]}" and more == 0 and line[-1] in "([{")) + line)  # fmt: skip
        if more > 0:
            opened.append(more)
    return "\n".join(out) + "\n"


def program(rng) -> str:
    """A random player: it adds up some random terms for each action and takes the action with the most."""
    return HEAD + "".join(term(rng) for _ in range(TERMS)) + TAIL


def strengths(rows: list[tuple]) -> tuple[dict, dict]:
    """How good each player and each team is, from rows of (player, its team, rival, its team, battles won, battles).

    The log-odds of a win are player + team - rival - its team. Before any battle each is 0, give or take 1, so few battles move it little.
    """
    ids = sorted({x for r in rows for x in r[:4]})
    at, n = {x: k for k, x in enumerate(ids)}, len(ids)
    signs = np.zeros((len(rows), 2 * n))
    for row, (p, x, q, y, _, _) in zip(signs, rows, strict=True):
        for k, sign in ((at[p], 1), (n + at[x], 1), (at[q], -1), (n + at[y], -1)):
            row[k] += sign
    won, played = np.array([r[4:] for r in rows], float).T
    b = np.zeros(2 * n)
    for _ in range(20):
        chance = 1 / (1 + np.exp(-signs @ b))
        bend = (signs.T * (played * chance * (1 - chance))) @ signs + np.eye(2 * n)
        b += np.linalg.solve(bend, signs.T @ (won - played * chance) - b)
    return dict(zip(ids, b[:n].tolist(), strict=True)), dict(zip(ids, b[n:].tolist(), strict=True))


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


def parents(rng, fit: dict, second: dict | None = None) -> tuple[int, int]:
    """Two different entities, the first drawn by `fit`, the other by `second`, or by `fit` too."""

    def draw(by: dict, without: tuple = ()) -> int:
        some = [i for i in by if i not in without]
        p = np.array([float(PULL) ** by[i] for i in some])
        return int(rng.choice(some, p=p / p.sum()))

    a = draw(fit)
    return a, draw(second or fit, (a,))


class World:
    def __init__(self, out: Path, workers: int, seed: int, games: tuple, **settings):
        self.out, self.rng, self.all = out, np.random.default_rng(seed), []
        self.ideas: list[dict] = []
        self.now = 0
        numbers = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, int | float)}
        self.record = Record(out, HEAD + TAIL, dict(seed=seed, games=games) | settings | numbers)
        self.games = {g: Universe(g) for g in games}
        self.workers = battles.Workers(out, workers)

    def born(self, text: str, teams: dict, generation: int, parents: tuple = (), how: str = "random", **made) -> dict:  # fmt: skip
        e = dict(id=len(self.all), born=generation, died=None, parents=list(parents), how=how, **made, teams=teams, fit={}, skill={}, power={}, habits={}, children=[])  # fmt: skip
        file = self.file(e)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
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
            else:
                # Whoever breaks a rule loses these battles. A mutation can do so in rare positions only, which no check at birth sees.
                out[n] += [(1, 1) if r.get("fault") == 1 else (0, -1)] * len(q["games"])
        return [np.array(x, float) for x in out]

    def shuffled(self, team: list[dict]) -> list[dict]:
        """The order of moves means nothing in the game, but a program that rates two alike takes the first."""
        return [m | dict(moves=self.rng.permutation(m["moves"]).tolist()) for m in team]

    def seeds(self, count: int, rng=None) -> list:
        rng, games = rng or self.rng, [*self.games]
        return [(games[k % len(games)], rng.integers(0, 65536, 4).tolist()) for k in range(count)]

    def works(self, text: str) -> bool:
        """Whether a program gets through a few battles without a fault."""
        file = self.out / "try.js"
        file.write_text(text)
        teams = {g: [u.team(self.rng) for _ in range(2)] for g, u in self.games.items()}
        asked = self.play([(file, teams, "estimate", teams, self.seeds(4))], 30)
        return bool((asked[0][:, 1] > -1).any())

    def cups(self, live: list[dict], count: int, mixed: bool = False) -> dict:
        """Mean rounds won in `count` knockouts that are played at the same time. With an odd number one has a bye, which is no win."""
        won = Counter({e["id"]: 0 for e in live})
        fields = [[live[i] for i in self.rng.permutation(len(live))] for _ in range(count)]
        # The entity whose team each one plays with in each knockout.
        owner = deal(self.rng, live, count) if mixed else [{e["id"]: e for e in live}] * count
        carried = Counter({e["id"]: 0 for e in live})
        level, met = 0, []
        while len(fields[0]) > 1:
            self.record.tell("", f"Round of {len(fields[0])}", "")
            pairs = [(f[k], f[k + 1]) for f in fields for k in range(0, len(f) - 1, 2)]
            matches = []
            for n, (a, b) in enumerate(pairs):
                own = owner[n // (len(pairs) // count)]
                # Both seats play, as the first seat can matter, each with its own team and with the other's.
                for p, q in ((a, b), (b, a)):
                    for x, y in ((p, q), (q, p)):
                        matches.append((self.file(p), own[x["id"]]["teams"], self.file(q), own[y["id"]]["teams"], self.seeds(MATCH // 4)))  # fmt: skip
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
                                battle=f"battles/cup{cup}-round{level}-{a['id']}v{b['id']}.json"))  # fmt: skip
                shown.append(self.samples[4 * n])
                self.record.tell(f"- #{first['id']} {'and neither won against' if even else 'beat'} #{last['id']}: {100 * share:.0f}% with own teams, health {100 * left:+.0f}, {100 * total:.0f}% with teams swapped half the time")  # fmt: skip
            self.replay(met[-len(pairs) :], shown)
            level += 1
            step = len(pairs) // count
            # Whoever had the bye plays first in the next round.
            fields = [f[2 * step :] + winners[c * step : (c + 1) * step] for c, f in enumerate(fields)]  # fmt: skip
        self.record.matches(self.now, met)
        blocks = [x for m in met for x in m["blocks"]]
        skill, power = strengths([(x["first"], x["first_team"], x["second"], x["second_team"], sum(b[0] for b in x["battles"]), len(x["battles"])) for x in blocks])  # fmt: skip
        for e in live:
            e["skill"][self.now], e["power"][self.now] = (round(100 / (1 + float(np.exp(-x[e["id"]]))), 1) for x in (skill, power))  # fmt: skip
        self.halves = tuple({i: n / count for i, n in x.items()} for x in (won, carried))
        return {i: (n + carried[i]) / 2 / count for i, n in won.items()}

    def replay(self, met: list[dict], asked: list[dict]) -> None:
        """The first battle of each match once more, this time writing down what each side could do, how it rated that, and what happened."""
        for m, q, r in zip(met, asked, self.workers.ask(asked), strict=True):
            got = r["ok"][0] if "ok" in r else dict(error=r["error"], turns=[], habits=[{}, {}])
            turns, habits = got.pop("turns"), got.pop("habits")
            (game,) = q["games"]
            self.record.battle(self.now, m["battle"], dict(a=m["a"], b=m["b"], rules=q["rules"], seed=game["seed"], teams=dict(a=game["team"], b=game["rival"])) | got | dict(habits=dict(zip("ab", habits, strict=True))), turns)  # fmt: skip
            for i, h in zip((m["a"], m["b"]), habits, strict=True):
                now = self.all[i]["habits"].setdefault(self.now, {})
                now.update({k: now.get(k, 0) + v for k, v in h.items()})

    def player(self, a: dict, b: dict) -> tuple[str, str, dict]:
        """The program of a child of `a` and `b`, how it came about in words, and as data: each difference of `b` with whether the child has it, and the mutation."""
        mother, father = self.file(a).read_text(), self.file(b).read_text()
        (child,) = coevolve.trees([dict(how="mate", mother=mother, father=father, seed=int(self.rng.integers(2**31)))])  # fmt: skip
        text, genes = child["child"], child["genes"]
        how = f"{sum(x['fate'] == 'taken' for x in genes)} of {len(genes)} differences from the other"  # fmt: skip
        mutation = dict(kind="none", what="")
        if self.rng.random() < CHANGE:
            text, mutation = self.mutate(tidy(text), father)
            how += f", {'idea: ' if mutation['kind'] == 'idea' else ''}{mutation['what']}"
        return tidy(text), how, dict(genes=genes, mutation=mutation)

    def ask(self, say, best: dict, generation: int) -> None:
        """Let a language model write ideas for the program that got furthest. `say` takes a text and returns the reply."""
        tried = []
        for e in self.all:
            if e.get("mutation", {}).get("kind") == "idea" and e["fit"]:
                before = [self.all[i]["fit"][e["born"] - 1] for i in e["parents"]]
                tried.append(f"- {e['fit'][e['born']]:.1f} rounds, parents {before[0]:.1f} and {before[1]:.1f}: {e['mutation']['what']}")  # fmt: skip
        parts = dict(program=self.file(best).read_text().strip(), state=(battles.HERE / "state.md").read_text().strip(),
                     tried="\n".join(tried[-20:]) or "Nothing yet.", count=str(IDEAS))  # fmt: skip
        text = (battles.HERE / "idea.md").read_text()
        for k, v in parts.items():
            text = text.replace("{" + k + "}", v)
        try:
            reply = say(text)
        except talk.NoReplyError as e:
            print("no ideas:", e, flush=True)
            return
        self.ideas = talk.read(reply, IDEAS)
        self.record.ideas(generation, text, reply, self.ideas)

    def mutate(self, text: str, father: str) -> tuple[str, dict]:
        """The program with one change, and what kind of change it is."""
        if self.ideas and self.rng.random() > BLIND:
            x = self.ideas.pop(0)
            try:
                return talk.fit(text, x), dict(kind="idea", what=x["idea"][:300])
            except ValueError:
                # The line that it changes is not in this child. Another one may have it.
                self.ideas.append(x)
        kind, spots = self.rng.random(), tune.genes(text)
        if kind < 0.4 and spots:
            a, b = spots[self.rng.integers(len(spots))]
            new = tune.decimal(float(text[a:b]) * float(np.exp(self.rng.normal(0, 0.7))))
            return text[:a] + new + text[b:], dict(kind="number", what=f"{text[a:b]} -> {new}")
        if kind < 0.8 and (end := LAST.search(text)):
            new = term(self.rng)
            return text[: end.start()] + new + text[end.start() :], dict(kind="term", what=f"new term {new.strip()}")  # fmt: skip
        ask = dict(how="change", mother=text, father=father, seed=int(self.rng.integers(2**31)))
        (x,) = coevolve.trees([ask])
        if not x.get("did"):
            return text, dict(kind="none", what="nothing")
        did = x["did"][0]
        return x["child"], dict(kind="tree", what=f"{did['edit']}: {did['old']} -> {did['new']}")

    def team(self, game: str, a: list[dict], b: list[dict]) -> tuple[list[dict], str]:
        """Three of the parents' members. Where both have the same Pokémon, a child of the two takes its place."""
        u, rng, how = self.games[game], self.rng, ""
        pool = {u.number(m): m for m in b}
        for m in a:
            n = u.number(m)
            same = n in pool and pool[n]["species"] == m["species"] and pool[n] != m
            pool[n] = u.blend(rng, m, pool[n]) if same else m
        # `a` is the better team, so it gives all but one.
        first = rng.permutation([u.number(m) for m in a])[: len(a) - 1].tolist()
        rest = [n for n in pool if n not in first]
        out = [pool[n] for n in [*first, rest[rng.integers(len(rest))]]]
        place, dice = int(rng.integers(len(out))), rng.random()
        if dice < MEMBER:
            new = u.member(rng)
            if u.number(new) not in [u.number(m) for i, m in enumerate(out) if i != place]:
                out[place], how = new, f", {game}: new {new['species']}"
        elif dice < MEMBER + PART:
            out[place], part = u.vary(rng, out[place])
            how = part and f", {game}: {out[place]['species']} new {part}"
        return out, how

    def child(self, a: dict, b: dict, generation: int, there: set) -> dict:
        better = lambda of: sorted((a, b), key=lambda e: -e[of][generation - 1])  # noqa: E731
        (mother, father), (first, second) = better("skill"), better("power")
        for _ in range(30):
            text, how, made = self.player(mother, father)
            if text not in there and self.works(text):
                break
        else:
            text, how, made = self.file(mother).read_text(), "a copy of the mother", {}
        teams, changes = {}, {}
        for g in self.games:
            teams[g], new = self.team(g, first["teams"][g], second["teams"][g])
            how += new
            changes[g] = new.removeprefix(f", {g}: ")
        return self.born(
            text,
            teams,
            generation,
            (a["id"], b["id"]),
            how,
            program_from=mother["id"],
            **made,
            team_from=first["id"],
            team_mutation=changes,
        )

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


def run(out: Path, seed: int, workers: int, generations: int = 3, size: int = 10, cups: int = 6, games: tuple = ("emerald",), luck: bool = False, mixed: bool = False, say=None) -> World:  # fmt: skip
    """With `luck`, who lives on and breeds does not depend on fitness: what happens then is not evolution's merit."""
    start = time.time()
    w = World(
        out,
        workers,
        seed,
        games,
        generations=generations,
        size=size,
        cups=cups,
        luck=luck,
        mixed=mixed,
    )
    live: list = []
    while len(live) < size:
        if w.works(text := program(w.rng)):
            live.append(w.born(text, {g: u.team(w.rng) for g, u in w.games.items()}, 0))
    for g in range(generations + 1):
        w.now = g
        w.record.tell("", f"# Generation {g}")
        fit = w.cups(live, cups, mixed)
        for e in live:
            e["fit"][g] = fit[e["id"]]
            w.record.save(e)
        w.record.genes(w.all)
        w.record.progress(g, w.all)
        w.record.mutations(w.all)
        w.record.winner(g, w.all)
        if g == generations:
            break
        if luck:
            fit = {i: 2 * w.rng.random() for i in fit}
        order = sorted(live, key=lambda e: (-fit[e["id"]], w.rng.random()))
        # What the first and the second parent are drawn by.
        play, team = w.halves if mixed and not luck else (fit, None)
        if team:
            first = max(order, key=lambda e: team[e["id"]])
            best = max((e for e in order if e is not first), key=lambda e: play[e["id"]])
            order = [first, best, *(e for e in order if e not in (first, best))]
        chance = np.array([float(PULL) ** play[e["id"]] for e in order])
        w.record.choice(g, [dict(id=e["id"], rounds=round(fit[e["id"]], 3), skill=e["skill"][g], power=e["power"][g], chance=round(c, 1), lives=n < STAY) for n, (e, c) in enumerate(zip(order, 100 * chance / chance.sum(), strict=True))])  # fmt: skip
        next_ = order[:STAY]
        there = {w.file(e).read_text() for e in next_}
        if say:
            w.ask(say, order[0], g)
        while len(next_) < size:
            a, b = (w.all[i] for i in parents(w.rng, play, team))
            next_.append(w.child(a, b, g + 1, there))
            there.add(w.file(next_[-1]).read_text())
        for e in order[STAY:]:
            e["died"] = g
            w.record.save(e)
        live = next_
        print(g, "furthest:", [(e["id"], round(fit[e["id"]], 2)) for e in order[:3]], flush=True)
    w.record.finish(seconds=round(time.time() - start), used=dict(getattr(say, "used", {})))
    return w


if __name__ == "__main__":
    os.nice(19)
    more: dict = dict(x.split("=") for x in sys.argv[4:] if "=" in x)
    games_ = tuple(more.pop("games", "emerald").split(","))
    model = more.pop("model", None)
    say_ = talk.claude(model) if model else None
    done = run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3]), games=games_, luck="luck" in sys.argv, mixed="mixed" in sys.argv, say=say_, **{k: int(v) for k, v in more.items()})  # fmt: skip
    last = max(done.all[0]["fit"].keys() | {g for e in done.all for g in e["fit"]})
    exam = dict(zip([e["id"] for e in done.all], done.exam(done.all, "estimate", 120), strict=True))
    dump(done.out / "exam.json", exam)
    for g_ in range(last + 1):
        marks = [exam[e["id"]] for e in done.all if g_ in e["fit"]]
        print(
            g_, {k: round(float(np.mean([m[k] for m in marks])), 1) for k in marks[0]}, flush=True
        )
