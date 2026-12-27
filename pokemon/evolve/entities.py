"""Players and teams that evolve together, from random beginnings.

    python -m pokemon.evolve.entities OUT SEED WORKERS [generations=3] [size=10] [cups=6] [games=emerald,gold] [luck]

An entity is a player with its own team for each game. The player's genome is its program, the team's genome is its three members, each any
Pokémon of the game with any legal moves, item, ability, nature, training and inborn values (`universe.py`).
They win, breed and die together:

    each generation
        a few knockouts, each with its own draw       fitness = mean number of rounds won
        the two that got furthest live on
        the others die, and children take their places
            parents    drawn by fitness: one more round won makes a parent four times as likely
            player     the mother's program, with each part in which the father differs taken over by a coin, then perhaps a mutation
            team       three of the parents' members, then perhaps one new Pokémon, or one new part for a member

OUT/entities.jsonl has every birth and death. The exam at the end is never used for breeding.
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.evolve import bank, battles, coevolve, tune
from pokemon.evolve.universe import Universe

# Battles in a match, half in each seat. With an even number, health left settles a tie.
MATCH = 12
# A tournament battle stops after so many turns, and the health left decides. Random players often never attack: a third of their battles
# went on to turn 300, at 30 times the cost of a normal one, which takes about 10 turns.
TURNS = 40
# Entities that live on, and how much likelier one more round won makes a parent.
STAY, PULL = 2, 4
# The chance of a mutation in a child's program, of a new member in each of its teams, and of one new part for a member.
CHANGE, MEMBER, PART = 0.7, 0.3, 0.5
# What a random term multiplies: something about the action, and something about the position. Most are 0 for most actions.
ACTION = (
    "a.damage", "a.knockout", "a.accuracy", "a.heal", "a.cost", "a.inflictChance", "a.priority", "a.statChance", "a.flinch", "a.uses",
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


def term(rng) -> str:
    return f"    v += {rng.normal():.3f} * ({rng.choice(ACTION)} || 0) * ({rng.choice(POSITION)} || 0);\n"


def program(rng) -> str:
    """A random player: it adds up four random terms for each action and takes the action with the most."""
    return HEAD + "".join(term(rng) for _ in range(4)) + TAIL


def parents(rng, fit: dict) -> tuple[int, int]:
    p = np.array([float(PULL) ** x for x in fit.values()])
    a, b = rng.choice([*fit], 2, replace=False, p=p / p.sum())
    return int(a), int(b)


class World:
    def __init__(self, out: Path, workers: int, seed: int, games: tuple):
        self.out, self.rng, self.all = out, np.random.default_rng(seed), []
        out.mkdir(parents=True, exist_ok=True)
        (out / "entities.jsonl").write_text("")
        self.games = {g: Universe(g) for g in games}
        self.workers = battles.Workers(out, workers)

    def log(self, event: str, generation: int, e: dict) -> None:
        with (self.out / "entities.jsonl").open("a") as f:
            f.write(json.dumps(dict(event=event, generation=generation) | e) + "\n")

    def born(self, text: str, teams: dict, generation: int, parents: tuple = (), how: str = "random") -> dict:  # fmt: skip
        e = dict(id=len(self.all), born=generation, parents=list(parents), how=how, teams=teams, fit={}, died=None)  # fmt: skip
        self.file(e).write_text(text)
        self.all.append(e)
        self.log("birth", generation, e)
        return e

    def file(self, e: dict) -> Path:
        return self.out / f"{e['id']}.js"

    def play(self, matches: list, limit: float = 120, turns: int = TURNS) -> list[np.ndarray]:
        """Plays (player, its teams, rival, its teams, [(game, seed), ...]). Rows of (won, health left) per battle, or zeros after a fault."""
        asked, where = [], []
        for n, (a, x, b, y, some) in enumerate(matches):
            for game in dict.fromkeys(g for g, _ in some):
                team, rival = (z[game] if isinstance(z[game][0], list) else [z[game]] for z in (x, y))  # fmt: skip
                seeds = [s for g, s in some if g == game]
                rows = [dict(team=team[k % len(team)], rival=rival[k % len(rival)], seed=s) for k, s in enumerate(seeds)]  # fmt: skip
                asked.append(dict(job="match", rules=self.games[game].rules, turns=turns, player=str(a), against=str(b), games=rows))  # fmt: skip
                where.append(n)
        out: list = [[] for _ in matches]
        for n, q, r in zip(where, asked, self.workers.ask(asked, limit), strict=True):
            if "ok" not in r and r.get("fault") == 1:
                raise RuntimeError(f"{q['against']} failed: {r['error']}")
            out[n] += [(g[0], g[3]) for g in r["ok"]] if "ok" in r else [(0, -1)] * len(q["games"])
        return [np.array(x, float) for x in out]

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

    def cups(self, live: list[dict], count: int) -> dict:
        """Mean rounds won in `count` knockouts that are played at the same time. With an odd number one has a bye, which is no win."""
        won = Counter({e["id"]: 0 for e in live})
        fields = [[live[i] for i in self.rng.permutation(len(live))] for _ in range(count)]
        while len(fields[0]) > 1:
            pairs = [(f[k], f[k + 1]) for f in fields for k in range(0, len(f) - 1, 2)]
            half, matches = MATCH // 2, []
            for a, b in pairs:
                # Both seats play, as the first seat can matter.
                for p, q in ((a, b), (b, a)):
                    matches.append((self.file(p), p["teams"], self.file(q), q["teams"], self.seeds(half)))  # fmt: skip
            rows = self.play(matches)
            winners = []
            for n, (a, b) in enumerate(pairs):
                first, second = rows[2 * n].mean(0), rows[2 * n + 1].mean(0)
                winners.append(a if tuple(first) > tuple(second) else b)
            won.update(e["id"] for e in winners)
            step = len(pairs) // count
            # Whoever had the bye plays first in the next round.
            fields = [f[2 * step :] + winners[c * step : (c + 1) * step] for c, f in enumerate(fields)]  # fmt: skip
        return {i: n / count for i, n in won.items()}

    def player(self, a: dict, b: dict) -> tuple[str, str]:
        """The program of a child of `a` and `b`, and how it came about."""
        mother, father = self.file(a).read_text(), self.file(b).read_text()
        (merged,) = coevolve.trees([dict(how="merge", mother=mother, father=father, seed=0)])
        taken: list = []
        for x in merged["children"]:
            part = bank.spans(mother, x["child"])
            if self.rng.random() < 0.5 and not any(bank.clash(part, t) for t in taken):
                taken.append(part)
        text = bank.apply(mother, [s for t in taken for s in t])
        how = f"{len(taken)} of {len(merged['children'])} differences from the father"
        if self.rng.random() < CHANGE:
            text, what = self.mutate(text, father)
            how += f", {what}"
        return text, how

    def mutate(self, text: str, father: str) -> tuple[str, str]:
        kind, spots = self.rng.random(), tune.genes(text)
        if kind < 0.4 and spots:
            a, b = spots[self.rng.integers(len(spots))]
            new = tune.decimal(float(text[a:b]) * float(np.exp(self.rng.normal(0, 0.7))))
            return text[:a] + new + text[b:], f"{text[a:b]} -> {new}"
        at = text.find("    if (v > top)")
        if kind < 0.8 and at >= 0:
            new = term(self.rng)
            return text[:at] + new + text[at:], f"new term {new.strip()}"
        ask = dict(how="change", mother=text, father=father, seed=int(self.rng.integers(2**31)))
        (x,) = coevolve.trees([ask])
        return (x["child"], x["did"][0]["edit"]) if x.get("did") else (text, "nothing")

    def team(self, game: str, a: list[dict], b: list[dict]) -> tuple[list[dict], str]:
        """Three of the parents' members. Where both have the same Pokémon, a child of the two takes its place."""
        u, rng, how = self.games[game], self.rng, ""
        pool = {u.number(m): m for m in b}
        for m in a:
            n = u.number(m)
            same = n in pool and pool[n]["species"] == m["species"] and pool[n] != m
            pool[n] = u.blend(rng, m, pool[n]) if same else m
        out = [[*pool.values()][i] for i in rng.choice(len(pool), len(a), replace=False)]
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
        for _ in range(30):
            text, how = self.player(a, b)
            if text not in there and self.works(text):
                break
        else:
            text, how = self.file(a).read_text(), "a copy of the mother"
        teams = {}
        for g in self.games:
            teams[g], new = self.team(g, a["teams"][g], b["teams"][g])
            how += new
        return self.born(text, teams, generation, (a["id"], b["id"]), how)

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


def run(out: Path, seed: int, workers: int, generations: int = 3, size: int = 10, cups: int = 6, games: tuple = ("emerald",), luck: bool = False) -> World:  # fmt: skip
    """With `luck`, who lives on and breeds does not depend on fitness: what happens then is not evolution's merit."""
    w = World(out, workers, seed, games)
    live: list = []
    while len(live) < size:
        if w.works(text := program(w.rng)):
            live.append(w.born(text, {g: u.team(w.rng) for g, u in w.games.items()}, 0))
    for g in range(generations + 1):
        fit = w.cups(live, cups)
        for e in live:
            e["fit"][g] = fit[e["id"]]
        if g == generations:
            break
        if luck:
            fit = {i: 2 * w.rng.random() for i in fit}
        order = sorted(live, key=lambda e: (-fit[e["id"]], w.rng.random()))
        next_ = order[:STAY]
        there = {w.file(e).read_text() for e in next_}
        while len(next_) < size:
            a, b = (w.all[i] for i in parents(w.rng, fit))
            next_.append(w.child(a, b, g + 1, there))
            there.add(w.file(next_[-1]).read_text())
        for e in order[STAY:]:
            e["died"] = g
            w.log("death", g, e)
        live = next_
        print(g, "furthest:", [(e["id"], round(fit[e["id"]], 2)) for e in order[:3]], flush=True)
    return w


if __name__ == "__main__":
    os.nice(19)
    more: dict = dict(x.split("=") for x in sys.argv[4:] if "=" in x)
    games_ = tuple(more.pop("games", "emerald").split(","))
    done = run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3]), games=games_, luck="luck" in sys.argv, **{k: int(v) for k, v in more.items()})  # fmt: skip
    last = max(done.all[0]["fit"].keys() | {g for e in done.all for g in e["fit"]})
    for g_ in range(last + 1):
        now = [e for e in done.all if g_ in e["fit"]]
        marks = done.exam(now, "estimate", 120)
        print(
            g_, {k: round(float(np.mean([m[k] for m in marks])), 1) for k in marks[0]}, flush=True
        )
