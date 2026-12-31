"""Players and teams that evolve together, from random beginnings.

    python -m pokemon.evolve.entities OUT SEED WORKERS [generations=6] [size=30] [cups=6] [islands=1 or main,challengers,young,gold] [team=6] [games=emerald,gold] [model=haiku] [critic=sonnet] [code=haiku] [by=strength] [rules=gen3ou] [shows=battles or desk] [dollars=3] [founders=RUN,RUN] [within=1] [coaches=PLAYER.js,PLAYER.js] [luck] [human]

An entity is a player with its own team for each game. The player's genome is a JavaScript program that a language model writes (`code=haiku`, see `author.py`) or
a tree of small blocks (`grow.py`), the team's genome is its members, each any
Pokémon of the game with any legal moves, item, ability, nature, training and inborn values (`universe.py`). Nothing says how to play or what is strong.

    beginning     DRAW times as many random entities as an island holds; whoever loses a match is out, until the island is full. If players are programs, just enough of them.
                  With `founders` they are the best who live at the end of those runs, whose Pokémon can then mix
    each generation, on each island
        a few knockouts, each with its own draw. In half of them everyone plays with its own team, in the others the teams are dealt out evenly (`deal`).
            If players are programs, instead rounds in which nobody is out and everyone gets another team each time.
            Champions of the past take part as guests, so that nobody gets by with beating only its relatives. With `human`, everyone plays with teams that people
            built in half of the knockouts. No such team is ever a parent, and the exams have other ones
        fitness   the mean of the rounds that the player won, with whatever team, and the rounds won with its team, by whatever player
        the two that got furthest live on, the others die, and children take their places. If players are programs one in ELDERS lives on, good and different by all battles
            so far, and the rounds won are only for the record
            parents   two for the player and two for the team, among all who ever lived there, drawn by how good players and teams were in all battles so far.
                      Whoever has many like it among the living is drawn less by as much, so that no kind takes over by numbers
            child     a pair of player and team that stays together, or both halves mated. Then one change, in the player or in the team, never in both
    every EPOCH generations the best of all islands meet. The last island takes over the settings of the first, a little changed, and gets its best entity

What a person has to set wrong, an island sets for itself: how likely each kind of change is, how strongly winners are preferred and how often pairs stay together.
The rules of the game, the blocks, winning as the goal and the exam at the end are fixed, and the exam is never used for breeding.

With `within=1`, both parents of a team have the same line-up, so that a new one is not mated away at once. Players still mate with anyone.

With `trained`, a trained network from outside leads both teams in `LED` of the sparring battles. It is nobody's parent, and must not judge the teams afterwards (`coach.py`).
With `coaches`, players from elsewhere lead the teams in sparring too, beside the best of the run. Those are of one family, and teams can come to fit only them.

With `dollars`, the model that writes players is asked nothing that could cost more than so much in all, and then only teams go on. It says nothing on `model` and `critic`.

A run also watches itself. Dummy genes do nothing and are inherited like the others, so a gene that spreads no faster than they do has only been lucky. If changes
or matings do not happen as often as they should, `progress.jsonl` has an alarm. Every run leaves a trace of itself in OUT: `record.py` lists the files.

Here is who lives where, and when. `arena.py` has the battles, `birth.py` what happens from parents to child, and `ideas.py` the language model.
"""

import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pokemon.evolve import (
    arena,
    author,
    battles,
    birth,
    coach,
    desk,
    forecast,
    grow,
    ideas,
    talk,
)
from pokemon.evolve.forecast import Forecast
from pokemon.evolve.record import Record, dump, heirs
from pokemon.evolve.universe import Universe

# Pokémon in a team. With random sets of three, the best player that we have does not beat one that always takes the strongest move (50.2 +- 1.8%), so nothing
# better could be selected. With six it wins 60.0 +- 1.9%.
TEAM = 6
# Entities that live on, and random entities drawn for each place at the beginning.
STAY, DRAW = 2, 4
# If players are code, one in so many lives on. With one in two, fewer teams were born and runs were worse with 5 of 6 seeds.
ELDERS = 6
# Children in each generation that get a new program. All others have a parent's and differ by their team: battles cost next to nothing beside a language model, so
# teams can have many more tries. With as many tries for both, teams stayed near random, and players got worse with human ones.
WRITERS = 16
# With `code`, programs are written after one generation in so many. After the others only teams change, in one knockout, or a quarter as many without human teams. A run with 390 different
# teams had none that won more than 7% against human ones. In a trial of teams alone the best eight won 27% after 1000.
PACE = 5
# With a number here, programs are written after each of the first so many generations instead, and none later. An edit of a program written from nothing gained 0.9 +- 0.3 points,
# and one of a program from late in a run 0.0 +- 0.2.
EARLY = 0
# Battles of each team against human ones in each generation, to tell how good it is. Without them teams learned to beat each other: in the trial 25% fell to 8%.
# More of them make each generation better but not each hour: 20 generations with 128 took as long as 79 with 16, and their teams were level (-0.7 +- 2.8 points with Kakuna, six finished runs).
# So a run with 16 needs the generations. After the same 20, those with 128 were 7.0 +- 1.6 ahead.
SPAR = 16
# So many of these battles are led by a trained network, if there is one. In the others the players of the run lead, so that teams go on fitting them as well.
LED = 8
# So many different players, the best that live, lead all teams in these. Teams that evolved with one player only won 51% against human ones with it, and 30% with three others.
LEADERS = 4
# Human teams that every living team meets once more at the end, to tell which are the best of the run. By the ratings of the run the best eight won 1.3 +- 0.6 points less (24 runs).
FINALS = 100
# With `usage`, new parts of teams come at first as often as people have them, and ever more of them evenly. After this share of the run all do. So it is a
# start and not a goal: what people never tried stays in reach. One part changed on each Pokémon of 96 finished teams won 4.5 +- 1.6 points more if drawn by usage than evenly.
FADE = 0.5
# The forecast of teams looks at so many of the latest entities, and at all who live.
RECENT = 700
# Contests of four battles with human teams that each new program plays before parents are chosen, and how many of the best older ones play the same contests. Knockouts alone
# gave it about 50 battles, and then chance moves its result by as much as good and bad programs differ.
TRIAL, AGAINST = 90, 8
# Generations between two meetings of the islands, and guests in each knockout.
EPOCH, GUESTS = 3, 2
# What an island is for. On a `main` one everybody plays everybody. `challengers` only play the latest champions of the main ones, and so look for their weak spots.
# `young` ones have only the usual guests from outside. Both begin anew after each meeting, with new blood. An island with the name of a game only plays that game.
ROLES, AGAIN = ("main", "challengers", "young"), ("challengers", "young")
# Champions that the challengers face.
RIVALS = 4
# The island of those who live on none.
NOWHERE = -1
# So many of the best teams are measured against human ones after each generation, only for the record.
LOOKED = 5
# One match in so many is replayed for the record if a model writes programs. All of them took 47 MB for each generation of 48.
SHOWN = 3


@dataclass
class Island:
    number: int
    role: str
    settings: dict
    live: list[dict]
    # The generation in which it last began anew.
    since: int = 0

    @property
    def game(self) -> str | None:
        """The only game that is played there, if there is one."""
        return None if self.role in ROLES else self.role

    @property
    def name(self) -> str:
        return f"island{self.number}-"


class World:
    """Everyone who ever lived, and the islands."""

    def __init__(self, out: Path, workers: int, seed: int, games: tuple = ("emerald",), team: int = TEAM, size: int = 30, cups: int = 6, by: str = "rounds", luck: bool = False, say=None, code=None, human: bool = False, rules: str | None = None, shows: str = author.SHOWS[0], dollars: float | None = None, founders: tuple = (), coaches: tuple = (), trained=None, within: int = 0, usage: str | Path | None = None, **more):  # fmt: skip
        self.out, self.rng, self.size, self.count, self.by, self.luck = out, np.random.default_rng(seed), size, cups, by, luck  # fmt: skip
        numbers = {k: v for m in (arena, birth, forecast, ideas, sys.modules[__name__]) for k, v in vars(m).items() if k.isupper() and isinstance(v, int | float | dict | tuple)}  # fmt: skip
        self.record = Record(out, dict(seed=seed, games=games, team=team, size=size, cups=cups, by=by, luck=luck, human=human, rules=rules, shows=shows, dollars=dollars, founders=[str(x) for x in founders], coaches=[str(x) for x in coaches], trained=trained and trained.name, within=within, usage=usage and Path(usage).name) | more | numbers)  # fmt: skip
        self.games = {g: Universe(g, team, rules) for g in games}
        if usage and len(games) > 1:
            raise ValueError("What people use is told for one game")
        for u in self.games.values() if usage else ():
            u.learn(Path(usage))  # ty: ignore[invalid-argument-type]
        # Battles have random numbers of their own, or results would change which numbers births get.
        # A language model is shown battles that were lost. For branches they are those of one generation, so then all are traced, and for programs those of the whole run.
        self.arena = arena.Arena(out, workers, self.rng.spawn(1)[0], self.games, self.record, 1 if say else SHOWN if code else arena.TRACED)  # fmt: skip
        # Teams that people built, only to play with: they are nobody's parents. Their numbers are below 0. Those that a model tries its changes with are played with nowhere else.
        if human and set(games) != {"emerald"}:
            raise ValueError("There are human teams for emerald only")
        self.lent = tuple(dict(id=-1 - k, teams={"emerald": t}) for k, t in enumerate(desk.split(rules)[0] if shows == "desk" else arena.human_teams("training", rules=rules))) if human else ()  # fmt: skip
        self.grower = grow.Grower(self.arena.look(self.lent), self.rng)
        self.breeder = birth.Breeder(self.arena, self.grower, luck)
        self.writer = ideas.Writer(say, self.arena, self.grower) if say else None
        # With `code` players are programs that a language model writes, and trees otherwise.
        self.author = author.Author(code, self.arena, human, shows, dollars) if code else None
        # Those who live at the end of other runs, for the first generation.
        self.founders = [heirs(Path(x), self.record.settings) for x in founders]
        self.all: list[dict] = []
        self.islands: list[Island] = []
        # The furthest of each generation on every island, and those of the main ones alone.
        self.champions: list[dict] = []
        self.tops: list[dict] = []
        # What each player would choose in the recorded positions.
        self.does: dict[int, list[int]] = {}
        if self.author:
            self.author.does = self.does  # ty: ignore[invalid-assignment]
        # Players from outside who lead teams in sparring and do nothing else.
        self.coaches: list[dict] = []
        # A network that leads teams in a part of the sparring, or none.
        self.trained = trained
        if trained and not human:
            raise ValueError("A trained network leads teams against human ones only")
        # Whether both parents of a team have the same line-up.
        self.within = bool(within)
        self.outside = [Path(x).read_text().strip() + "\n" for x in coaches]
        if coaches and not (code and human):
            raise ValueError("Coaches lead teams against human ones, beside players that are code")
        # The first entity with the same player, for each: what one of them does tells of all.
        self.same: dict[int, int] = {}
        self.known: dict[str, int] = {}
        self.tried: set[int] = set()
        # All battles so far, for one rating over the whole run.
        self.rows: list[tuple] = []
        self.ratings: tuple[dict, dict] = ({}, {})
        # For each island who played last and what there is to tell about it, until the end of the generation.
        self.told: dict[int, tuple[list[dict], dict]] = {}

    def born(self, tree: list, teams: dict, generation: int, parents: tuple = (), how: str = "random", island: int = 0, **made) -> dict:  # fmt: skip
        n = len(self.all)
        if not parents:
            made |= dict(player_parents=[], team_parents=[], dummies={part: [f"{n}.{k}" for k in range(birth.DUMMIES)] for part in ("player", "team")}, birth=how, ways=dict(birth.SETTINGS))  # fmt: skip
        e = dict(id=n, born=generation, died=None, island=island, parents=list(parents), how=how, **made, tree=tree, teams=teams, fit={}, skill={}, power={}, habits={}, children=[])  # fmt: skip
        file = self.record.program(e)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(grow.program(tree))
        self.all.append(e)
        self.same[n] = self.known.setdefault(grow.program(tree), n)
        old = [self.all[i] for i in parents]
        self.record.birth(e, old)
        for p in old:
            p["children"].append(e["id"])
            # The dead have been written for the last time otherwise.
            if p["died"] is not None:
                self.record.save(p)
        return e

    def numbers(self, teams: dict) -> list[float] | None:
        """None for a human team, as `breed` hides what is in it."""
        if any("moves" not in m for t in teams.values() for m in t):
            return None
        return [x for g, u in self.games.items() for x in u.numbers(teams[g])]

    def hire(self) -> None:
        """The players from outside become entities that live nowhere, so that ratings can tell their share in a result. Nobody can have them as parents, and their own teams never play."""
        self.coaches = [self.born([grow.CODE, x], {g: u.team(self.rng) for g, u in self.games.items()}, 0, how="coach", island=NOWHERE) for x in self.outside]  # fmt: skip
        self.behave(self.coaches)
        for e in self.coaches:
            self.dies(e, 0)

    def dies(self, e: dict, generation: int) -> None:
        e["died"] = generation
        self.record.save(e)

    def behave(self, some: list[dict]) -> None:
        """What each would choose in the same recorded positions, and in how many percent of them that differs from each parent of its player."""
        for e, got in zip(some, self.arena.choices([self.record.program(e) for e in some]), strict=True):  # fmt: skip
            self.does[e["id"]] = got  # ty: ignore[invalid-assignment]
            e["differs"] = {p: round(100 * float(np.mean(np.array(got) != self.does[p])), 1) for p in e["player_parents"]}  # fmt: skip
            self.record.save(e)

    def cups(self, live: list[dict], count: int, generation: int | str, name: str = "", guests: tuple = (), lend: bool = True, **how) -> arena.Cups:  # fmt: skip
        """Knockouts that count: what they say goes into the life of everyone but the guests."""
        came = self.arena.cups(
            [*live, *guests], count, generation, name, guests=guests, lent=self.lent if lend else (), **how
        )  # fmt: skip
        self.rows += came.rows
        for e in live:
            i = e["id"]
            e["skill"][generation], e["power"][generation] = (round(100 / (1 + float(np.exp(-x[i]))), 1) for x in (came.skill, came.power))  # fmt: skip
            e["habits"][generation] = came.habits.get(i, {})
        return came.by_strength() if self.by == "strength" else came

    def settle(self, island: Island, generation: int) -> None:
        """Random entities play for the places of an island. The first generation can instead have the best of other runs, as many of each."""
        if self.founders and not generation:
            some = [run[k] for k in range(self.size) for run in self.founders if k < len(run)]
            island.live = [self.born(e["tree"], e["teams"], 0, how=whence, island=island.number) for whence, e in some[: self.size]]  # fmt: skip
            self.behave(island.live)
            return
        # Written players are few and good, so all of them stay.
        if self.author:
            some = self.author.first(min(self.size, 2 * WRITERS), f"{generation}-start" if generation else "start", island.name)  # fmt: skip
            trees = [some[k % len(some)] for k in range(self.size)]
        else:
            trees = [self.grower.player() for _ in range(DRAW * self.size)]
        while slow := [k for k, x in enumerate(self.arena.chosen(trees)) if x is None]:
            for k in slow:
                trees[k] = self.grower.player()
        some = [self.born(x, {k: u.team(self.rng) for k, u in self.games.items()}, generation, island=island.number) for x in trees]  # fmt: skip
        self.record.tell("", f"# Island {island.number}, {island.role}: {len(some)} random entities play for {self.size} places")  # fmt: skip
        self.behave(some)
        when = f"{generation}-start" if generation else "start"
        island.live, island.since = some, generation
        if len(some) > self.size:
            came = self.arena.cups(some, 1, when, island.name, self.size, game=island.game)
            self.rows += came.rows
            island.live = came.left[0][: self.size]
        if self.luck:
            island.live = [some[k] for k in self.rng.permutation(len(some))[: self.size]]
        stay = {e["id"] for e in island.live}
        for e in some:
            if e["id"] not in stay:
                self.dies(e, generation)

    def good(self, e: dict) -> float:
        """Player and team in log-odds, from the whole run so far. A child that has not played is like its parents."""
        if e["id"] in self.ratings[0]:
            return sum(x[e["id"]] for x in self.ratings)
        return sum(float(np.mean([x[i] for i in e[k] if i in x] or [0])) for x, k in zip(self.ratings, ("player_parents", "team_parents"), strict=True))  # fmt: skip

    def guests(self, island: Island) -> tuple:
        """Champions who play along. Challengers have nobody else to play."""
        if island.role == "challengers":
            some = self.tops[-RIVALS:]
        else:
            some = [self.grower.pick(self.champions) for _ in range(GUESTS)] if self.champions else []  # fmt: skip
            if some and not self.luck:
                # Rather those who still beat the ones that live here than those who are beaten for good.
                level = np.mean([self.good(e) for e in island.live])
                there = [*{e["id"]: e for e in self.champions}.values()]
                chance = np.array([1 / (1 + np.exp(level - self.good(e))) for e in there])
                drawn = self.rng.choice(len(there), min(GUESTS, len(there)), replace=False, p=chance / chance.sum())  # fmt: skip
                some = [there[k] for k in drawn]
        here = {e["id"] for e in island.live}
        return tuple(e for i, e in {x["id"]: x for x in some}.items() if i not in here)

    def tournament(self, island: Island, generation: int) -> tuple[arena.Cups, list[dict]]:
        """What the knockouts of a generation came to, and everyone of the island by fitness."""
        live, guests = island.live, self.guests(island)
        self.record.tell("", f"# Generation {generation}, island {island.number}")
        full = self.writes(generation - 1)
        duels = island.role == "challengers"
        count = self.count if full else 1 if self.lent else max(2, self.count // 4)
        # Teams are what changes most if players are code, and they are told apart best if each has several players and all play equally often: two rounds, each with teams dealt
        # anew, take as many battles as a knockout with own teams.
        rounds = self.author is not None and not duels
        came = self.cups(live, 2 * count if rounds else count, generation, island.name, guests, full, duels=duels, game=island.game, rounds=rounds)  # fmt: skip
        if self.lent:
            # The same players lead all teams in turn, so that a team has to be good for more than one. Before the first ratings they are any.
            known = {self.same[e["id"]]: e for e in live}
            leaders = sorted(known.values(), key=lambda e: -self.ratings[0].get(self.same[e["id"]], 0))[:LEADERS]  # fmt: skip
            rows, met = self.arena.spar(live, leaders + self.coaches, self.lent, SPAR, generation, self.trained, LED)  # fmt: skip
            self.rows += rows
            self.record.sparring(generation, met)
            self.trial(island, generation)
        for e in live:
            e["fit"][generation] = came.fit[e["id"]]
            self.record.save(e)
        different = len({tuple(self.does[e["id"]]) for e in live})
        self.told[island.number] = live, self.record.progress(generation, island.number, live, came.met, island.settings, {e["id"]: came.player[e["id"]] for e in guests}, different)  # fmt: skip
        self.rate()
        order = sorted(live, key=lambda e: (-came.fit[e["id"]], self.rng.random()))
        self.crown(island, order)
        return came, order

    def crown(self, island: Island, order: list[dict]) -> None:
        """Whom to remember of a generation: who got furthest, or if players are code the best by all battles, as a few quick knockouts are mostly luck."""
        # In the luck control not even the guests of later tournaments may depend on results.
        best = self.grower.pick(order) if self.luck else max(order, key=self.good) if self.author else order[0]  # fmt: skip
        self.champions.append(best)
        self.tops += [best] if island.role == "main" else []

    def writes(self, generation: int) -> bool:
        """Whether new players are made after this generation, or only new teams."""
        if generation < 0 or not self.author:
            return True
        return generation < EARLY if EARLY else generation % PACE == 0

    def trial(self, island: Island, generation: int) -> None:
        """The new players and the best of the older ones play the same contests, against those older ones, or against some of the new if there are none.

        So the best are tried again and again, and none stays the best because it was lucky once."""
        one = {self.same[e["id"]]: e for e in island.live}
        new = [e for i, e in one.items() if i not in self.tried]
        old = sorted((self.all[i] for i in self.tried if i in self.ratings[0] and self.all[i]["island"] == island.number), key=lambda e: -self.ratings[0][e["id"]])[:AGAINST]  # fmt: skip
        self.tried |= {*one}
        if new and len(new) + len(old) > 1:
            self.record.tell("", f"## Trial of {len(new)} new players and {len(old)} older ones")
            self.rows += self.arena.trial([*new, *old], old or new[:AGAINST], self.lent, TRIAL, generation, f"{island.name}trial")  # fmt: skip

    def breed(self, island: Island, generation: int, came: arena.Cups, order: list[dict]) -> None:
        """The best live on, the others die, and children take their places."""
        now = island.settings
        # A duel counts for as many rounds as a knockout has, or `pull` would hardly choose among the challengers.
        rounds = np.log2(self.size) if island.role == "challengers" else 1
        fit, player, team = ({e["id"]: rounds * x[e["id"]] for e in island.live} for x in (came.fit, came.player, came.team))  # fmt: skip
        if self.luck:
            fit = player = team = {e["id"]: 2 * self.rng.random() for e in island.live}
            order.sort(key=lambda e: -fit[e["id"]])
        if self.writer:
            self.breeder.ideas = self.writer.ask(self.all, order[0], generation, island.name)
        ahead = None
        recent = {e["id"] for e in island.live + self.all[-RECENT:] + self.coaches}
        if not self.luck:
            met = {i for r in self.rows for i in r[:4]}
            # Human teams are only there to play with, so the forecast must not learn from what is in them: each is a team like no other.
            teams = {i: self.all[i]["teams"] if i >= 0 else {g: [dict(species=f"{i}.{k}") for k in range(u.size)] for g, u in self.games.items()} for i in met}  # fmt: skip
            # One for players and one for teams, or one for both.
            by_player, by_team = arena.apart(self.rows)
            by_team = [r for r in by_team if all(i < 0 or i in recent for i in r[:4])]
            of_players, of_teams = (Forecast(x, self.does, teams, self.arena.forced, self.numbers) for x in (by_player, by_team))  # fmt: skip
            ahead = SimpleNamespace(players=of_players.players, parties=of_teams.parties, alike=of_teams.alike)  # fmt: skip
        some, near, pool = island.live, None, {}
        if ahead:
            # The dead can be parents too, by their rating from all battles so far, and kinds that many of the living are of have fewer children each.
            # Of the dead of long ago only the first with each player.
            some = [e for e in self.all if e["island"] == island.number and e["born"] >= island.since and e["id"] in self.ratings[0] and (e["id"] in recent or self.same[e["id"]] == e["id"])]  # fmt: skip
            player, team = self.ratings
            near = ahead.alike([self.does[e["id"]] for e in some], [e["teams"] for e in some])
            # Each species as the best team had it that ever had one, so that what died out can come back, and not with random moves.
            for e in sorted((e for e in self.all if e["id"] in team), key=lambda e: team[e["id"]]):
                for g, x in e["teams"].items():
                    pool.setdefault(g, {}).update({self.games[g].number(m): m for m in x})
            pool = {g: [*x.values()] for g, x in pool.items()}
        mates = birth.Mates(
            self.rng, some, (player, team), now["pull"], near, self.same, self.size // 2,
            {e["id"]: line_up(e) for e in some} if self.within else None,
        )  # fmt: skip
        next_ = order[:STAY]
        if self.author and not self.luck:
            # Good and different ones live on and play more battles, so that not only those are parents who had been lucky in their few: the best 24 by sparring had won 41% there
            # and won 30% afterwards.
            next_ = [self.all[i] for i in mates.stay(max(STAY, self.size // ELDERS))]
            order = next_ + [e for e in order if not any(e is x for x in next_)]
        stay = len(next_)
        self.record.choice(generation, island.number, next_, order, came, mates)
        # Twins of the two that live on, or of each other, would only be more of the same.
        taken = {tuple(self.does[e["id"]]) for e in next_}
        plans = []
        for k in range(self.size - len(next_)):
            still = self.author is not None and (
                k >= WRITERS or not self.writes(generation) or self.author.purse.spent
            )
            plans.append(self.breeder.plan(self.all, *mates.two(), mates.whole(), now, still))
        self.breeder.chosen(plans, (player, team), some)
        programs = self.author.children(plans, generation, island.name, 1, self.all, self.ratings[0], self.same) if self.author else [None] * len(plans)  # fmt: skip
        for plan, some_ in zip(plans, programs, strict=True):
            child = self.breeder.child(self.all, plan, generation + 1, island.live, ahead, taken, some_, pool)  # ty: ignore[invalid-argument-type]  # fmt: skip
            next_.append(self.born(**child, island=island.number))
        for e in order[stay:]:
            self.dies(e, generation)
        island.live = next_
        self.behave(next_[stay:])

    def meet(self, generation: int) -> None:
        """The best of each island play. The last main island gets the winner of the main ones and its settings, a little changed.

        The best of the other islands come to all main ones, whatever they won: they have what is missing there. The challengers and the young
        begin anew.
        """
        self.record.tell("", f"# The islands meet after generation {generation}")
        best = self.champions[-len(self.islands) :]
        came = self.arena.cups(best, 2 * self.count, generation, "meeting-")
        self.rows += came.rows
        fit = (came.by_strength() if self.by == "strength" else came).fit
        order = sorted(self.islands, key=lambda x: -fit[best[x.number]["id"]])
        main, others = ([x for x in order if (x.role == "main") == is_main] for is_main in (True, False))  # fmt: skip
        moves = [(main[0], main[-1])] if len(main) > 1 else []
        if moves:
            main[-1].settings = birth.settings(self.rng, main[0].settings)
        moves += [(x, y) for x in others for y in main]
        # Each takes the place of a child, which has not played yet.
        places: Counter = Counter()
        for a, b in moves:
            places[b.number] += 1
            x, place = best[a.number], -places[b.number]
            self.dies(b.live[place], generation)
            b.live[place] = self.born(x["tree"], x["teams"], generation + 1, (x["id"],), f"moved from island {a.number} to {b.number}", b.number,
                                      player_parents=[x["id"]], team_parents=[x["id"]], genes=[], mutation=dict(kind="none", old="", new=""), team_mutation="", dummies={k: [*v] for k, v in x["dummies"].items()}, birth=dict(copy_of=x["id"], island=a.number), ways=x["ways"])  # fmt: skip
            self.behave([b.live[place]])
        self.record.meeting(generation, [dict(island=x.number, role=x.role, entity=best[x.number]["id"], rounds=round(fit[best[x.number]["id"]], 3)) for x in order],
                            [dict(entity=best[a.number]["id"], of=a.number, to=b.number) for a, b in moves], [x.settings for x in self.islands])  # fmt: skip
        for x in self.islands:
            if x.role in AGAIN:
                for e in x.live:
                    self.dies(e, generation)
                self.settle(x, generation + 1)

    def rate(self) -> None:
        """Everybody who has played, on one scale, from all battles so far."""
        same = self.same
        # The trained network is no entity, so it stands for itself.
        rows = [(same.get(p, p), x, same.get(q, q), y, *r) for p, x, q, y, *r in self.rows]
        kin = ({i: [same[k] for k in self.all[i]["player_parents"]] for i in same.values()}, {e["id"]: e["team_parents"] for e in self.all})  # fmt: skip
        player, team = (arena.strengths(some, kin)[k] for k, some in enumerate(arena.apart(rows)))
        # With human teams, 0 is the mean of them. Otherwise it is where the first generation began, and moves with all that is learned later.
        zero = float(np.mean([x for i, x in team.items() if arena.OUTSIDE < i < 0] or [0]))
        # Whoever lost its place at the beginning has not played with human teams.
        met = {i for r in self.rows for i in r[:4] if i in team and self.same.get(i) in player}
        self.ratings = {i: player[same[i]] for i in met}, {i: team[i] - zero for i in met}

    def review(self, generation: int) -> None:
        """What can only be told from everyone together."""
        mains = sum(x.role == "main" for x in self.islands)
        # These look at everyone who ever lived, or play battles that teach the run nothing. In every generation, those took a fifth of its time.
        whole = self.writes(generation) or generation % PACE == 0 or generation == self.record.settings["generations"]  # fmt: skip
        if whole:
            self.record.genes(self.all)
            self.record.mutations(self.all, self.ratings[0])
        self.record.winner(generation, self.all, max(self.tops[-mains:], key=lambda e: e["fit"][generation]))  # fmt: skip
        self.record.ratings(self.all, *self.ratings)
        # What a model wrote in this generation is for the children that play in the next.
        wrote = dict(written_for_next=dict(self.author.work), dollars=round(self.author.purse.dollars, 3)) if self.author else {}  # fmt: skip
        if self.author:
            self.author.work.clear()
        for live, row in self.told.values():
            best = sorted(live, key=lambda e: -self.ratings[1][e["id"]])[:LOOKED]
            # With a player that nobody here knows, and with the best of this run.
            own = self.record.program(max(live, key=lambda e: self.ratings[0][e["id"]]))
            humans = {name: self.arena.against_humans([e["teams"]["emerald"] for e in best], 40, file) for name, file in (("race.js", None), ("best player here", own))} if self.lent and whole else {}  # fmt: skip
            self.record.line(row, live, self.ratings, humans, alarms=self.breeder.alarms(), **wrote)
            marks = "; ".join(f"{k.replace('_', ' ')}: mean {x['mean']:g}, best {x['best']:g}" for k in ("players", "teams") if (x := row[k]))  # fmt: skip
            marks += "".join(f"; teams led by {k} beat human ones: mean {x['mean']:g}%, best {x['best']:g}%" for k, x in row["teams_beat_humans"].items())  # fmt: skip
            cost = f", {row['dollars']} dollars" if wrote else ""
            print(f"generation {generation}, island {row['island']}: #{row['furthest']} got furthest; {marks}; {row['seconds']} s{cost}", *(f"ALARM {x}" for x in row["alarms"]), sep="\n  ", flush=True)  # fmt: skip

    def finals(self) -> None:
        """Which teams are the best of the run: new battles with human teams tell more of that than its ratings."""
        live = [e for x in self.islands for e in x.live]
        leader = max(live, key=lambda e: self.ratings[0][e["id"]])
        won = self.arena.finals(live, leader, self.lent, FINALS)
        self.record.best(leader, sorted(live, key=lambda e: (-won[e["id"]], e["id"])), won)


def line_up(e: dict) -> tuple:
    """The species of an entity's teams, in whatever order they stand."""
    return tuple((g, tuple(sorted(m["species"] for m in t))) for g, t in sorted(e["teams"].items()))  # fmt: skip


def run(out: Path, seed: int, workers: int, generations: int = 6, islands: int | tuple = 1, critic=None, **more) -> World:  # fmt: skip
    """`more` goes to `World`. There `say` asks the language model that writes branches, and here `critic` a better one that reads all that work every EPOCH generations.

    With `luck`, who lives on and breeds does not depend on fitness: what happens then is not evolution's merit.

    With `by="strength"`, fitness is not the rounds won but how good player and team each seem from all battles of the same knockouts, whoever they met.
    """
    start = time.time()
    roles = ("main",) * islands if isinstance(islands, int) else tuple(islands)
    if roles[0] != "main" or {*roles} - {*ROLES, *more.get("games", ())}:
        raise ValueError(f"islands: {ROLES} or a game, the first one main, not {roles}")
    if more.get("luck") and (len(roles) > 1 or more.get("say")):
        raise ValueError("The luck control is for one island without a model, as meetings and prompts depend on results")  # fmt: skip
    w = World(out, workers, seed, generations=generations, islands=roles, **more)
    w.islands = [Island(i, role, dict(birth.SETTINGS), []) for i, role in enumerate(roles)]
    for x in w.islands:
        w.settle(x, 0)
    w.hire()
    # The islands begin with different settings, or there would be nothing to choose from.
    for x in w.islands[1:]:
        x.settings = birth.settings(w.rng, x.settings)
    for g in range(generations + 1):
        came = [w.tournament(x, g) for x in w.islands]
        meets = len(roles) > 1 and g % EPOCH == EPOCH - 1 and g < generations
        for x, got in zip(w.islands, came, strict=True):
            # Children of an island that is about to begin anew would never play.
            if g < generations and not (meets and x.role in AGAIN):
                for u in w.games.values():
                    u.hint = max(0.0, 1 - g / (FADE * generations)) if u.habits else 0.0
                w.breed(x, g, *got)
        w.review(g)
        if critic and (g == generations or g % EPOCH == EPOCH - 1):
            w.record.critique(g, critic)
        if meets:
            w.meet(g)
    if w.lent:
        w.finals()
    used = {k: dict(getattr(x, "used", {})) for k, x in (("used", more.get("say")), ("used_by_critic", critic))}  # fmt: skip
    w.record.finish(seconds=round(time.time() - start), **used, settings=[x.settings for x in w.islands])  # fmt: skip
    return w


if __name__ == "__main__":
    os.nice(19)
    more: dict = dict(x.split("=") for x in sys.argv[4:] if "=" in x)
    games_ = tuple(more.pop("games", "emerald").split(","))
    model, by_ = more.pop("model", None), more.pop("by", "rounds")
    # Whenever a model writes, a better one reads what it did, unless critic=none.
    critic_ = more.pop("critic", "sonnet")
    code_, rules_, effort_ = (more.pop(k, None) for k in ("code", "rules", "effort"))
    say_, read_ = (talk.claude(x) if model and x != "none" else None for x in (model, critic_))
    islands_, shows_ = more.pop("islands", "1"), more.pop("shows", author.SHOWS[0])
    coaches_ = tuple(Path(x).resolve() for x in more.pop("coaches", "").split(",") if x)
    trained_ = coach.Coach(Path(x), Path(os.environ.get("POKEMON_OU", battles.HERE.parent / "ou"))) if (x := more.pop("trained", "")) else None  # fmt: skip
    founders_ = tuple(Path(x).resolve() for x in more.pop("founders", "").split(",") if x)
    usage_ = more.pop("usage", None)
    done = run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), int(sys.argv[3]), games=games_, islands=int(islands_) if islands_.isdigit() else tuple(islands_.split(",")), luck="luck" in sys.argv, human="human" in sys.argv, by=by_, rules=rules_, shows=shows_, founders=founders_, usage=usage_, coaches=coaches_, trained=trained_, say=say_, code=(lambda: talk.claude(code_, effort_)) if code_ else None, critic=read_, **{k: int(v) for k, v in more.items()})  # fmt: skip
    old = [e for e in done.all if e["fit"]]
    # A plain hard hitter, and a stronger player that a language model improved over many rounds.
    exam = {n: dict(zip([e["id"] for e in old], done.arena.exam(old, r, 120), strict=True)) for n, r in (("plain", "estimate"), ("strong", str(battles.HERE / "general/race.js")))}  # fmt: skip
    dump(done.out / "exam.json", exam)
    # Against teams that people built, which tells apart what beats nearly all random ones. It comes second, so that the first is kept if their data are missing.
    if "emerald" in done.games and done.games["emerald"].size == 6:
        exam |= {f"{n}_humans": dict(zip([e["id"] for e in old], done.arena.exam_humans(old, r, 120), strict=True)) for n, r in (("plain", "estimate"), ("strong", str(battles.HERE / "general/race.js")))}  # fmt: skip
        dump(done.out / "exam.json", exam)
    for g_ in range(max(g for e in old for g in e["fit"]) + 1):
        for n, marks in exam.items():
            some = [marks[e["id"]] for e in old if g_ in e["fit"]]
            print(g_, n, {k: round(float(np.mean([m[k] for m in some])), 1) for k in some[0]}, flush=True)  # fmt: skip
