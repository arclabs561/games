"""From parents to child: who breeds, mating, and one change, for the genome of a player and for that of a team.

Mating and changes are blind. TRIES children are made of the same parents, and what `forecast.py` expects of them chooses one, before any battle.
"""

from collections import Counter

import numpy as np

from pokemon.evolve import grow
from pokemon.evolve.arena import Arena
from pokemon.evolve.forecast import Forecast, draw
from pokemon.evolve.universe import BORROW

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
# How many spreads better than the rest parents have to be, or there is an alarm. With the settings above it should be about 1.
LEAD = 0.4
# Players and teams that are made for each child, of which one is born. Most changes of a player change nothing that it does, so more are made, at most MORE times as many.
TRIES, MORE = 12, 5
# A team costs no work to look at, so there are more of these, and the chance that a changed one gets one more change, and so on. One new part of a good team is worth 1.6%
# of the health, up or down, which 16 battles with an error of 5 to 7% do not show. Several at once differ by two to three times as much and cost little on average.
PARTIES, ONWARD = 60, 0.75
# How much of the doubt decides which of those is born: with 0 the one that is expected to be best, with 1 the best by one guess that fits what is known. With 1 the guess agreed
# at 0.05 with how good a team then was, and what was expected at 0.38, as the doubt was larger than the differences between the 60.
BOLD = 0.25
# Genes that do nothing, in the player and in the team of each entity.
DUMMIES = 20
# How often each kind of change of a team comes: another one begins the battle, a new Pokémon, or one new part for a member.
# A random new Pokémon makes a good team worse by 8 to 15% of the health and hardly ever better, so it is rare. Half of them are not random, but as the best team had it that
# ever had one of its species.
KINDS = {"begins": 0.05, "new Pokémon": 0.05, "new part": 0.9}


def varied(good: np.ndarray, near: np.ndarray, most: int) -> np.ndarray:
    """The places of `most` good ones, each chosen for how good it is less the log of how many like it have been chosen before.

    Of the plain best, after 40 generations 91% of all members were of six species, and the logarithm for the crowd was the same for all and chose nothing.
    In three pairs of runs of 14 generations this was better each time, by 5 to 15% of the health in battles with human teams. Likeness counts from that of the two
    most different, or where all share most of their Pokémon the crowd would be the same for all once more.
    """
    some = np.isfinite(good)
    least = near[np.ix_(some, some)].min() if some.any() else 0
    # Those who cannot be chosen may be less alike than that.
    near = np.maximum(near - least, 0) / (1 - least) if least < 1 else near
    left, crowd, out = good.astype(float), np.ones(len(good)), []
    for _ in range(min(most, int(some.sum()))):
        out.append(k := int(np.argmax(left - np.log(crowd))))
        left[k] = -np.inf
        crowd = crowd + near[k]
    return np.array(out, int)


class Mates:
    """Everybody who can be a parent, and how likely.

    Each genome has two parents of its own, the player's drawn by what players did and the team's by what teams did. With one parent drawn by its player, one by its
    team, and both genomes mated from the two, children were no better than the middle of a good and an average parent.

    `worth` has how good each player and each team is, in log-odds or in rounds won. `near` has how alike each two players and each two teams are, from 0 to 1. Then
    a parent that has many like it among the living is less likely by as much, so that a kind cannot take over by numbers alone (fitness sharing).

    One more round or log-odds makes a parent `pull` times as likely, or one spread more where they differ by less. Programs differed by 0.2 in log-odds and teams by
    1.7, so without that teams were chosen and programs drawn by lot. Only `most` of them, good and different, can be parents, by each genome and as a pair: among all 500 who had ever lived
    the best had a chance of 2%, the random ones of the beginning still had children, and teams got no better in 10 generations. `same` gives the first entity with the same player for each, as a program is one parent
    however many had it.

    With `kinds`, the line-up of each, the second parent of a team has the line-up of the first. Rare ones had mated with others in 78% of their births, and 28% of their children kept the six.
    """

    def __init__(self, rng, some: list[dict], worth: tuple[dict, dict], pull: float, near: tuple | np.ndarray | None = None, same: dict | None = None, most: int | None = None, kinds: dict | None = None):  # fmt: skip
        self.rng, self.ids, self.kinds = rng, [e["id"] for e in some], kinds
        near = np.zeros((2, len(some), len(some))) if near is None else np.array(near)
        living = np.array([e["died"] is None for e in some])
        # The place of the first entity with the same player, for each. A team has no copies.
        at: dict = {}
        first = np.array([at.setdefault((same or {}).get(i, i), k) for k, i in enumerate(self.ids)])
        # For the player and for the team: what counts for an entity, and what counts for a draw, where all copies are one.
        self.logs, self.value, self.near, crowds = [], np.zeros(len(some)), near.mean(0), np.zeros(len(some))  # fmt: skip
        self.living, most = living, most or len(some)
        for x, of, close in zip(worth, (first, np.arange(len(some))), near, strict=True):
            one = of == np.arange(len(some))
            lives = np.bincount(of[living], minlength=len(some)) > 0
            crowd = np.log(1 + (close * (lives & ~np.eye(len(some), dtype=bool))).sum(1))
            good = np.array([x[i] for i in self.ids], float)
            spread = good[one].std() or 1.0
            value = good * np.log(pull) / min(1.0, spread)
            self.value += value[of] / 2
            crowds += crowd[of] / 2
            # Of all, as a mate of the same kind need not be among those who can be first.
            self.any = value - crowd
            self.logs.append(
                only(value - crowd, varied(np.where(one, value, -np.inf), close, most))  # ty: ignore[invalid-argument-type]
            )
        # A pair has to be good as a whole, so its two halves need not both be among the best.
        self.pairs = soft(only(self.value - crowds, varied(self.value, self.near, most)))

    def stay(self, count: int) -> list[int]:
        """Those of the living who are to live on, the best first."""
        some = varied(np.where(self.living, self.value, -np.inf), self.near, count)
        return [self.ids[k] for k in sorted(some, key=lambda k: -self.value[k])]

    def whole(self) -> int:
        """One by both its genomes, for a pair that stays together."""
        return self.ids[self.rng.choice(len(self.ids), p=self.pairs)]

    def two(self) -> list[tuple[int, int]]:
        """Two different ones for the player, if there are, and two for the team."""
        out = []
        for logs in self.logs:
            a, b = (
                self.rng.choice(len(logs), 2, replace=False, p=soft(logs))
                if np.isfinite(logs).sum() > 1
                else [int(np.argmax(logs))] * 2
            )
            out.append((self.ids[a], self.ids[b]))
        if self.kinds:
            out[1] = (out[1][0], self.mate(out[1][0]))
        return out

    def mate(self, first: int) -> int:
        """Another one with the line-up of this one for its team, or itself if there is none."""
        assert self.kinds is not None
        k = [n for n, i in enumerate(self.ids) if i != first and self.kinds[i] == self.kinds[first]]
        return self.ids[self.rng.choice(k, p=soft(self.any[k]))] if k else first

    def chances(self) -> dict[str, np.ndarray]:
        """How likely each is the first parent of a player, of a team, and of a pair."""
        return dict(player=soft(self.logs[0]), team=soft(self.logs[1]), pair=self.pairs)


def only(logs: np.ndarray, places: np.ndarray) -> np.ndarray:
    out = np.full(len(logs), -np.inf)
    out[places] = logs[places]
    return out


def soft(logs: np.ndarray) -> np.ndarray:
    x = np.exp(logs - logs.max())
    return x / x.sum()


def settings(rng, old: dict) -> dict:
    """The same settings, each a little changed."""
    new = {k: v * float(np.exp(rng.normal(0, SHIFT))) for k, v in old.items()}
    top = {"pull": 16.0, "pair": 0.9, "change": 1.0, "player": 0.9}
    low = {"pull": 1.5, "change": 0.4}
    return {k: round(min(max(v, low.get(k, LEAST)), top.get(k, 10.0)), 3) for k, v in new.items()}


class Breeder:
    def __init__(self, arena: Arena, grower: grow.Grower, luck: bool = False):
        self.arena, self.grower, self.rng, self.games, self.luck = arena, grower, grower.rng, arena.games, luck  # fmt: skip
        # Branches from a language model that wait for a child, each with the one that it is to replace.
        self.ideas: list[tuple] = []
        # What was meant to happen and what did, for the alarms.
        self.meant: dict = Counter()
        # How much better parents were than all who could have been, in spreads, for each parent.
        self.lead: dict[str, list[float]] = dict(players=[], teams=[])

    def idea(self, tree: list, old: list, new: list) -> tuple[list, dict] | None:
        """The tree with a branch that a language model wrote, in place of the one that it was written for, if the tree has that."""
        places = [at for at, x, scope in grow.walk(tree) if x == old and grow.free(new) <= {*scope}]
        if not places:
            return None
        at = self.grower.pick(places)
        return grow.put(tree, at, new), dict(kind="idea", at=[*at], old=grow.show(old), new=grow.show(new))  # fmt: skip

    def pick(self, expected: tuple | None, count: int) -> tuple[int, list[dict]]:
        """One of several, by a guess at how good they are that fits all battles so far, and what is known of each. Without a forecast it is any of them."""
        if expected is None:
            return int(self.rng.integers(count)), [{} for _ in range(count)]
        mean, doubt = expected
        guess, spread = draw(self.rng, mean, BOLD**2 * doubt), np.sqrt(np.diag(doubt))
        return int(guess.argmax()), [dict(expected=round(float(m), 2), doubt=round(float(s), 2), guess=round(float(g), 2)) for m, s, g in zip(mean, spread, guess, strict=True)]  # fmt: skip

    def attempt(self, a: dict, b: dict, change: bool, now: dict, kind: str, idea: tuple | None) -> dict:  # fmt: skip
        """One child of two trees, perhaps with a change: `idea`, where the child has the branch that it is for, or a random one."""
        mated, genes = self.grower.mate(a["tree"], b["tree"]) if a is not b else (a["tree"], [])
        # Before any change, so that the change falls on something that matters.
        tidied = grow.simplify(mated)
        tree, mutation = tidied, dict(kind="none", old="", new="")
        if change:
            tree, mutation = idea and self.idea(tidied, *idea) or self.grower.mutate(tidied, {k: float(k == kind) for k in grow.CHANGES})  # fmt: skip
            if mutation["kind"] == "none":
                # Not every player has something for each kind, such as a number to nudge.
                tree, mutation = self.grower.mutate(tidied, {k: now[k] for k in grow.CHANGES})
        return dict(tree=tree, genes=genes, mated=mated, tidied=tidied, mutation=mutation, idea=idea if mutation["kind"] == "idea" else None)  # fmt: skip

    def written(self, a: dict, some: list[dict], forecast: Forecast | None, taken: set) -> dict:  # fmt: skip
        """`player` for a player that is code: one of the programs that `author.py` has for this child, or the first parent's again if there is none."""
        trees = [a["tree"], *(x["tree"] for x in some)]
        does = [tuple(d) for d in self.arena.chosen(trees)]  # ty: ignore[invalid-argument-type]
        new = [k for k, d in enumerate(does) if k and d not in taken]
        places = new or [0]
        n, marks = self.pick(forecast and forecast.players([does[k] for k in places]), len(places))  # ty: ignore[invalid-argument-type]
        tried = [dict(program=places[k], **mark, took=k == n) for k, mark in enumerate(marks)]
        taken.add(does[k := places[n]])
        why = {x: v for x, v in some[k - 1].items() if x != "tree"} if k else {}
        mutation = dict(kind="written" if k else "none", old="", new=why.get("change", "")) | why
        return dict(tree=trees[k], genes=[], mutation=mutation, tried=tried, alike=len(some) - len(new), slow=0)  # fmt: skip

    def player(self, a: dict, b: dict, change: bool, now: dict, forecast: Forecast | None, taken: set) -> dict:  # fmt: skip
        """TRIES children of two trees, of which one is born. No two choose alike in all recorded positions, nor like anyone in `taken`, if that can be."""
        some: list[dict] = []
        fresh: list[dict] = []
        every: list[dict] = []
        seen, alike, slow = {*taken}, 0, 0
        weights = np.array([now[k] for k in grow.CHANGES])
        # Up to half of the first ones have a branch from the language model.
        ideas = self.ideas[: TRIES // 2]
        for _ in range(MORE if change or a is not b else 1):
            if not fresh:
                # The kind of change is drawn once and not for each try, as the forecast would favour cautious kinds and overrule the settings of the island.
                # Only a kind that gives nothing new makes room for another.
                kind = str(self.rng.choice(grow.CHANGES, p=weights / weights.sum()))
            made = [self.attempt(a, b, change, now, kind, ideas.pop(0) if ideas else None) for _ in range(TRIES)]  # fmt: skip
            fresh = []
            does = self.arena.chosen([x["tree"] for x in made])
            # Lists inside of lists can take more work than a choice is allowed.
            slow += does.count(None)
            every += (made := [x | dict(does=tuple(d)) for x, d in zip(made, does, strict=True) if d is not None])  # fmt: skip
            for x in made:
                if x["does"] in seen:
                    alike += 1
                else:
                    seen.add(x["does"])
                    fresh.append(x)
            some += fresh
            if len(some) >= TRIES:
                break
        some = (some or every)[:TRIES]
        n, marks = self.pick(forecast and forecast.players([x["does"] for x in some]), len(some))  # ty: ignore[invalid-argument-type]
        tried = [dict(taken=[g["fate"] == "taken" for g in x["genes"]], **{k: x["mutation"][k] for k in ("kind", "old", "new")}, **mark, took=k == n) for k, (x, mark) in enumerate(zip(some, marks, strict=True))]  # fmt: skip
        if some[n]["idea"]:
            self.ideas.remove(some[n]["idea"])
        taken.add(some[n]["does"])
        return some[n] | dict(tried=tried, alike=alike, slow=slow)

    def party(self, a: dict, b: dict, change: bool, near: list[dict], forecast: Forecast | None, pool: dict | None = None) -> dict:  # fmt: skip
        """The same for teams. Either parent can give most members, and from one to half of them come from the other. None is a copy of one in `near`, if that can be."""
        some: list[dict] = []
        kind = str(self.rng.choice([*KINDS], p=[*KINDS.values()]))
        for _ in range(PARTIES):
            first, second = (a, b) if self.rng.random() < 0.5 else (b, a)
            teams = first["teams"] if a is b else {g: self.team(g, first["teams"][g], second["teams"][g]) for g in self.games}  # fmt: skip
            mated, how, steps, now = teams, [], [], kind
            while change:
                g = self.grower.pick([*self.games])
                new, what, step = self.vary(g, teams[g], near, now, pool)
                teams, how, steps = teams | {g: new}, [*how, f"{g}: {what}"], [*steps, dict(game=g) | step]  # fmt: skip
                if self.rng.random() >= ONWARD:
                    break
                now = str(self.rng.choice([*KINDS], p=[*KINDS.values()]))
            some.append(dict(teams=teams, first=first["id"], second=second["id"], mated=mated, how=", ".join(how), changes=steps))  # fmt: skip
        there = [e["teams"] for e in near]
        some = [x for x in some if x["teams"] not in there] or some
        n, marks = self.pick(forecast and forecast.parties([x["teams"] for x in some]), len(some))  # ty: ignore[invalid-argument-type]  # fmt: skip
        tried = [dict(first=x["first"], how=x["how"], members={g: [m["species"] for m in team] for g, team in x["teams"].items()}, **mark, took=k == n) for k, (x, mark) in enumerate(zip(some, marks, strict=True))]  # fmt: skip
        return some[n] | dict(tried=tried)

    def team(self, game: str, a: list[dict], b: list[dict]) -> list[dict]:
        """`a` with one to half of its members replaced by some of `b`. Where both have the same Pokémon, the child has either, or a mixture."""
        u, rng = self.games[game], self.rng
        mine, theirs = {u.number(m): m for m in a}, {u.number(m): m for m in b}
        for n in mine.keys() & theirs.keys():
            if (m := mine[n]) != (other := theirs[n]):
                same = m["species"] == other["species"] and rng.random() < 0.5
                mine[n] = u.blend(rng, m, other) if same else (m, other)[rng.integers(2)]
        new = [n for n in theirs if n not in mine]
        count = min(len(new), int(rng.integers(1, len(a) // 2 + 1)))
        come = rng.permutation(new)[:count].tolist() if count else []
        # Whoever stays keeps its place, as the first one begins the battle.
        places = [*mine]
        for place, n in zip(rng.permutation(len(places))[:count], come, strict=True):
            places[place] = n
        return [mine.get(n) or theirs[n] for n in places]

    def vary(
        self, game: str, team: list[dict], near: list[dict], kind: str, pool: dict | None = None
    ) -> tuple[list[dict], str, dict]:
        """The team with one new Pokémon, one new part for a member, or another one that begins. Also what that was in words and as data.

        Parts can come from the teams of `near`, the entities of the island. A new Pokémon can come from those of `pool`, which has some for each game.
        """
        u, rng, out = self.games[game], self.rng, [*team]
        if kind == "begins" and len(out) > 1:
            place = int(rng.integers(1, len(out)))
            out[0], out[place] = out[place], out[0]
            return out, f"{out[0]['species']} begins", dict(kind="begins", places=[0, place])
        for _ in range(50):
            place = int(rng.integers(len(out)))
            if kind == "new Pokémon":
                old = (pool or {}).get(game)
                new = (
                    dict(old[rng.integers(len(old))])
                    if old and rng.random() < BORROW
                    else u.member(rng)
                )
                if u.number(new) not in [u.number(m) for i, m in enumerate(out) if i != place]:
                    out[place], was = new, out[place]
                    return out, f"new {new['species']}", dict(kind="new Pokémon", place=place, was=was, now=new)  # fmt: skip
            else:
                there = [(e["id"], m) for e in near for m in e["teams"][game]]
                new, part, source = u.vary(rng, out[place], [m for _, m in there])
                if part:
                    key, was = "moves" if part == "move" else part, out[place]
                    out[place] = new
                    of = None if source is None else dict(entity=there[source][0], species=there[source][1]["species"])  # fmt: skip
                    return out, f"{new['species']} new {part}", dict(kind="new part", place=place, part=part, was=was[key], now=new[key], copied_from=of)  # fmt: skip
        return out, "nothing", {}

    def happens(self, what: str, chance: float, coins: list[dict]) -> bool:
        """A coin, which goes to `coins` and which the alarms check afterwards."""
        self.meant[what, "tries"] += 1
        self.meant[what, "expected"] += chance
        came = bool(self.rng.random() < chance)
        coins.append(dict(what=what, chance=chance, came=came))
        return came

    def plan(self, everyone: list[dict], players: tuple, teamed: tuple, whole: int, now: dict, still: bool = False) -> dict:  # fmt: skip
        """The coins of a child, thrown before anything of it is made: who its parents are, and whether its player or its team changes.

        With `still` it has the player of its first parent as it is, and only its team can change. If then the pair stays together too, or the team has one parent, the team does change, or the child
        would be a copy: once 6% were.
        """
        coins: list[dict] = []
        pair = self.happens("pair stays together", now["pair"], coins)
        alone = pair or teamed[0] == teamed[1]
        change = self.happens("change", 1.0 if alone and still else now["change"], coins)
        inside = change and not still and self.happens("change in the player", now["player"], coins)
        if pair:
            players = teamed = (whole, whole)
        if still:
            players = (players[0], players[0])
        a, b, c, d = (everyone[i] for i in (*players, *teamed))
        return dict(coins=coins, pair=pair, inside=inside, outside=change and not inside, whole=whole, players=(a, b), teams=(c, d), ways=now)  # fmt: skip

    def child(self, everyone: list[dict], plan: dict, generation: int, near: list[dict], forecast: Forecast | None = None, taken: set | None = None, programs: list | None = None, pool: dict | None = None) -> dict:  # fmt: skip
        """What a new entity is made of. `birth` has all that happened, so that the child can be worked out again from its parents.

        `taken` has what those who are there already choose in the recorded positions. The child's choices are added. `programs` are the ones written for it, if players are code.
        """
        coins, now, inside, whole, pair = (plan[k] for k in ("coins", "ways", "inside", "whole", "pair"))  # fmt: skip
        (a, b), (c, d) = plan["players"], plan["teams"]
        players, teamed = ([e["id"] for e in x] for x in (plan["players"], plan["teams"]))
        taken = set() if taken is None else taken
        x = self.player(a, b, inside, now, forecast, taken) if programs is None else self.written(a, programs, forecast, taken)  # fmt: skip
        y = self.party(c, d, plan["outside"], near, forecast, pool)
        genes, mutation = x["genes"], x["mutation"]
        self.meant["pair stays together", "done"] += pair
        self.meant["change", "done"] += mutation["kind"] != "none" or any(
            "kind" in x for x in y["changes"]
        )
        if inside:
            self.meant["change in the player", "done"] += mutation["kind"] != "none"
        birth = dict(coins=coins, players_tried=x["tried"], players_alike=x["alike"], players_too_slow=x["slow"], **({k: grow.show(x[k]) for k in ("mated", "tidied")} if programs is None else {}),
                     teams_tried=y["tried"], team_first=y["first"], team_second=y["second"], teams_mated=y["mated"], team_changes=y["changes"])  # fmt: skip
        # Dummies are inherited like the genes beside them, and a new gene has a new dummy, so that both have had the same time to spread.
        dummies = {}
        for part, (p, q), new in (("player", (a, b), mutation["kind"] != "none"), ("team", (c, d), any("kind" in x for x in y["changes"]))):  # fmt: skip
            dummies[part] = [m if self.rng.random() < 0.5 else n for m, n in zip(p["dummies"][part], q["dummies"][part], strict=True)]  # fmt: skip
            if new:
                dummies[part][self.rng.integers(DUMMIES)] = f"{len(everyone)}.new"
        how = [f"player and team of #{whole}" if pair else f"player of #{a['id']} with {sum(g['fate'] == 'taken' for g in genes)} of {len(genes)} differences from #{b['id']}, team of #{y['first']} and #{y['second']}"]  # fmt: skip
        how += [f"{mutation['kind']} {mutation['old']} -> {mutation['new']}"] if inside else []
        if programs is not None:
            how = [f"player and team of #{whole}" if pair else f"player {'written from' if programs else 'of'} {' and '.join(f'#{i}' for i in dict.fromkeys(players))}, team of #{y['first']} and #{y['second']}", *([f"new: {mutation['new']}"] if mutation["new"] else [])]  # fmt: skip
        how += [y["how"]] if y["how"] else []
        return dict(tree=x["tree"], teams=y["teams"], generation=generation, parents=tuple(dict.fromkeys((*players, *teamed))), how="; ".join(how), player_parents=[*dict.fromkeys(players)], team_parents=[*dict.fromkeys(teamed)],
                    genes=genes, mutation=mutation, team_mutation=y["how"], dummies=dummies, ways=now, birth=birth)  # fmt: skip

    def chosen(self, plans: list[dict], worth: tuple[dict, dict], some: list[dict]) -> None:
        """Notes how much better the parents are than everybody in `some`."""
        for part, x in zip(self.lead, worth, strict=True):
            all_ = np.array([x[e["id"]] for e in some])
            self.lead[part] += [(x[e["id"]] - all_.mean()) / (all_.std() or 1) for p in plans for e in p[part]]  # fmt: skip

    def alarms(self) -> list[str]:
        """What happened much more or less often than it should. By luck alone there is one in some thousand runs."""
        out = []
        for what in dict.fromkeys(k for k, _ in self.meant):
            n, want, did = (self.meant[what, k] for k in ("tries", "expected", "done"))
            spread = (want * (1 - want / n)) ** 0.5 if n else 0
            if abs(did - want) > 4 * spread + 1:
                out.append(f"{what}: {did} of {n}, but {want:.0f} expected")
        for part, leads in self.lead.items():
            # Once programs were drawn nearly by lot for a whole run, and nothing told.
            if not self.luck and len(leads) >= 40 and np.mean(leads) < LEAD:
                out.append(f"{part}: parents are only {np.mean(leads):.2f} spreads better than all who could have been")  # fmt: skip
        return out
