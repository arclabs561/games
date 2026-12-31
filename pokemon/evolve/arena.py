"""Battles between entities: matches, knockouts, what they say about players and teams, and what a player would do in recorded positions."""

import functools
import gzip
import json
import math
import subprocess
import sys
import tarfile
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pokemon.evolve import battles, coevolve, grow
from pokemon.evolve.forecast import fit
from pokemon.evolve.record import Record, dump, dump_lines
from pokemon.evolve.universe import STATS, Universe

# Battles in a match: each seat, with own teams and with swapped ones. Health left settles a tie. With 12, strengths agree hardly better with separate battles
# (0.93 instead of 0.92 for players, 0.84 instead of 0.81 for teams), and three times as many entities do more against luck.
MATCH = 4
# With as many battles won as lost, a match is even if the health left differs by less than this share.
EVEN = 0.02
# A tournament battle stops after so many turns, and the health left decides. Random players often never attack: a third of their battles
# went on to turn 300, at 30 times the cost of a normal one, which takes about 10 turns.
TURNS = 80
# The number of the trained network that leads teams in sparring. It is far below those of human teams, and it is no entity: it has no program that could be shown a position.
OUTSIDE = -(10**6)
# So many of its battles are kept in full for the record of each generation.
LOGGED = 3
# One match in so many is replayed for the trace, and every final. Replays of all took a fifth of the time of a run and most of its files.
TRACED = 5
# The health left, from -1 to 1, as a win that can be a part of one, and how many tosses of a coin that is worth: it varies half as much as wins do,
# on nearly the same scale. A battle then tells 1.5 times as much of a player, and 3 times as much if those who are compared also have the same contests.
# In three pairs of runs of 14 generations it was better each time than counting wins, by 3 to 10% of the health in battles with human teams.
SOFT, TOSSES = 7, 2
# Battles with arbitrary choices before the beginning, which show what there is to see and what it tells.
LOOK = 240
# Battles between good teams with a good player, whose positions are recorded too. In those of arbitrary play alone, 74 of 516 programs that a model had written seemed to choose like
# a parent and were never tried, and 57 of these do choose otherwise here.
GOOD = 24
# Six Pokémon each that people played on the ladder with a high rating, from Metamon. Parts that a replay does not show are guessed. The source states no terms, so they are
# read from where they are and never copied here. `pokemon.online` fetches them.
HUMANS = Path.home() / "Data/Pokemon/Online/metamon-teams/hl_05_26/gen3ou.tar.gz"
# Teams in each half, one for battles while players evolve and one for exams, and how many Pokémon a team of one half may share with any of the other.
HALF, SHARE = 200, 3
# Each look at the teams that no choice was made by, with its reason.
LOOKS = Path.home() / "Data/Pokemon/runs/final-looks.jsonl"
# Members of each human team that evolved teams meet in that exam, the rest random. Against whole ones those of the first runs with six won 0 to 3%, which
# tells nothing apart, against random teams 98%, and with 3 kept 30 to 40%.
KNOWN = 3
# The simulator reads the text that they are written in.
READ = """const {Teams} = require(process.argv[1]); let s = "";
process.stdin.on("data", x => s += x).on("end", () => console.log(JSON.stringify(JSON.parse(s).map(x => Teams.import(x) || []))));"""


@dataclass
class Cups:
    """What some knockouts that were played at the same time came to, by the number of each entity."""

    # The mean of the rounds won: by its player with whatever team, and with its team by whatever player.
    player: dict
    team: dict
    # Log-odds of a win, from all battles.
    skill: dict
    power: dict
    # What each player did in the replayed battles.
    habits: dict
    # Who was left in each knockout, every match, and the rows for `strengths`.
    left: list[list[dict]]
    met: list[dict]
    rows: list[tuple]

    @property
    def fit(self) -> dict:
        return {i: (x + self.team[i]) / 2 for i, x in self.player.items()}

    def by_strength(self) -> "Cups":
        """With strengths in place of rounds, on the scale of rounds."""
        return replace(self, player=alike(self.skill, self.player), team=alike(self.power, self.team))  # fmt: skip


def tosses(battles) -> tuple[float, int]:
    """Won and played, for a row of `strengths`, of battles as (won, health left)."""
    return TOSSES * sum(1 / (1 + math.exp(-SOFT * left)) for _, left in battles), TOSSES * len(battles)  # fmt: skip


def strengths(rows: list[tuple], kin: tuple = ({}, {})) -> tuple[dict, dict]:
    """How good each player and each team is, from rows of (player, its team, rival, its team, battles won, battles).

    The log-odds of a win are player + team - rival - its team. Before any battle each is 0, give or take 1, so few battles move it little.
    With `kin`, the parents of each player and of each team, a child is expected to be like the mean of its parents instead, give or take 1.
    """
    ids = sorted({x for r in rows for x in r[:4]})
    at, n = {x: k for k, x in enumerate(ids)}, len(ids)
    places = np.array([(at[p], n + at[x], at[q], n + at[y]) for p, x, q, y, _, _ in rows])
    won, played = np.array([r[4:] for r in rows], float).T
    prior = np.zeros((2 * n, 2 * n))
    for k, of in enumerate(kin):
        off = np.eye(n)
        for x in ids:
            old = [at[p] for p in of.get(x, ()) if p in at]
            off[at[x], old] -= 1 / max(1, len(old))
        prior[k * n : (k + 1) * n, k * n : (k + 1) * n] = off.T @ off
    b, _ = fit(places, won, played, prior)
    return dict(zip(ids, b[:n].tolist(), strict=True)), dict(zip(ids, b[n:].tolist(), strict=True))


def apart(rows: list[tuple]) -> tuple[list[tuple], list[tuple]]:
    """The rows that tell how good players are, and those that tell how good teams are: all for both, unless some were played with human teams.

    Then those say it of players, and the others of teams. In a check with 16 programs, what a run said of a player from battles with human teams agreed with its
    strength in the exam at 0.55, from those with evolved teams at -0.04, and from both together at 0.26.
    """
    # The rows of `Arena.spar` have a team of the run first, so they are among the others.
    lent = [r for r in rows if r[1] < 0]
    return lent or rows, [r for r in rows if r[1] >= 0] or rows


def alike(some: dict, like: dict) -> dict:
    """The numbers of `some` for everyone in `like`, moved and stretched to the mean and spread of `like`."""
    x, y = np.array([some.get(i, 0.0) for i in like]), np.array([*like.values()])
    return dict(zip(like, (y.mean() + y.std() * (x - x.mean()) / (x.std() or 1)).tolist(), strict=True))  # fmt: skip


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


@functools.cache
def people(game: str) -> tuple[Universe, list[list[dict]]]:
    """All teams of the archive as the simulator reads them, always in the same order."""
    if not HUMANS.is_file():
        raise FileNotFoundError(f"This needs teams that people built, which are not in the repository: {HUMANS}")  # fmt: skip
    with tarfile.open(HUMANS) as tar:
        texts = sorted(tar.extractfile(m).read().decode() for m in tar if m.name.endswith("_team"))  # ty: ignore[missing-union-attribute]
    node = ["node", "-e", READ, str(battles.DEPS / "showdown/dist/sim")]
    found = json.loads(subprocess.run(node, input=json.dumps(texts), capture_output=True, text=True, check=True).stdout)  # fmt: skip
    return Universe(game, 6), found


def fitted(u: Universe, team: list[dict]) -> list[dict] | None:
    """The team with all parts that a set has here, or None if it is not legal."""
    team = [dict(name="", species=m["species"], moves=m["moves"], item=m.get("item") or "", ability=m.get("ability") or u.species[m["species"]]["abilities"][0],
                 nature=m.get("nature") or "Serious", evs={s: (m.get("evs") or {}).get(s, 0) for s in STATS}, ivs={s: (m.get("ivs") or {}).get(s, 31) for s in STATS},
                 gender=m.get("gender") or u.species[m["species"]]["genders"][0], level=u.level, shiny=False) for m in team]  # fmt: skip
    return team if len({u.number(m) for m in team}) == 6 and not any(u.faults(m) for m in team) else None  # fmt: skip


def human_teams(half: str, game: str = "emerald", rules: str | None = None) -> list[list[dict]]:
    """The human teams for "training" or for the "exam". All are legal here: six different Pokémon, at this level and without the banned ones.

    What evolves plays with the first. The second is for choices that people make about the loop, so what is chosen by it has to be confirmed with `final_teams`.

    With `rules`, as for `Universe`, those of the same half that these rules allow, so that no team changes over to the other half."""
    if rules:
        u = Universe(game, 6, rules)
        some = [[m | dict(level=u.level) for m in t] for t in human_teams(half, game)]
        return [t for t in some if not u.referee.ask(job="legal", rules=rules, team=t)]
    u, found = people(game)
    halves: dict = dict(training=[], exam=[])
    kinds: dict = {k: [] for k in halves}
    for n in np.random.default_rng(6).permutation(len(found)):
        kind = {m["species"] for m in found[n]}
        if len(kind) != 6 or not kind <= u.species.keys() or any(kind == x for some in kinds.values() for x in some):  # fmt: skip
            continue
        to = min(halves, key=lambda k: len(halves[k]))
        if len(halves[to]) == HALF:
            break
        other = kinds["exam" if to == "training" else "training"]
        if any(len(kind & x) > SHARE for x in other):
            continue
        if team := fitted(u, found[n]):
            halves[to].append(team)
            kinds[to].append(kind)
    return halves[half]


def final_teams(why: str) -> list[list[dict]]:
    """Human teams that are in neither half and like none of them, under Showdown's rules. They tell how good something is once all choices about it are made.

    Whoever looks twice and changes something in between has made them one more half to choose by. So each look is written to `LOOKS` with its reason, to be told beside the result."""
    if len(why.split()) < 3:
        raise ValueError("Say what these teams are to confirm, and by which rule")
    u, found = people("emerald")
    showdown = Universe("emerald", 6, "gen3ou")
    used = [{m["species"] for m in t} for half in ("training", "exam") for t in human_teams(half)]
    out, kinds = [], []
    for n in np.random.default_rng(20261229).permutation(len(found)):
        kind = {m["species"] for m in found[n]}
        if len(kind) != 6 or not kind <= u.species.keys() or any(len(kind & x) > SHARE for x in used) or any(len(kind & x) > SHARE + 1 for x in kinds):  # fmt: skip
            continue
        team = [m | dict(level=showdown.level) for m in fitted(u, found[n]) or []]
        if team and not showdown.referee.ask(job="legal", rules="gen3ou", team=team):
            out.append(team)
            kinds.append(kind)
    LOOKS.parent.mkdir(parents=True, exist_ok=True)
    with LOOKS.open("a") as f:
        f.write(json.dumps(dict(when=time.strftime("%Y-%m-%d %H:%M"), why=why, teams=len(out))) + "\n")  # fmt: skip
    return out


class Arena:
    def __init__(self, out: Path, workers: int, rng, games: dict[str, Universe], record: Record, traced: int = TRACED):  # fmt: skip
        self.out, self.rng, self.games, self.record, self.traced = out, rng, games, record, traced
        self.workers = battles.Workers(out, workers)
        # Some whole battles with arbitrary choices, in which players are asked what they would do.
        self.positions = out / "positions.json"
        # The errors that programs broke with in battles, by their source, as many can have the same.
        self.broke: dict[str, Counter] = {}

    def file(self, e: dict) -> Path:
        return self.record.program(e)

    def seeds(self, count: int, rng=None, first: int = 0, game: str | None = None) -> list:
        rng, games = rng or self.rng, [game] if game else [*self.games]
        return [
            (games[(first + k) % len(games)], rng.integers(0, 65536, 4).tolist())
            for k in range(count)
        ]

    def mixed(self, e: dict) -> dict:
        """The same with the moves in another order, for battles in which that must not differ between those who are compared."""
        return e | dict(teams={g: self.shuffled(t) for g, t in e["teams"].items()})

    def ask(self, asked: list[dict], limit: float = 60) -> list[dict]:
        """The replies of the workers. A program stops itself after too much work, so a worker that is late says something about this computer, and not about the
        player. It gets one more try with four times as long."""
        replies = self.workers.ask(asked, limit)
        late = [k for k, r in enumerate(replies) if str(r.get("error", "")).startswith("Worker stopped")]  # fmt: skip
        for k, r in zip(late, self.workers.ask([asked[k] for k in late], 4 * limit) if late else (), strict=True):  # fmt: skip
            replies[k] = r
        return replies

    def told(self, asked: list[dict]) -> list:
        """The same for questions that no player can break."""
        replies = self.ask(asked)
        if wrong := [r["error"] for r in replies if "ok" not in r]:
            raise RuntimeError(f"{asked[0]['job']} failed: {wrong[0]}")
        return [r["ok"] for r in replies]

    def look(self, teams: tuple = ()) -> grow.Facts:
        """What there is to see, from battles of random teams between players that choose without looking. With `teams`, positions of good play with them are recorded as well."""
        walker = self.out / "walker.js"
        walker.write_text("module.exports = { act: (s, notes) => { notes.n = (notes.n || 0) + 7; return (s.turn * 5 + notes.n) % s.actions.length; } };\n")  # fmt: skip
        asked = []
        for game, seed in self.seeds(LOOK):
            team, rival = (self.games[game].team(self.rng) for _ in range(2))
            asked.append(dict(job="states", rules=self.games[game].rules, turns=30, picks=True, player=str(walker), against=str(walker), games=[dict(team=team, rival=rival, seed=seed)]))  # fmt: skip
        met = [battle for some in self.told(asked) for battle in some]
        told = grow.told(met)
        for s in (s for battle in met for s in battle):
            del s["picked"]
        found = grow.Facts([s for battle in met for s in battle], told)
        kept = met[::16] + (self.good(teams) if teams else [])
        dump_lines(self.positions, kept)
        self.forced = np.array([bool(s["forced"]) for battle in kept for s in battle])
        told = sorted(found.known.items(), key=lambda x: (-x[1].get("bits", 0), x[0]))
        dump(self.out / "facts.json", {f"{v}.{k}": {n: round(y, 4) if isinstance(y, float) else y for n, y in x.items()} for (v, k), x in told})  # fmt: skip
        return found

    def good(self, teams: tuple) -> list[list[dict]]:
        """The positions of battles between these teams, with a good player on both sides."""
        player, asked = str(battles.HERE / "general/race.js"), []
        for game, seed in self.seeds(GOOD):
            team, rival = (self.mixed(teams[k])["teams"][game] for k in self.rng.choice(len(teams), 2, replace=False))  # fmt: skip
            asked.append(dict(job="states", rules=self.games[game].rules, turns=60, picks=True, player=player, against=player, games=[dict(team=team, rival=rival, seed=seed)]))  # fmt: skip
        met = [battle for some in self.told(asked) for battle in some]
        return [[{k: v for k, v in s.items() if k != "picked"} for s in battle] for battle in met]

    def fault(self, file: Path) -> str | None:
        """What goes wrong when this program chooses in the recorded positions, if anything does."""
        (reply,) = self.ask([dict(job="choices", states=str(self.positions), players=[str(file)])])  # fmt: skip
        if "ok" not in reply:
            return reply["error"]
        return reply["ok"][0] if isinstance(reply["ok"][0], str) else None

    def choices(self, files: list[Path], **how) -> list[list | None]:
        """What each program would choose in the recorded positions, or with `rated=True` how it rates the actions. None for one that needs too much work."""
        parts = [files[k : k + 10] for k in range(0, len(files), 10)]
        asked = [dict(how, job="choices", states=str(self.positions), players=[*map(str, x)]) for x in parts]  # fmt: skip
        found = [x for some in self.told(asked) for x in some]
        found = [None if x == "Too much work for one choice" else x for x in found]
        if faults := [f"{file}: {x}" for file, x in zip(files, found, strict=True) if isinstance(x, str)]:  # fmt: skip
            raise RuntimeError("; ".join(faults))
        return found

    def chosen(self, trees: list[list], **how) -> list[list | None]:
        """The same for trees that nobody has yet."""
        files = [self.out / f"try{k}.js" for k in range(len(trees))]
        for file, x in zip(files, trees, strict=True):
            file.write_text(grow.program(x))
        try:
            return self.choices(files, **how)
        finally:
            for file in files:
                file.unlink()

    def play(
        self, matches: list, limit: float = 120, turns: int = TURNS, shuffle: bool = True, when: int | str | None = None, who: list[tuple] | None = None
    ) -> tuple[list[np.ndarray], dict]:  # fmt: skip
        """Plays (player, its teams, rival, its teams, [(game, seed), ...]). Rows of (won, health left) per battle, and a lost battle for a fault.

        Also the first battle of each match, as a question that replays it. With `when`, all battles are kept in that way, and `who` tells for each match which entities had
        the player and the team on either side.
        """
        asked, where = [], []
        for n, (a, x, b, y, some) in enumerate(matches):
            for game in dict.fromkeys(g for g, _ in some):
                team, rival = (z[game] if isinstance(z[game][0], list) else [z[game]] for z in (x, y))  # fmt: skip
                seeds = [s for g, s in some if g == game]
                mix = self.shuffled if shuffle else list
                rows = [dict(team=mix(team[k % len(team)]), rival=mix(rival[k % len(rival)]), seed=s) for k, s in enumerate(seeds)]  # fmt: skip
                asked.append(dict(job="match", rules=self.games[game].rules, turns=turns, player=str(a), against=str(b), games=rows))  # fmt: skip
                where.append(n)
        samples = {
            n: dict(q, job="trace", games=q["games"][:1])
            for n, q in reversed([*zip(where, asked, strict=True)])
        }
        replies = self.ask(asked, limit)
        # The answer to a request with a battle that broke tells nothing of the others, so these are played again, each alone.
        apart = {k: [q | dict(games=[g]) for g in q["games"]] for k, (q, r) in enumerate(zip(asked, replies, strict=True)) if "fault" in r and len(q["games"]) > 1}  # fmt: skip
        again = iter(self.ask([q for some in apart.values() for q in some], limit) if apart else ())  # fmt: skip
        out: list = [[] for _ in matches]
        for k, (n, q, r) in enumerate(zip(where, asked, replies, strict=True)):
            for one in [next(again) for _ in apart[k]] if k in apart else [r]:
                out[n] += self.results(q, one)
        if when is not None:
            assert who is not None
            done, rows = [0] * len(matches), []
            for n, q in zip(where, asked, strict=True):
                first, done[n] = done[n], done[n] + len(q["games"])
                rows.append(dict(who=who[n], got=out[n][first : done[n]], asked=q))
            self.record.played(when, rows)
        return [np.array(x, float) for x in out], samples

    def results(self, q: dict, r: dict) -> list[tuple]:
        """What battles that were asked for in `q` came to. Whoever breaks a rule loses, which a mutation can do in rare positions only, that no check at birth sees."""
        if "ok" in r:
            return [(g[0], g[3]) for g in r["ok"]]
        if r.get("fault") == 1 and q["against"] in coevolve.ANCHORS:
            raise RuntimeError(f"{q['against']} failed: {r['error']}")
        if "fault" not in r or r["error"].startswith(("EPERM", "ENOENT", "EACCES")):
            raise RuntimeError(f"No player is to blame, so this is no lost battle: {r['error']} ({q['player']} against {q['against']})")  # fmt: skip
        file = q["against"] if r["fault"] == 1 else q["player"]
        self.broke.setdefault(Path(file).read_text().strip(), Counter())[r["error"]] += 1
        self.record.tell(f"A battle was lost as a program broke: {Path(file).parent.name}/{Path(file).name}, {r['error']}")  # fmt: skip
        return [(1, 1) if r["fault"] == 1 else (0, -1)]

    def shuffled(self, team: list[dict], rng=None) -> list[dict]:
        """The order of moves means nothing in the game, but a program that rates two alike takes the first."""
        rng = rng or self.rng
        return [m | dict(moves=rng.permutation(m["moves"]).tolist()) for m in team]

    def cups(
        self, live: list[dict], count: int, when: int | str, name: str = "", until: int = 1, guests: tuple = (), duels: bool = False, game: str | None = None, lent: tuple = (), rounds: bool = False,
    ) -> Cups:  # fmt: skip
        """`count` knockouts that are played at the same time, until so many are left. With an odd number one has a bye, which is no win.

        With `rounds`, everyone plays one match in each and nobody is out, and each time the teams are dealt out anew at random. In a knockout half of all play only once.
        With `duels`, each plays one of the `guests` instead, `count` times. With `game`, only that one is played. In half of the knockouts
        everyone plays with one of the teams that are `lent`, if there are any: they belong to nobody. Then these rounds count for players, and the others for teams. `when` and `name` are for the record.
        """
        won = Counter({e["id"]: 0 for e in live})
        fields = [[live[i] for i in self.rng.permutation(len(live))] for _ in range(count)]
        # The entity whose team each one plays with in each knockout.
        hosts = live
        if duels:
            hosts = [e for e in live if not any(e is x for x in guests)]
            fields = [[x for e in hosts for x in (e, guests[self.rng.integers(len(guests))])] for _ in range(count)]  # fmt: skip
        others = count // 2 if lent else 0
        dealt = count - others if rounds else (count - others) // 2 if until == 1 else 0
        until = (len(fields[0]) + 1) // 2 if duels or rounds else until
        home = {e["id"]: e for e in live}
        # In duels guests keep their own teams, or a team lent to them would count once for each of their duels, and one lent by them not at all.
        owner = [home] * (count - others - dealt) + [home | x for x in deal(self.rng, hosts, dealt + 1)[1:]]  # fmt: skip
        for _ in range(others):
            drawn = self.rng.choice(len(lent), len(live), replace=len(lent) < len(live))
            owner.append({e["id"]: lent[k] for e, k in zip(live, drawn, strict=True)})
        carried = Counter({e["id"]: 0 for e in live})
        level, met, habits = 0, [], {}
        while len(fields[0]) > until:
            pairs = [(f[k], f[k + 1]) for f in fields for k in range(0, len(f) - 1, 2)]
            matches, who = [], []
            for n, (a, b) in enumerate(pairs):
                cup, place = divmod(n, len(pairs) // count)
                own = owner[cup]
                # Both seats play, as the first seat can matter, each with its own team and with the other's.
                for p, q in ((a, b), (b, a)):
                    for x, y in ((p, q), (q, p)):
                        matches.append((self.file(p), own[x["id"]]["teams"], self.file(q), own[y["id"]]["teams"], self.seeds(MATCH // 4, first=place + cup, game=game)))  # fmt: skip
                        who.append((p["id"], own[x["id"]]["id"], q["id"], own[y["id"]]["id"]))
            played, samples = self.play(matches, when=when, who=who)
            rows = [x.mean(0) for x in played]
            shown = []
            winners = []
            for n, (a, b) in enumerate(pairs):
                # Share won and health left: A against B with own teams, with swapped teams, then from the other seat.
                own, lent_, own2, lent2 = rows[4 * n : 4 * n + 4]
                flip = np.array([1, 0])
                mine, swapped = (own + flip - own2) / 2, (lent_ + flip - lent2) / 2
                # When neither gets anywhere, a coin decides who goes on, and nobody has won a round.
                even = bool(mine[0] == 0.5 and abs(mine[1]) < EVEN)
                winners.append(
                    a if (self.rng.random() < 0.5 if even else tuple(mine) > (0.5, 0)) else b
                )
                cup = n // (len(pairs) // count)
                won[winners[-1]["id"]] += not even and (not others or cup >= count - others)
                carried[owner[cup][winners[-1]["id"]]["id"]] += not even
                first, last = (a, b) if winners[-1] is a else (b, a)
                share = mine[0] if first is a else 1 - mine[0]
                left = mine[1] if first is a else -mine[1]
                swapped_ = swapped if first is a else 1 - swapped
                met.append(dict(where=name.rstrip("-"), cup=cup, round=level, a=a["id"], b=b["id"], winner=first["id"], even=even, own=round(float(mine[0]), 3), health=round(float(mine[1]), 3), swapped=round(float(swapped[0]), 3),
                                # Per block of battles: whose team each side had, and won and health left for the first side.
                                blocks=[dict(first=p["id"], first_team=owner[cup][x["id"]]["id"], second=q["id"], second_team=owner[cup][y["id"]]["id"], battles=played[4 * n + k].round(3).tolist()) for k, (p, x, q, y) in enumerate(((a, a, b, b), (a, b, b, a), (b, b, a, a), (b, a, a, b)))],
                                turns=None, battle=None))  # fmt: skip
                if (len(met) - 1) % self.traced == 0 or (len(fields[0]) == 2 and not duels):
                    met[-1]["battle"] = (
                        f"battles/{name}cup{cup}-round{level}-{a['id']}v{b['id']}.json"
                    )
                    shown.append((met[-1], samples[4 * n]))
                # All others are in `matches.jsonl`.
                if len(fields[0]) == 2 and not duels:
                    self.record.tell(f"- Final of knockout {cup}: #{first['id']} {'and' if even else 'beat'} #{last['id']}{', a draw' if even else ''}. #{first['id']} won {100 * share:.0f}% of battles with own teams, with {abs(100 * left):.0f}% of health {'more' if left >= 0 else 'less'}, and {100 * swapped_[0]:.0f}% with the teams swapped.")  # fmt: skip
            self.replay(shown, when, habits)
            level += 1
            step = len(pairs) // count
            # Whoever had the bye plays first in the next round.
            fields = [f[2 * step :] + winners[c * step : (c + 1) * step] for c, f in enumerate(fields)]  # fmt: skip
        self.record.matches(when, met)
        blocks = [x for m in met for x in m["blocks"]]
        rows = [(x["first"], x["first_team"], x["second"], x["second_team"], *tosses(x["battles"])) for x in blocks]  # fmt: skip
        player, team = ({e["id"]: x[e["id"]] / n for e in live} for x, n in ((won, others or count), (carried, count - others)))  # fmt: skip
        skill, power = (strengths(some)[k] for k, some in enumerate(apart(rows)))
        return Cups(player, team, skill, power, habits, fields, met, rows)

    def trial(self, some: list[dict], guests: list[dict], lent: tuple, count: int, when: int | str, name: str) -> list[tuple]:  # fmt: skip
        """Rows for how good each player is, from `count` contests that are the same for all: against the guests in turn, with the same two human teams and the same luck.

        Each contest is four battles, as each side has each team and each seat. Nobody plays itself."""
        contests = []
        for k in range(count):
            x, y = (self.mixed(lent[i]) for i in self.rng.choice(len(lent), 2, replace=False))
            contests.append((k, guests[k % len(guests)], x, y, [self.seeds(1) for _ in range(4)]))
        pairs = [(e, *c) for c in contests for e in some if e is not c[1]]
        blocks = [[(a, x, b, y), (a, y, b, x), (b, x, a, y), (b, y, a, x)] for a, _, b, x, y, _ in pairs]  # fmt: skip
        who = [(p["id"], x["id"], q["id"], y["id"]) for four in blocks for p, x, q, y in four]
        played, samples = self.play([(self.file(p), x["teams"], self.file(q), y["teams"], seed) for four, (*_, seeds) in zip(blocks, pairs, strict=True) for (p, x, q, y), seed in zip(four, seeds, strict=True)], shuffle=False, when=when, who=who)  # fmt: skip
        met, shown = [], []
        for n, ((a, k, b, *_), four) in enumerate(zip(pairs, blocks, strict=True)):
            some_ = [x.round(3).tolist() for x in played[4 * n : 4 * n + 4]]
            share, left = np.mean([y if p is a else [1 - y[0], -y[1]] for (p, *_), (y,) in zip(four, some_, strict=True)], 0)  # fmt: skip
            met.append(dict(where=name, cup=k, round=0, a=a["id"], b=b["id"], winner=(a if share >= 0.5 else b)["id"], even=bool(share == 0.5), own=None, health=round(float(left), 3), swapped=round(float(share), 3),
                            blocks=[dict(first=p["id"], first_team=x["id"], second=q["id"], second_team=y["id"], battles=z) for (p, x, q, y), z in zip(four, some_, strict=True)], turns=None, battle=None))  # fmt: skip
            if n % TRACED == 0:
                met[-1]["battle"] = f"battles/{name}-{n}-{a['id']}v{b['id']}.json"
                shown.append((met[-1], samples[4 * n]))
        self.replay(shown, when, {})
        self.record.matches(when, met)
        return [(x["first"], x["first_team"], x["second"], x["second_team"], *tosses(x["battles"])) for m in met for x in m["blocks"]]  # fmt: skip

    def spar(self, live: list[dict], leaders: list[dict], lent: tuple, count: int, when: int | str, coach=None, led: int = 0) -> tuple[list[tuple], dict[int, list]]:  # fmt: skip
        """How good each team is: one of `leaders` in turn leads it, and the same player a team that people built, `count` times. Rows as for `strengths`, and per entity who led it,
        whom it met, won and health left. With `coach`, a trained network leads both teams in the last `led` of these battles.

        All meet the same teams with the same luck, so that no one has it easier, and count by the health left. That told as much of a team with 8 battles as wins against
        teams of its own did with 16."""
        led = led if coach else 0
        foes = [self.mixed(lent[k]) for k in self.rng.choice(len(lent), count, replace=len(lent) < count)]  # fmt: skip
        seeds, parts = (
            self.seeds(count),
            [range(n, count - led, len(leaders)) for n in range(len(leaders))],
        )
        jobs = [(e, p, some) for e in map(self.mixed, live) for p, some in zip(leaders, parts, strict=True) if some]  # fmt: skip
        who = [(p["id"], e["id"], p["id"], [foes[k]["id"] for k in some]) for e, p, some in jobs]
        played, samples = self.play([(self.file(p), {g: [t] * len(some) for g, t in e["teams"].items()}, self.file(p), {g: [foes[k]["teams"][g] for k in some] for g in e["teams"]}, [seeds[k] for k in some]) for e, p, some in jobs], shuffle=False, when=when, who=who)  # fmt: skip
        rows, met = [], {e["id"]: [] for e in live}
        for (e, p, some), results in zip(jobs, played, strict=True):
            for k, (won, left) in zip(some, results.tolist(), strict=True):
                rows.append((p["id"], e["id"], p["id"], foes[k]["id"], *tosses([(won, left)])))
                met[e["id"]].append((p["id"], foes[k]["id"], won, round(left, 3)))
        # One more than a multiple of the leaders, so that each of them is seen.
        shown = range(0, len(jobs), TRACED * len(leaders) + 1)
        self.replay([(dict(a=e["id"], b=foes[some[0]]["id"], battle=f"battles/sparring-{e['id']}v{-foes[some[0]]['id']}-led-by-{p['id']}.json"), samples[n]) for n in shown for e, p, some in [jobs[n]]], when, {})  # fmt: skip
        if led:
            rows += self.coached(live, foes[-led:], seeds[-led:], coach, when, met)
        return rows, met

    def coached(self, live: list[dict], foes: list[dict], seeds: list, coach, when: int | str, met: dict) -> list[tuple]:  # fmt: skip
        """The battles of `spar` that a trained network leads on both sides. They are added to `met`."""
        ((game, u),) = self.games.items()
        luck = self.rng.integers(2**32, size=(len(foes), 2)).tolist()
        jobs = [(e, k) for k in range(len(foes)) for e in map(self.mixed, live)]
        games = [dict(team=e["teams"][game], rival=foes[k]["teams"][game], seed=seeds[k][1], luck=luck[k]) for e, k in jobs]  # fmt: skip
        ends, logs = coach.play(u.rules, games, TURNS, LOGGED)
        rows, kept = [], []
        for (e, k), g, (won, _, slips, left) in zip(jobs, games, ends, strict=True):
            foe = foes[k]["id"]
            rows.append((OUTSIDE, e["id"], OUTSIDE, foe, *tosses([(won, left)])))
            met[e["id"]].append((OUTSIDE, foe, won, round(left, 3)))
            kept.append(dict(who=(OUTSIDE, e["id"], OUTSIDE, foe), got=[(won, left)], refused=slips, asked=dict(job="crowd", rules=u.rules, turns=TURNS, player=coach.name, against=coach.name, games=[g])))  # fmt: skip
        self.record.played(when, kept)
        for (e, k), log in zip(jobs, logs, strict=False):
            foe = -foes[k]["id"]
            self.record.battle(when, f"battles/sparring-{e['id']}v{foe}-led-by-coach.json", dict(a=e["id"], b=-foe, led=coach.name), log)  # fmt: skip
        return rows

    def finals(self, live: list[dict], leader: dict, lent: tuple, count: int) -> dict[int, float]:
        """In percent, how many of its battles each team wins against up to `count` of the teams that people built, from both sides and led by `leader` like them. A draw is half
        a win. All meet the same teams with the same luck."""
        foes = [self.mixed(lent[k])["teams"] for k in self.rng.permutation(len(lent))[:count]]
        them, seeds, by = {g: [t[g] for t in foes] for g in self.games}, self.seeds(len(foes)), self.file(leader)  # fmt: skip
        both = [(by, x, by, y, seeds) for e in live for x, y in ((e["teams"], them), (them, e["teams"]))]  # fmt: skip
        won = [float(x[:, 0].mean()) for x in self.play(both, turns=300, shuffle=False)[0]]
        return {e["id"]: round(50 * (won[2 * k] + 1 - won[2 * k + 1]), 1) for k, e in enumerate(live)}  # fmt: skip

    def replay(self, some: list[tuple], when: int | str, habits: dict) -> None:
        """The first battle of each of these matches once more, this time writing down what each side could do, how it rated that, and what happened."""
        for (m, q), r in zip(some, self.ask([q for _, q in some], 600), strict=True):
            got = r["ok"][0] if "ok" in r else dict(error=r["error"], turns=[], habits=[{}, {}])
            m["turns"] = got.get("length")
            turns, did = got.pop("turns"), got.pop("habits")
            (game,) = q["games"]
            self.record.battle(when, m["battle"], dict(a=m["a"], b=m["b"], rules=q["rules"], seed=game["seed"], teams=dict(a=game["team"], b=game["rival"])) | got | dict(habits=dict(zip("ab", did, strict=True))), turns)  # fmt: skip
            for i, h in zip((m["a"], m["b"]), did, strict=True):
                now = habits.setdefault(i, {})
                now.update({k: now.get(k, 0) + v for k, v in h.items()})

    def exam(self, some: list[dict], rival: str, count: int = 240) -> list[dict]:
        """Wins in percent against `rival`, in the same battles for all: the player with random teams, the team with `rival` playing it, and both together.

        Each two random teams meet twice, changed over, so that a player against itself gets half.
        """
        rng = np.random.default_rng(4242)
        seeds = self.seeds(count, rng)
        drawn = {g: [[u.team(rng) for _ in range(2)] for _ in range((count + 1) // 2)] for g, u in self.games.items()}  # fmt: skip
        mine, foes = ({g: [x[(side + k) % 2] for x in pairs for k in range(2)] for g, pairs in drawn.items()} for side in range(2))  # fmt: skip
        parts = [seeds[k : k + 60] for k in range(0, count, 60)]
        cut = lambda t, k: {g: x[60 * k : 60 * k + 60] for g, x in t.items()}  # noqa: E731

        # Orders of moves are drawn from the same numbers for all.
        def fixed(e):
            order = np.random.default_rng(2424)
            return {g: [self.shuffled(x, order) for _ in range(60)] for g, x in e["teams"].items()}

        kinds = {"player": lambda e, k: (self.file(e), cut(mine, k)), "team": lambda e, _: (rival, fixed(e)), "both": lambda e, _: (self.file(e), fixed(e))}  # fmt: skip
        asked = [(*kind(e, k), rival, cut(foes, k), part) for e in some for kind in kinds.values() for k, part in enumerate(parts)]  # fmt: skip
        got = np.array([x[:, 0].mean() for x in self.play(asked, turns=300, shuffle=False)[0]]).reshape(len(some), len(kinds), -1).mean(2)  # fmt: skip
        return [dict(zip(kinds, (100 * row).round(1).tolist(), strict=True)) for row in got]

    def against_humans(self, teams: list[list[dict]], count: int, player: Path | None = None, game: str = "emerald") -> list[float]:  # fmt: skip
        """The share of battles that each team wins against whole teams that people built and nobody here ever meets, the same player on both sides: a strong one from outside of the run, or `player`.

        Only every second team of the exam is used, so that the others are new at the end."""
        rng, player = np.random.default_rng(4343), player or battles.HERE / "general/race.js"
        some, seeds = (
            human_teams("exam", game, self.games[game].book)[::2],
            self.seeds(count, rng, game=game),
        )
        foes = {game: [some[k] for k in rng.choice(len(some), count, replace=False)]}
        won, _ = self.play([(player, {game: [t] * count}, player, foes, seeds) for t in teams], turns=300, shuffle=False)  # fmt: skip
        return [float(x[:, 0].mean()) for x in won]

    def exam_humans(
        self, some: list[dict], rival: str, count: int = 240, game: str = "emerald"
    ) -> list[dict]:
        """`exam` against teams that people built.

        `player` has a human team against `rival` with a human team. `team` is the entity's own team led by `rival`, and `both` is entity's player and team, each
        against the same human teams led by `rival`, of which only `KNOWN` members are left.
        """
        rng = np.random.default_rng(4242)
        u = self.games[game]
        teams, seeds = (
            human_teams("exam", game, self.games[game].book),
            self.seeds(count, rng, game=game),
        )
        # Two contests for each draw, with the teams changed over, so that a player against itself gets half.
        drawn = [rng.choice(len(teams), 2, replace=False) for _ in range((count + 1) // 2)]
        pairs = [p for x in drawn for p in (x, x[::-1])][:count]
        mine, foes = ([self.shuffled(teams[p[side]], rng) for p in pairs] for side in (0, 1))
        parts = [slice(k, k + 60) for k in range(0, count, 60)]

        def half(team):
            new = list(team)
            places = rng.choice(len(new), len(new) - KNOWN, replace=False)
            for i in places:
                new[i] = None
            for i in places:
                while new[i] is None:
                    m = u.member(rng)
                    if u.number(m) not in [u.number(x) for x in new if x]:
                        new[i] = m
            return new

        halves = [half(x) for x in foes]

        def own(e):
            # The order of moves is drawn here, the same for all, and not anew for each match as in `play`.
            order = np.random.default_rng(2424)
            return [self.shuffled(e["teams"][game], order) for _ in range(count)]

        kinds = {"player": lambda e, _: (self.file(e), mine, foes), "team": lambda _, t: (rival, t, halves), "both": lambda e, t: (self.file(e), t, halves)}  # fmt: skip
        asked = [(who, {game: had[part]}, rival, {game: met[part]}, seeds[part]) for e, t in ((e, own(e)) for e in some) for kind in kinds.values() for who, had, met in [kind(e, t)] for part in parts]  # fmt: skip
        got = np.array([x[:, 0].mean() * len(x) for x in self.play(asked, turns=300, shuffle=False)[0]]).reshape(len(some), len(kinds), -1).sum(2) / count  # fmt: skip
        return [dict(zip(kinds, (100 * row).round(1).tolist(), strict=True)) for row in got]


def examine(run: Path, ids: list[int], count: int = 240, workers: int = 4) -> dict:
    """The hard exam for some entities of a finished run of teams of six, which is only read."""
    some = [json.loads((run / f"entities/{i}/entity.json").read_text()) for i in ids]
    record = SimpleNamespace(program=lambda e: run / f"entities/{e['id']}/player.js")
    rules = json.loads((run / "run.json").read_text()).get("rules")
    arena = Arena(run, workers, None, {"emerald": Universe("emerald", 6, rules)}, record)  # ty: ignore[invalid-argument-type]
    rivals = (("plain", "estimate"), ("strong", str(battles.HERE / "general/race.js")))
    return {n: dict(zip(ids, arena.exam_humans(some, r, count), strict=True)) for n, r in rivals}


def again(run: Path, when: int | str, line: int, battle: int = 0) -> dict:
    """One battle of a run once more, from its line in `played.jsonl.gz`: all that each side could do, how it rated that, and what happened."""
    with gzip.open(run / f"generations/{when}/played.jsonl.gz", "rt") as f:
        q = json.loads(next(x for k, x in enumerate(f) if k == line))["asked"]
    q |= {k: str(run / q[k]) for k in ("player", "against") if (run / q[k]).exists()}
    ask = q | dict(job="trace", games=q["games"][battle : battle + 1])
    (reply,) = battles.Workers(run, 1).ask([ask])
    return reply["ok"][0]


if __name__ == "__main__":
    # python -m pokemon.evolve.arena RUN ENTITY..., or replay RUN GENERATION LINE [BATTLE] for one battle turn by turn
    if sys.argv[1] == "replay":
        print(json.dumps(again(Path(sys.argv[2]).resolve(), sys.argv[3], *map(int, sys.argv[4:]))))
        sys.exit()
    print(json.dumps(examine(Path(sys.argv[1]).resolve(), [int(x) for x in sys.argv[2:]])))
