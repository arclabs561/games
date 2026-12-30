"""A language model writes players as whole programs: the first ones from nothing, and children from the code of their parents and a battle that was lost.

It is the mating and the mutation of players that are code, in place of those of trees in `birth.py`. Who breeds, which child is born and who lives on are decided by battles,
as for all players. Every question and answer is in the trace.
"""

import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Condition, Lock

import numpy as np

from pokemon.evolve import battles, blame, check_general, desk, fields, grow, talk
from pokemon.evolve.arena import TURNS, Arena, human_teams

# Questions asked at the same time, the longest program in lines, and how often a program that cannot be used goes back with its fault. It goes back in the same conversation,
# which only ever grows at its end, so the model sees all that failed before, and what it has read already costs a tenth.
AT_ONCE, LONGEST, AGAIN = 6, 400, 3
# Lines that a child may have more than the longer of its parents. Without such a limit programs, and with them the questions, doubled in five generations. It makes children neither better nor worse.
ROOM = 10
NEW = "Write a JavaScript program that plays Pokémon battles, as strong as you can make it."
CHANGE = "Improve a JavaScript program that plays Pokémon battles, so that it wins more of them against strong opponents. Make one change to how it chooses, small or large, and leave the rest as it is."  # fmt: skip
MATE = "Two JavaScript programs that play Pokémon battles have a child. Write it: one program that joins what each of them does better. Where they decide the same thing in different ways, choose one or find a better one. Do not simply paste both together."  # fmt: skip
BOTH = MATE + " Then make one change of your own that should win it more battles."
WHOLE = "The whole program in one ```js block"
# A child comes with its reasons, so that they can be read later and the next one can be told which expectations were wrong. They never count for who lives.
# One mistake says little about the next position, so an edit has to go from what was seen over a cause and a principle to the code, and to where the principle would be wrong.
WHY = """Six parts, in this order, each in one to three sentences, and each following from those before it:

SEEN: what leads you to this. Quote it word for word in double quotes, from the measurements, a battle, the program or what was tried before. If nothing there does, write: nothing.
CAUSE: which part of the program makes it choose like that, by the name of its function or constant, or what it does not reckon with at all.
IDEA: the principle, without any particular position: what makes an action good or bad in this game that the program has wrong or leaves out.
UNLESS: in which common positions that principle would be wrong, and how the change keeps clear of them. One mistake that was shown is often an exception.
CHANGE: what you change in the program.
EXPECT: in which positions it will now choose what instead, how often they come up, and what result would show that the idea is wrong. Results will be compared with this.
{code}"""
PARTS = ("SEEN", "CAUSE", "IDEA", "UNLESS", "CHANGE", "EXPECT")
PATCH = """Then the change itself, as one or more blocks like this. The text to search must be in the program exactly once, exactly as it stands there, and as short as that allows.

<<<<<<< SEARCH
old lines
=======
new lines
>>>>>>> REPLACE"""
BLOCK = re.compile(r"```(?:js|javascript)?\s*\n(.*?)```", re.S)
# How many earlier changes a question tells of, and how many whole battles that were lost.
TOLD, BATTLES = 12, 3
# What a question shows of the battles that a program did not win: "moments" are the choices that cost most, as `blame.py` measures them, and "battles" whole ones, turn by turn.
# With "desk" the model is shown the same as with "moments", and can ask and try before it hands in, as `desk.py` answers.
# "moments" comes first, as the usual one: a change that can be used costs a quarter as much as with "battles", and children are not shown to be worse or better.
SHOWS = ("moments", "battles", "desk")
# With moments: how many battles are looked into, how many choices are shown at most, and how many processor seconds this may take for all questions of one generation.
LOOKED, MOMENTS, SECONDS = 5, 5, 3600
# Random teams whose moves are told of when there are no human ones.
DRAWN = 20
# So many dollars at least are held back for each conversation that runs when the money of a run has a limit, and added for a reply that never came, as its price is not known.
HELD = 0.03


def reasons(reply: str) -> dict:
    """What the answer says in each of its parts, each on one line."""
    out = {}
    for k in PARTS:
        found = re.search(rf"^\W*{k}\W*:[* \t]*(.*?)(?=^\W*(?:{"|".join(PARTS)})\W*:|^<{{5,}}|^```|\Z)", reply, re.M | re.S)  # fmt: skip
        out[k.lower()] = " ".join(found[1].split()) if found else ""
    return out


def limits() -> dict[str, str]:
    """What `view.js` holds every program to, read from there, so that a question cannot say anything else."""
    code = (battles.HERE / "view.js").read_text()
    words, steps = re.search(r"BANNED = /\\b\(([\w|]+)\)", code), re.search(r"LIMIT = (\w+);", code)
    return dict(banned=", ".join(f"`{x}`" for x in words[1].split("|")), steps=f"{float(steps[1]):,.0f}")  # fmt: skip


def mechanics(games) -> str:
    """How the game works, for the generations that are played: `mechanics.md` marks the lines that hold for some only."""
    gens, out = {str(u.gen) for u in games}, []
    for line in (battles.HERE / "mechanics.md").read_text().strip().split("\n"):
        only = re.match(r"\[(\d)\] - ", line)
        if not only:
            out.append(line)
        elif only[1] in gens:
            out.append(("- " if len(gens) == 1 else f"- In generation {only[1]}: ") + line[only.end() :])  # fmt: skip
    return "\n".join(out)


# Of each earlier change only the gist is told. With all reasons and expectations they were a quarter of a question, and edits were no worse without.
TOLD_AS = "For each: the change in short | in how many of the recorded positions it chooses otherwise than each parent | how many battles it would win against them, by all battles so far. 50% means as good as before. A few battles tell little, so do not trust one line alone."  # fmt: skip
GIST = 200


def gist(text: str) -> str:
    """The first sentence, cut at a word if it is long."""
    first = re.split(r"(?<=[.!?]) (?=[A-Z`])", text, maxsplit=1)[0]
    return first if len(first) <= GIST else first[:GIST].rsplit(" ", 1)[0] + " ..."


# How to read `Record.told`.
LOG = """Below are whole battles that it lost. For each turn you see who was in front, everything that it could do with its number in `actions`, what it chose, and then what happened, in order. Both sides choose at the same time, before anything happens. The facts have the names of the position, and those that are 0, false, "none" or empty are left out, as are an `accuracy` or a `statChance` of 1 and `works` when it is true. For a switch, `deals` and `takes` are `give` and `take` of that Pokémon against the one in front, 0 when that one has fainted. Pokémon have the number of their place in `mine` or `foes`. Health goes in percent where things happen, and is a share everywhere else. "(no hit)" is health lost to anything but a move that hit: weather, status, hazards, an item, or its own recoil."""


class Purse:
    """The money for all conversations of a run. None begins that could go over `limit`, if it is no dearer than the dearest so far, or than `held` dollars."""

    def __init__(self, limit: float | None = None, held: float = HELD):
        self.limit, self.held = limit, held
        self.dollars, self.running, self.ended = 0.0, 0, 0
        self.turn = Condition()

    @property
    def spent(self) -> bool:
        return self.limit is not None and self.dollars + (self.running + 1) * self.held > self.limit

    @contextmanager
    def pays(self, say):
        """Gives `say` back once there is money for its conversation, or None if there is none left. What it came to is counted whatever happens in it."""
        with self.turn:
            # The first one goes alone, as nobody knows yet what one costs. Others wait for what those that run leave over.
            self.turn.wait_for(lambda: self.limit is None or not self.running or (self.ended and not self.spent))  # fmt: skip
            broke = self.spent
            self.running += not broke
        if broke:
            yield None
            return
        lost = 0

        def asked(text: str) -> str:
            nonlocal lost
            try:
                return say(text)
            except BaseException:
                lost += 1
                raise
            finally:
                asked.used = getattr(say, "used", {})

        asked.used = {}
        try:
            yield asked
        finally:
            with self.turn:
                cost = asked.used.get("dollars", 0) + lost * HELD
                self.dollars, self.held = self.dollars + cost, max(self.held, cost)
                self.running, self.ended = self.running - 1, self.ended + 1
                self.turn.notify_all()


class Author:
    def __init__(self, model, arena: Arena, human: bool = False, shows: str = SHOWS[0], limit: float | None = None):  # fmt: skip
        """`model` starts a conversation: it returns a function that takes a text and returns the reply. All of them together cost no more than `limit` dollars."""
        if shows not in SHOWS:
            raise ValueError(f"shows: {' or '.join(SHOWS)}, not {shows}")
        self.shows = shows
        self.model, self.arena, self.record = model, arena, arena.record
        # `work` counts what was asked and what came of it. Many conversations add to it at the same time.
        self.human, self.work, self.lock = human, Counter(), Lock()
        # At a desk the last replies come after its own limit.
        self.purse = Purse(limit, 2 * desk.DOLLARS if shows == "desk" else HELD)
        self.blame: blame.Blame | None = None
        # Every choice that was measured so far in this run.
        self.pool: blame.Pool | None = None
        # What was shown of the battles of each program, for its desk, and what conversations tried.
        self.found: dict[int, list] = {}
        self.tries: list[dict] = []
        self.at_desk = Lock()
        # Every move of the teams that are played with. Without human teams, of some random ones.
        self.moves = "\n\n".join(fields.moves(arena.workers, arena.out, u, self.sets(u)) for u in arena.games.values()) if shows != "battles" else ""  # fmt: skip
        # So that a program need not guess whether a chance is a share or a percentage.
        # With moments, everything that is the same in all questions of a run comes first.
        self.page = "author.md" if shows == "battles" else "brief.md"
        self.values = (fields.table if shows == "battles" else fields.brief)(json.loads(arena.positions.read_text()), "battles between random teams that choose at random" + (", and between good ones" if human else ". Good teams use rare things more often"))  # fmt: skip

    def sets(self, u) -> list[dict]:
        """The Pokémon that are played with in a game, as far as they are known before the first generation."""
        if self.human:
            return [m for t in human_teams("training", u.game, u.book) for m in t]
        rng = np.random.default_rng(0)
        return [m for _ in range(DRAWN) for m in u.team(rng)]

    def ask(self, task: str, parents: str, answer: str, most: int = LONGEST) -> str:
        # Every game that is played, as the same program plays them all.
        games = " and ".join(f"teams of {u.size} by the rules of generation {u.gen} at level {u.level}" for u in self.arena.games.values())  # fmt: skip
        parts = dict(games=games, turns=str(TURNS), task=task, parents=parents, answer=answer, most=str(most), values=self.values, moves=self.moves, mechanics=mechanics(self.arena.games.values()), state=(battles.HERE / "state.md").read_text().strip(), **limits())  # fmt: skip
        # All at once, as a program can have such a word in brackets too.
        return re.sub(r"\{(\w+)\}", lambda m: parts[m[1]], (battles.HERE / self.page).read_text())  # fmt: skip

    def parent(self, e: dict, letter: str, ratings: dict) -> str:
        mean = sum(ratings.values()) / max(1, len(ratings))
        how = f"It wins about {100 / (1 + math.exp(mean - ratings[e['id']])):.0f}% of its battles against the programs so far, with whatever team.\n\n" if e["id"] in ratings else ""  # fmt: skip
        # These battles say what is wrong more plainly than any other.
        broke = self.arena.broke.get(grow.program(e["tree"]).strip(), {})
        how += "".join(f"In {n} of its battles it stopped with this error and lost: {x}\n\n" for x, n in broke.items())  # fmt: skip
        return f"\n# Program {letter}\n\nIt has {grow.size(e['tree'])} lines, not counting empty ones. {how}```js\n{e['tree'][1].strip()}\n```\n"

    def write(self, name: str, text: str, parent: str | None = None, why: bool = True, most: int = LONGEST, at: desk.Desk | None = None, like: tuple = ()) -> dict | None:  # fmt: skip
        """What one conversation made: a program and the reasons for it, or None if there is none that can be used. With `parent`, the answer changes that program.
        One that chooses as a program in `like` does goes back as well, as it would never play.

        With a desk, the model can ask and try before it answers."""
        with self.purse.pays(self.model()) as say:
            return self.talk(say, name, text, parent, why, most, at, like) if say else None

    def talk(self, say, name: str, text: str, parent: str | None, why: bool, most: int, at: desk.Desk | None, like: tuple = ()) -> dict | None:  # fmt: skip
        asked, talked, made, idle, tried = text, [], None, 0, []
        if at:
            made, talked = desk.converse(at, say, text, name, parent, most)
        for left in range(0 if at else 1 + AGAIN, 0, -1):
            try:
                reply = say(asked)
            except talk.NoReplyError as e:
                talked.append(f"# No answer\n\n{e}")
                break
            talked.append(reply)
            try:
                some = self.read(reply, name, parent, why, most)
                if fault := self.idle(some["tree"], name, like):
                    idle += 1
                    raise ValueError(fault)
                gain, error, said = self.expected(some["tree"], name, like)
                tried.append((gain, some | (dict(expected=[round(gain, 3), round(error, 3)]) if said else {})))  # fmt: skip
                if gain < -blame.WORSE * error and left > 1:
                    raise ValueError(f"it runs, but it is likely worse than before. {said} Keep the idea if you still think that it is right, and make the change keep clear of these cases.")  # fmt: skip
                break
            except ValueError as e:
                asked = f"That cannot be used: {e}\n\nSend the whole answer again, mended."
                talked.append(asked)
        if tried:
            # Not the last one but the best, as mending one thing can break another.
            made = max(tried, key=lambda x: x[0])[1]
        if made:
            # Whether what it quotes is really there. This only tells how much its reasons are worth.
            heard = text + "".join(talked[1::2])
            quotes = re.findall(r'"([^"]{4,})"', made.get("seen", ""))
            made["quotes"] = [sum(q in heard for q in quotes), len(quotes)]
        with self.lock:
            real, quoted = (made or {}).get("quotes", (0, 0))
            self.work.update(asked=1, usable=made is not None, asked_again=len(talked) > 2, idle=idle, quotes=quoted, quotes_that_are_there=real, **dict(tried=len(at.tries)) if at else {})  # fmt: skip
        self.record.question(name, text, "\n\n---\n\n".join(talked))
        return made

    @staticmethod
    def why(reply: str) -> dict:
        """The reasons in a reply, all of them."""
        told = reasons(reply)
        if missing := [k.upper() for k, v in told.items() if not v]:
            raise ValueError(f"it has no {' and no '.join(missing)}.")
        return told

    def read(
        self, reply: str, name: str, parent: str | None, why: bool, most: int = LONGEST
    ) -> dict:
        """The program in a reply, and its reasons. The error says what is wrong with it."""
        told = self.why(reply) if why else {}
        whole = BLOCK.findall(reply)
        if parent is not None and (patch := talk.BLOCK.findall(reply)):
            code = talk.fit(parent, dict(idea=told.get("change", "a try"), replace=patch))
        elif whole:
            code = max(whole, key=len)
        else:
            raise ValueError("there is no program in a ```js block." if parent is None else "it has no complete SEARCH and REPLACE block.")  # fmt: skip
        tree = [grow.CODE, code.strip() + "\n"]
        if fault := self.fault(tree, name, most):
            raise ValueError(fault)
        return dict(tree=tree) | told

    def fault(self, tree: list, name: str, most: int = LONGEST) -> str | None:
        if (n := grow.size(tree)) > most:
            return f"it has {n} lines, and {most} are the most."
        file = self.arena.out / f"try-{name.replace('/', '-')}.js"
        file.write_text(tree[1])
        try:
            if named := check_general.names(file):
                return f"it names a move, Pokémon, item or ability: {', '.join(named)}."
            return self.arena.fault(file)
        finally:
            file.unlink()

    def expected(self, tree: list, name: str, like: tuple) -> tuple[float, float, str]:
        """What a change is worth by the choices that were measured in this run, as `Pool.expect` says it, or nothing if there are none yet."""
        if not (like and self.blame and self.pool and self.pool.battles >= blame.FEW):
            return 0.0, 0.0, ""
        files = [self.arena.out / f"try-{name.replace('/', '-')}-{k}.js" for k in ("now", "was")]
        for file, x in zip(files, (tree, like[0][1]), strict=True):
            file.write_text(x[1])
        try:
            return self.pool.expect(self.blame, *files, like[0][0])
        except RuntimeError as e:
            # Nothing is known then, which is no fault of the program.
            print("no expectation:", e, flush=True)
            return 0.0, 0.0, ""
        finally:
            for file in files:
                file.unlink()

    def idle(self, tree: list, name: str, like: tuple) -> str | None:
        """Why a program would never play, if in all recorded positions it chooses as one in `like` does, given as (letter, tree). Its ratings tell a change that never comes to
        bear from one that is too weak."""
        files = [
            self.arena.out / f"try-{name.replace('/', '-')}-{k}.js" for k in range(1 + len(like))
        ]
        for file, x in zip(files, [tree, *(x for _, x in like)], strict=True):
            file.write_text(x[1])
        try:
            does, *others = self.arena.choices(files) if like else [None]
            twin = next((k for k, x in enumerate(others) if x == does), None)
            if does is None or twin is None:
                return None
            mine, its = self.arena.choices([files[0], files[1 + twin]], rated=True)
        finally:
            for file in files:
                file.unlink()
        moved = sum(a != b for a, b in zip(mine, its, strict=True))
        if moved:
            more = f" In {moved} of them it rates some action differently, but the same one stays the best, so the change is too weak there or bears on the wrong actions."
        elif any(v is not None for x in mine for v in x):
            more = " It also rates every action there the same, so what you changed never comes to bear: its conditions are never met, or something later undoes it."
        else:
            more = ""
        return f"it chooses in all {len(does)} recorded positions just what program {like[twin][0]} chooses, so it would never play.{more} Find out why from the code, and make a change that decides otherwise in positions that are common."  # fmt: skip

    def many(self, jobs: list[tuple]) -> list[dict | None]:
        """Conversations at the same time, each as `write` takes it."""
        with ThreadPoolExecutor(AT_ONCE) as pool:
            return [*pool.map(lambda x: self.write(*x), jobs)]

    def first(self, count: int, when: int | str, name: str) -> list[list]:
        """Players from nothing. Whoever gives no answer is asked again, as an island has to be full."""
        out: list = []
        while len(out) < count:
            text = self.ask(NEW, "", WHOLE + " and nothing else.")
            got = self.many([(f"{when}/{name}new{len(out) + k}", text, None, False) for k in range(count - len(out))])  # fmt: skip
            if not any(got):
                if out and self.purse.spent:
                    break
                raise RuntimeError("The money ended before there was a player" if self.purse.spent else "The language model wrote no player that can be used")  # fmt: skip
            out += [x["tree"] for x in got if x]
        return out

    def past(self, a: dict, b: dict, everyone: list[dict], ratings: dict, same: dict) -> str:  # fmt: skip
        """How program A did against everybody it met, what lost it battles with those it does worst against, and the best program of those that beat it."""
        met = self.record.met(
            [e for e in everyone if same[e["id"]] == same[a["id"]]], same, self.human
        )
        worst = sorted(met, key=lambda i: (met[i]["won"] / met[i]["played"], -met[i]["played"]))
        if not worst:
            return "\n# Battles of program A\n\nIt has not played yet.\n"
        rows = [f"- #{i}: won {x['won']:g} of {x['played']}" + (f", {x['own']:g} of {x['owned']} when each had its own team" if x["owned"] else "") for i in worst for x in [met[i]]]  # fmt: skip
        out = ["\n# Battles of program A", "Against each opponent, the hardest first. Teams were swapped in half of them, so that a good team does not hide a bad program:", "\n".join(rows)]  # fmt: skip
        if self.blame:
            out += self.moments(a, [(i, *x) for k in range(LOOKED) for i in worst for x in met[i]["lost"][::-1][k : k + 1]])  # fmt: skip
        files = [(i, *x) for i in worst for x in met[i]["lost"][-1:]][:BATTLES if self.shows == "battles" else 0]  # fmt: skip
        out += [LOG] if files else []
        for i, file, me in files:
            out += [f"## A battle that it lost to #{i}, turn by turn", self.record.told(file, me)]
        # The hardest opponent by a few battles is mostly luck, so a rating by all battles must also say that it is better.
        better = [i for i in worst if met[i]["won"] < met[i]["played"] / 2 and ratings.get(i, 0) > ratings.get(a["id"], 0) and everyone[i]["tree"] != b["tree"]]  # fmt: skip
        # A mating already has a second program to learn from.
        if better and (a is b or self.shows == "battles"):
            rival = everyone[max(better, key=ratings.get)]
            out += [f"# The best program of those that beat it, #{rival['id']}", "You may learn from it, but the child should also beat others.", f"```js\n{rival['tree'][1].strip()}\n```"]  # fmt: skip
        return "\n\n".join(out) + "\n"

    def moments(self, a: dict, lost: list[tuple]) -> list[str]:
        """The choices that cost it most in some of the battles that it did not win, given as (opponent, file, its number there), and what all its choices there say of its habits."""
        some = []
        for i, file, me in lost[:LOOKED]:
            try:
                r = self.blame.battle(file, me)
            except RuntimeError as e:
                # A battle less to learn from is no reason to end a run.
                print("no blame:", e, flush=True)
                continue
            some += [(i, file, me, r)] if r else []
        if not some:
            return []
        self.found[a["id"]] = some
        read = [blame.recorded(file) for _, file, *_ in some]
        dear = blame.mistakes([r for *_, r in some], MOMENTS)
        tried = sum(r["choices"] for *_, r in some)
        out = [f"# Choices that cost it battles\n\nIn {len(some)} battles that it did not win, all {tried} choices were looked into. {len(dear) or 'None'} {'is' if len(dear) == 1 else 'are'} shown, the dearest where another action was clearly better."]  # fmt: skip
        for n, (i, file, me, r) in enumerate(some):
            mine, drawn = [x for k, x in dear if k == n], read[n]["won"] == 0.5
            circles = "".join(f" In turns {a} to {z} both sides did the same every {'turn' if p == 1 else f'{p} turns'}, and it switched each time around." for a, z, p in r["loops"])  # fmt: skip
            head = f"## {'A draw with' if drawn else 'Lost to'} #{i} in {min(r['length'], TURNS)} turns.{circles}"
            out.append(head + ("\n\n" + self.record.told(file, me, only=blame.notes(r, mine)) + self.beside(read[n], me, mine) if mine else " What was better there would have gained less than in the choices shown." if any(x["mistake"] for x in r["checked"]) else " No single other action was found to be clearly better."))  # fmt: skip
        if rows := blame.table(blame.habits([(blame.choices(b, me), r) for b, (*_, me, r) in zip(read, some, strict=True)])):  # fmt: skip
            out.append(f"# Its habits in these battles\n\nThe mean gain, in the same measure, of one fixed other action, whether the choice was good or bad:\n\n{rows}")  # fmt: skip
        return out

    def beside(self, b: dict, me: int, mine: list[dict]) -> str:
        """Below a battle, for each mistake that is shown: what the better action was worth in all positions like it."""
        if not self.pool:
            return ""
        some = [(t["turn"], c) for t in b["turns"] for c in t["choices"] if b[c["side"]] == me]
        out = [(some[x["choice"]][0], self.pool.like(some[x["choice"]][1], x["option"])) for x in sorted(mine, key=lambda x: x["choice"])]  # fmt: skip
        return "".join(f"\n\nPositions like turn {turn}: {said}" for turn, said in out if said)

    def tried(self, row: dict) -> None:
        """Keep what came of a change that was tried at a desk, so that no other conversation has to find it out again."""
        with self.lock:
            self.tries.append(row)
            with (self.arena.out / "tries.jsonl").open("a") as f:
                f.write(json.dumps({k: v for k, v in row.items() if k != "tree"}) + "\n")

    def before(self, everyone: list[dict], a: dict, ratings: dict, most: int = TOLD) -> str:
        """Earlier changes and what came of them, a line for each: first those in the line of `a`, then the latest others."""
        line, todo = {}, [a]
        while todo:
            e = todo.pop()
            if e["id"] not in line:
                line[e["id"]] = e
                todo += [everyone[i] for i in e["player_parents"]]
        tried = [e for e in everyone if e.get("mutation", {}).get("change") and e["id"] in ratings]
        tried.sort(key=lambda e: (e["id"] not in line, -e["id"]))
        out = []
        for e in tried[:most]:
            gap = ratings[e["id"]] - sum(ratings.get(i, 0) for i in e["player_parents"]) / len(e["player_parents"])  # fmt: skip
            other = " and ".join(f"{x:.0f}%" for x in e["differs"].values())
            out.append(f"- {'In the line of program A: ' if e['id'] in line else ''}{gist(e['mutation']['change'])} | {other} | {100 / (1 + math.exp(-gap)):.0f}%")  # fmt: skip
        # Those of a desk may never have been handed in, so what failed is only told here.
        with self.lock:
            some = sorted(self.tries[::-1], key=lambda x: x["of"] not in line)[:most]
        out += [f"- {'For program A or one before it. ' if x['of'] in line else ''}{x['change']}\n  Tried beside the program that it changed: {x['said']}." for x in some]  # fmt: skip
        return "\n".join(out) or "Nothing yet."

    def children(self, plans: list[dict], generation: int, name: str, each: int, everyone: list[dict], ratings: dict, same: dict) -> list[list[dict]]:  # fmt: skip
        """For each plan of `Breeder.plan` the programs that were written for it, `each` if all went well."""
        jobs, of = [], []
        if self.shows != "battles":
            # What an opponent may hold: the sets of the teams that are played with.
            sets = [m for t in human_teams("training", rules=next(iter(self.arena.games.values())).book) for m in t] if self.human else [m for e in everyone for t in e["teams"].values() for m in t]  # fmt: skip
            self.blame = blame.Blame(self.arena.out, self.arena.workers.count, sets, SECONDS)
            # What takes long is looked up for all of them at the same time, and is there when the questions are put together.
            # Those with the same program share their battles, so one of them is enough.
            first = {same[x["players"][0]["id"]]: x["players"][0] for x in plans if x["inside"] or x["players"][0] is not x["players"][1]}  # fmt: skip
            with ThreadPoolExecutor(self.arena.workers.count) as pool:
                [*pool.map(lambda a: self.past(a, a, everyone, ratings, same), first.values())]
            self.pool = blame.Pool([*self.arena.out.glob("generations/*/blame/*.json")])
        for n, x in enumerate(plans):
            a, b = x["players"]
            if a is b and not x["inside"]:
                continue
            task = CHANGE if a is b else BOTH if x["inside"] else MATE
            parents = self.parent(a, "A", ratings) + (self.parent(b, "B", ratings) if a is not b else "")  # fmt: skip
            parents += self.past(a, b, everyone, ratings, same)
            parents += f"\n# What was tried before\n\n{TOLD_AS}\n\n{self.before(everyone, a, ratings)}\n"  # fmt: skip
            most = min(LONGEST, ROOM + max(grow.size(x["tree"]) for x in (a, b)))
            how = WHY.format(code=PATCH if a is b else WHOLE + ".")
            text = self.ask(task, parents, f"{desk.OFFER}\n\n{how}" if self.shows == "desk" else how, most)  # fmt: skip
            for k in range(each):
                at = desk.Desk(self, a, self.found.get(a["id"], []), everyone, ratings, self.blame) if self.blame and self.shows == "desk" else None  # fmt: skip
                jobs.append((f"{generation}/{name}child{n}-{k}", text, a["tree"][1] if a is b else None, True, most, at, (("A", a["tree"]), ("B", b["tree"]))[: 1 + (a is not b)]))  # fmt: skip
                of.append(n)
        out: list = [[] for _ in plans]
        for n, made in zip(of, self.many(jobs), strict=True):
            if made:
                out[n].append(made)
        self.blame = None
        return out
