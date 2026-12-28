"""A language model writes players as whole programs: the first ones from nothing, and children from the code of their parents and a battle that was lost.

It is the mating and the mutation of players that are code, in place of those of trees in `birth.py`. Who breeds, which child is born and who lives on are decided by battles,
as for all players. Every question and answer is in the trace.
"""

import json
import math
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from pokemon.evolve import battles, check_general, fields, grow, talk
from pokemon.evolve.arena import Arena

# Questions asked at the same time, the longest program in lines, and how often a program that cannot be used goes back with its fault.
AT_ONCE, LONGEST, AGAIN = 6, 400, 1
# Lines that a child may have more than the longer of its parents. Without such a limit programs, and with them the questions, doubled in five generations. It makes children neither better nor worse.
ROOM = 10
NEW = "Write a JavaScript program that plays Pokémon battles, as strong as you can make it."
CHANGE = "Improve a JavaScript program that plays Pokémon battles, so that it wins more of them against strong opponents. Make one change to how it chooses, small or large, and leave the rest as it is."  # fmt: skip
MATE = "Two JavaScript programs that play Pokémon battles have a child. Write it: one program that joins what each of them does better. Where they decide the same thing in different ways, choose one or find a better one. Do not simply paste both together."  # fmt: skip
BOTH = MATE + " Then make one change of your own that should win it more battles."
WHOLE = "The whole program in one ```js block"
# A child comes with its reasons, so that they can be read later and the next one can be told which expectations were wrong. They never count for who lives.
WHY = """Four parts, in this order:

SEEN: what in the lost battle, in the program or in what was tried before leads you to this. Quote it word for word in double quotes. If nothing there does, write: nothing.
CHANGE: what you change and why, in at most three sentences.
EXPECT: in which positions it will now choose what instead, and how that wins battles. Results will be compared with this.
{code}"""
PATCH = """Then the change itself, as one or more blocks like this. The text to search must be in the program exactly once, exactly as it stands there, and as short as that allows.

<<<<<<< SEARCH
old lines
=======
new lines
>>>>>>> REPLACE"""
BLOCK = re.compile(r"```(?:js|javascript)?\s*\n(.*?)```", re.S)
# How many earlier changes a question tells of, and how many whole battles that were lost.
TOLD, BATTLES = 12, 3


def reasons(reply: str) -> dict:
    """What the answer saw, changes and expects, each on one line."""
    out = {}
    for k in ("SEEN", "CHANGE", "EXPECT"):
        found = re.search(rf"^\W*{k}\W*:[* \t]*(.*?)(?=^\W*(?:SEEN|CHANGE|EXPECT)\W*:|^<{{5,}}|^```|\Z)", reply, re.M | re.S)  # fmt: skip
        out[k.lower()] = " ".join(found[1].split()) if found else ""
    return out


# How to read `Record.told`.
LOG = """Below are whole battles that it lost. For each turn you see who was in front, everything that it could do with its number in `actions`, what it chose, and then what happened, in order. Both sides choose at the same time, before anything happens. The facts have the names of the position, and those that are 0, false, "none" or empty are left out, as are an `accuracy` or a `statChance` of 1 and `works` when it is true. For a switch, `deals` and `takes` are `give` and `take` of that Pokémon against the one in front, 0 when that one has fainted. Pokémon have the number of their place in `mine` or `foes`. Health goes in percent where things happen, and is a share everywhere else. "(no hit)" is health lost to anything but a move that hit: weather, status, hazards, an item, or its own recoil."""


class Author:
    def __init__(self, model, arena: Arena, human: bool = False):
        """`model` starts a conversation: it returns a function that takes a text and returns the reply."""
        self.model, self.arena, self.record = model, arena, arena.record
        # `work` counts what was asked and what came of it. Many conversations add to it at the same time.
        self.dollars, self.human, self.work, self.lock = 0.0, human, Counter(), Lock()
        # So that a program need not guess whether a chance is a share or a percentage.
        self.values = fields.table(json.loads(arena.positions.read_text()), "battles between random teams that choose at random. Good teams use rare things more often")  # fmt: skip

    def ask(self, task: str, parents: str, answer: str, most: int = LONGEST) -> str:
        parts = dict(task=task, parents=parents, answer=answer, most=str(most), values=self.values, state=(battles.HERE / "state.md").read_text().strip())  # fmt: skip
        # All at once, as a program can have such a word in brackets too.
        return re.sub(r"\{(\w+)\}", lambda m: parts[m[1]], (battles.HERE / "author.md").read_text())  # fmt: skip

    def parent(self, e: dict, letter: str, ratings: dict) -> str:
        mean = sum(ratings.values()) / max(1, len(ratings))
        how = f"It wins about {100 / (1 + math.exp(mean - ratings[e['id']])):.0f}% of its battles against the programs so far, with whatever team.\n\n" if e["id"] in ratings else ""  # fmt: skip
        return f"\n# Program {letter}\n\n{how}```js\n{e['tree'][1].strip()}\n```\n"

    def write(self, name: str, text: str, parent: str | None = None, why: bool = True, most: int = LONGEST) -> dict | None:  # fmt: skip
        """What one conversation made: a program and the reasons for it, or None if there is none that can be used. With `parent`, the answer changes that program."""
        say, asked, talked, made = self.model(), text, [], None
        for _ in range(1 + AGAIN):
            try:
                reply = say(asked)
            except talk.NoReplyError as e:
                talked.append(f"# No answer\n\n{e}")
                break
            talked.append(reply)
            try:
                made = self.read(reply, name, parent, why, most)
                # Whether what it quotes is really there. This only tells how much its reasons are worth.
                quotes = re.findall(r'"([^"]{4,})"', made.get("seen", ""))
                made["quotes"] = [sum(q in text for q in quotes), len(quotes)]
                break
            except ValueError as e:
                asked = f"That cannot be used: {e}\n\nSend the whole answer again, mended."
                talked.append(asked)
        with self.lock:
            self.dollars += getattr(say, "used", {}).get("dollars", 0)
            real, quoted = (made or {}).get("quotes", (0, 0))
            self.work.update(asked=1, usable=made is not None, asked_again=len(talked) > 2, quotes=quoted, quotes_that_are_there=real)  # fmt: skip
        self.record.question(name, text, "\n\n---\n\n".join(talked))
        return made

    def read(
        self, reply: str, name: str, parent: str | None, why: bool, most: int = LONGEST
    ) -> dict:
        """The program in a reply, and its reasons. The error says what is wrong with it."""
        told = reasons(reply) if why else {}
        if missing := [k.upper() for k, v in told.items() if not v]:
            raise ValueError(f"it has no {' and no '.join(missing)}.")
        whole = BLOCK.findall(reply)
        if parent is not None and (patch := talk.BLOCK.findall(reply)):
            code = talk.fit(parent, dict(idea=told["change"], replace=patch))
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
                raise RuntimeError("The language model wrote no player that can be used")
            out += [x["tree"] for x in got if x]
        return out

    def past(self, a: dict, b: dict, everyone: list[dict], ratings: dict, same: dict) -> str:  # fmt: skip
        """How program A did against everybody it met, whole battles that it lost to those it does worst against, and the best program of those that beat it."""
        met = self.record.met(
            [e for e in everyone if same[e["id"]] == same[a["id"]]], same, self.human
        )
        worst = sorted(met, key=lambda i: (met[i]["won"] / met[i]["played"], -met[i]["played"]))
        if not worst:
            return "\n# Battles of program A\n\nIt has not played yet.\n"
        rows = [f"- #{i}: won {x['won']:g} of {x['played']}" + (f", {x['own']:g} of {x['owned']} when each had its own team" if x["owned"] else "") for i in worst for x in [met[i]]]  # fmt: skip
        out = ["\n# Battles of program A", "Against each opponent, the hardest first. Teams were swapped in half of them, so that a good team does not hide a bad program:", "\n".join(rows)]  # fmt: skip
        files = [(i, *x) for i in worst for x in met[i]["lost"][-1:]][:BATTLES]
        out += [LOG] if files else []
        for i, file, me in files:
            out += [f"## A battle that it lost to #{i}, turn by turn", self.record.told(file, me)]
        # The hardest opponent by a few battles is mostly luck, so a rating by all battles must also say that it is better.
        better = [i for i in worst if met[i]["won"] < met[i]["played"] / 2 and ratings.get(i, 0) > ratings.get(a["id"], 0) and everyone[i]["tree"] != b["tree"]]  # fmt: skip
        if better:
            rival = everyone[max(better, key=ratings.get)]
            out += [f"# The best program of those that beat it, #{rival['id']}", "You may learn from it, but the child should also beat others.", f"```js\n{rival['tree'][1].strip()}\n```"]  # fmt: skip
        return "\n\n".join(out) + "\n"

    def before(self, everyone: list[dict], a: dict, ratings: dict) -> str:
        """Earlier changes, what was expected of them, and what came of them: first those in the line of `a`, then the latest others."""
        line, todo = {}, [a]
        while todo:
            e = todo.pop()
            if e["id"] not in line:
                line[e["id"]] = e
                todo += [everyone[i] for i in e["player_parents"]]
        tried = [e for e in everyone if e.get("mutation", {}).get("change") and e["id"] in ratings]
        tried.sort(key=lambda e: (e["id"] not in line, -e["id"]))
        out = []
        for e in tried[:TOLD]:
            gap = ratings[e["id"]] - sum(ratings.get(i, 0) for i in e["player_parents"]) / len(e["player_parents"])  # fmt: skip
            share, m = 100 / (1 + math.exp(-gap)), e["mutation"]
            other = " and ".join(f"{x:.0f}%" for x in e["differs"].values())
            out.append(f"- {'In the line of program A. ' if e['id'] in line else ''}{m['change']}\n  Expected: {m['expect']}\n  Came out: it chooses otherwise than its parent{'s' if len(e['differs']) > 1 else ''} in {other} of recorded positions, and would win {share:.0f}% of battles against {'them' if len(e['differs']) > 1 else 'it'}, by all battles so far.")  # fmt: skip
        return "\n".join(out) or "Nothing yet."

    def children(self, plans: list[dict], generation: int, name: str, each: int, everyone: list[dict], ratings: dict, same: dict) -> list[list[dict]]:  # fmt: skip
        """For each plan of `Breeder.plan` the programs that were written for it, `each` if all went well."""
        jobs, of = [], []
        for n, x in enumerate(plans):
            a, b = x["players"]
            if a is b and not x["inside"]:
                continue
            task = CHANGE if a is b else BOTH if x["inside"] else MATE
            parents = self.parent(a, "A", ratings) + (self.parent(b, "B", ratings) if a is not b else "")  # fmt: skip
            parents += self.past(a, b, everyone, ratings, same)
            parents += f"\n# What was tried before\n\n50% means as good as before. A few battles tell little, so do not trust one line alone.\n\n{self.before(everyone, a, ratings)}\n"  # fmt: skip
            most = min(LONGEST, ROOM + max(grow.size(x["tree"]) for x in (a, b)))
            text = self.ask(task, parents, WHY.format(code=PATCH if a is b else WHOLE + "."), most)
            for k in range(each):
                jobs.append((f"{generation}/{name}child{n}-{k}", text, a["tree"][1] if a is b else None, True, most))  # fmt: skip
                of.append(n)
        out: list = [[] for _ in plans]
        for n, made in zip(of, self.many(jobs), strict=True):
            if made:
                out[n].append(made)
        return out
