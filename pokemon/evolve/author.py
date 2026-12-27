"""A language model writes players as whole programs: the first ones from nothing, and children from the code of their parents and a battle that was lost.

It is the mating and the mutation of players that are code, in place of those of trees in `birth.py`. Who breeds, which child is born and who lives on are decided by battles,
as for all players. Every question and answer is in the trace.
"""

import re
from concurrent.futures import ThreadPoolExecutor

from pokemon.evolve import battles, check_general, grow, talk
from pokemon.evolve.arena import Arena

# Questions asked at the same time, the longest program in lines, and how often a program that cannot be used goes back with its fault.
AT_ONCE, LONGEST, AGAIN = 6, 400, 1
NEW = "Write a JavaScript program that plays Pokémon battles, as strong as you can make it."
CHANGE = "Improve a JavaScript program that plays Pokémon battles. Make one change to how it chooses that should win it more battles against strong opponents. It can be small or large. Look at the lost battle first. Leave the rest as it is."  # fmt: skip
MATE = "Two JavaScript programs that play Pokémon battles have a child. Write it: one program that joins what each of them does better. Where they decide the same thing in different ways, choose one or find a better one. Do not simply paste both together."  # fmt: skip
BOTH = MATE + " Then make one change of your own that should win it more battles."
BLOCK = re.compile(r"```(?:js|javascript)?\s*\n(.*?)```", re.S)


class Author:
    def __init__(self, model, arena: Arena):
        """`model` starts a conversation: it returns a function that takes a text and returns the reply."""
        self.model, self.arena, self.record = model, arena, arena.record
        self.dollars = 0.0

    def ask(self, task: str, parents: str) -> str:
        parts = dict(task=task, parents=parents, most=str(LONGEST), state=(battles.HERE / "state.md").read_text().strip())  # fmt: skip
        # All at once, as a program can have such a word in brackets too.
        return re.sub(r"\{(\w+)\}", lambda m: parts[m[1]], (battles.HERE / "author.md").read_text())  # fmt: skip

    def parent(self, e: dict, letter: str, generation: int) -> str:
        won = e["skill"].get(generation)
        how = (
            f"It wins about {won:.0f}% of its battles, with whatever team.\n\n"
            if won is not None
            else ""
        )
        return f"\n# Program {letter}\n\n{how}```js\n{e['tree'][1].strip()}\n```\n"

    def write(self, name: str, text: str) -> list | None:
        """The program of one conversation, or None if there is none that can be used."""
        say, asked, talked, tree = self.model(), text, [], None
        for _ in range(1 + AGAIN):
            try:
                reply = say(asked)
            except talk.NoReplyError as e:
                talked.append(f"# No answer\n\n{e}")
                break
            talked.append(reply)
            found = BLOCK.findall(reply)
            tree = [grow.CODE, max(found, key=len).strip() + "\n"] if found else None
            fault = self.fault(tree, name) if tree else "There is no program in a ```js block."
            if not fault:
                break
            tree, asked = None, f"That program cannot be used: {fault}\n\nSend the whole program again, mended."  # fmt: skip
            talked.append(asked)
        self.dollars += getattr(say, "used", {}).get("dollars", 0)
        self.record.question(name, text, "\n\n---\n\n".join(talked))
        return tree

    def fault(self, tree: list, name: str) -> str | None:
        if (n := grow.size(tree)) > LONGEST:
            return f"it has {n} lines, and {LONGEST} are the most."
        file = self.arena.out / f"try-{name.replace('/', '-')}.js"
        file.write_text(tree[1])
        if named := check_general.names(file):
            return f"it names a move, Pokémon, item or ability: {', '.join(named)}."
        return self.arena.fault(file)

    def many(self, jobs: list[tuple[str, str]]) -> list[list | None]:
        """Conversations at the same time, each (name, text)."""
        with ThreadPoolExecutor(AT_ONCE) as pool:
            return [*pool.map(lambda x: self.write(*x), jobs)]

    def first(self, count: int, when: int | str, name: str) -> list[list]:
        """Players from nothing. Whoever gives no answer is asked again, as an island has to be full."""
        out: list = []
        while len(out) < count:
            got = self.many([(f"{when}/{name}new{len(out) + k}", self.ask(NEW, "")) for k in range(count - len(out))])  # fmt: skip
            if not any(got):
                raise RuntimeError("The language model wrote no player that can be used")
            out += [x for x in got if x]
        return out

    def children(self, plans: list[dict], generation: int, name: str, each: int) -> list[list]:
        """For each plan of `Breeder.plan` the programs that were written for it, `each` if all went well."""
        jobs, of = [], []
        for n, x in enumerate(plans):
            a, b = x["players"]
            if a is b and not x["inside"]:
                continue
            task = CHANGE if a is b else BOTH if x["inside"] else MATE
            parents = self.parent(a, "A", generation) + (self.parent(b, "B", generation) if a is not b else "")  # fmt: skip
            parents += f"\n# A battle that program A lost\n\n{self.record.lost(a, max(a['fit'], default=generation))}\n"  # fmt: skip
            for k in range(each):
                jobs.append((f"{generation}/{name}child{n}-{k}", self.ask(task, parents)))
                of.append(n)
        out: list = [[] for _ in plans]
        for n, tree in zip(of, self.many(jobs), strict=True):
            if tree:
                out[n].append(tree)
        return out
