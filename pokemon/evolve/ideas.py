"""A language model writes branches for a place in a player. Whether they are any good is for tournaments to say."""

import json

import numpy as np

from pokemon.evolve import battles, grow, talk
from pokemon.evolve.arena import Arena
from pokemon.evolve.record import latest

# Branches that are asked for in each generation.
IDEAS = 5


def meaning() -> str:
    """The parts of state.md that hold in the language of trees as well."""
    parts = (battles.HERE / "state.md").read_text().strip().split("\n\n")
    return "\n\n".join(x for x in parts if not any(y in x for y in ("module.exports", "against[", "!==")))  # fmt: skip


class Writer:
    """`say` takes a text and returns the reply."""

    def __init__(self, say, arena: Arena, grower: grow.Grower):
        self.say, self.arena, self.grower, self.record = say, arena, grower, arena.record

    def place(self, tree: list, tries: int = 8, probes: int = 3) -> tuple[tuple, list, tuple, list[int]]:  # fmt: skip
        """A place whose branch matters, and the recorded positions where random other branches there change the choice."""
        some = [w for w in grow.walk(tree) if grow.size(w[1]) > 1] or [*grow.walk(tree)]
        some = [some[k] for k in self.grower.rng.permutation(len(some))[:tries]]
        others = [grow.put(tree, at, self.grower.grow(grow.kind(old), scope)) for at, old, scope in some for _ in range(probes)]  # fmt: skip
        now, *then = self.arena.chosen([tree, *others])
        before, after = np.array(now), [np.array(now if x is None else x) for x in then]
        moved = [np.flatnonzero(np.any([x != before for x in after[probes * n : probes * (n + 1)]], 0)) for n in range(len(some))]  # fmt: skip
        good = [n for n, x in enumerate(moved) if len(x)] or [0]
        n = self.grower.pick(good)
        return *some[n], moved[n].tolist()

    def examples(self, tree: list, at: tuple, old: list, which: list[int], count: int = 3) -> str:
        """Some recorded positions with every fact that differs between the actions, on the scale of the program, and how a larger number in the place would move each rating."""
        met = [s for battle in json.loads(self.arena.positions.read_text()) for s in battle]  # fmt: skip
        number = grow.kind(old) == grow.NUM
        more = grow.put(tree, at, ["+", old, ["number", 1.0]] if number else old)
        now, then = self.arena.chosen([tree, more], rated=True)
        assert now is not None
        then = then or now
        size = lambda k, v: round(v / self.grower.facts.known.get(tuple(k.split(".", 1)), {}).get("size", 1), 2) if isinstance(v, int | float) and not isinstance(v, bool) else v  # noqa: E731  # fmt: skip
        out = []
        for k in self.grower.rng.permutation(which)[:count]:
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

    def ask(self, everyone: list[dict], best: dict, generation: int, name: str = "") -> list[tuple]:  # fmt: skip
        """Other branches for one place of `best`, each with the one that it is to replace.

        A branch with which that player chooses like before, or like with another one, is refused. The model is told once, and may send others.
        """
        # Tidied like the children, as they get a branch only where they still have the old one.
        tree = grow.simplify(best["tree"])
        at, old, scope, moved = self.place(tree)
        (now,) = self.arena.chosen([tree])
        assert now is not None
        tried = []
        for e in everyone:
            if e.get("mutation", {}).get("kind") == "idea" and e["fit"]:
                before = [latest(everyone[i]["fit"], e["born"]) or 0 for i in e["player_parents"]]
                tried.append(f"- {e['fit'][e['born']]:.1f} rounds, parents {' and '.join(f'{x:.1f}' for x in before)}: {e['mutation']['new']} instead of {e['mutation']['old']}")  # fmt: skip
        parts = dict(program=grow.show(tree), branch=grow.show(old), kind=grow.kind(old), scope=", ".join(v for v in scope if v in grow.LISTS) or "none", blocks=grow.manual(self.grower.facts),
                     given="\n".join(f"- {x}" for x in grow.given(tree, at)) or "- nothing special", often=f"{len(moved)} of {len(now)}", examples=self.examples(tree, at, old, moved),
                     state=meaning(), lost=self.record.lost(best, generation), tried="\n".join(tried[-20:]) or "Nothing yet.", count=str(IDEAS))  # fmt: skip
        text = (battles.HERE / "idea.md").read_text()
        for k, v in parts.items():
            text = text.replace("{" + k + "}", v)
        kept, faults, seen, replies = [], [], [now], []
        for again in (False, True):
            if again:
                missing = IDEAS - len(kept)
                if missing <= 0 or not faults:
                    break
                text += "\n\n# Second question\n\n" + (more := "Refused:\n\n" + "\n".join(f"- {x}" for x in faults) + f"\n\nWrite {missing} others in the same form, for the same place.")  # fmt: skip
            try:
                replies.append(self.say(more if again else text))
            except talk.NoReplyError as e:
                print("no ideas:", e, flush=True)
                break
            found, wrong = grow.read(replies[-1], grow.kind(old), scope, self.grower.facts)
            faults += wrong
            trees = [grow.put(tree, at, x) for x in found]
            for x, whole, does in zip(found, trees, self.arena.chosen(trees) if trees else [], strict=True):  # fmt: skip
                if not grow.sound(whole):
                    faults.append(f"{grow.show(x)}: a block around it needs its variable")
                elif does is None:
                    faults.append(f"{grow.show(x)}: takes too long, as lists are inside of lists")
                elif does in seen:
                    faults.append(f"{grow.show(x)}: chooses in all recorded positions like {'the branch that is there now' if does == seen[0] else 'another of your branches'}")  # fmt: skip
                else:
                    seen.append(does)
                    kept.append(x)
        ideas = [(old, x) for x in kept[:IDEAS]]
        if replies:
            self.record.ideas(generation, name, text, "\n\n# Second reply\n\n".join(replies), [grow.show(x) for _, x in ideas], faults)  # fmt: skip
        return ideas
