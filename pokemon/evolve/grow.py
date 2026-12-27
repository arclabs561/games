"""Players as trees of small blocks, grown at random.

A tree is a nested list, [block, part, ...], and every part has a kind: a number, a yes or no, or an action. Nothing here says how to play. The blocks are arithmetic,
comparisons, conditions, two numbers remembered from turn to turn, and looking over the actions, the opponent's moves and the Pokémon of both sides. The facts are
whatever fields real positions have (`Facts`), each on a scale of about 1. A program is compiled to JavaScript that keeps to `state.md`.

Mutations know only kinds: replace a branch, delete one, wrap one, copy one, or nudge a number. Two parents are lined up from the root, and wherever they differ,
a coin decides whose branch the child gets.
"""

import copy
import json
from collections import Counter, defaultdict

import numpy as np

NUM, YES, ACT = "number", "yes or no", "action"
# What a list holds: the variable that runs over it, and where it is in the position. `me`, `foe` and `to` are single Pokémon: ours and theirs in front, and the one
# that a switch brings in. `s` is the position itself.
LISTS = {"a": "s.actions", "m": "s.foeMoves", "i": "s.mine", "j": "s.foes"}
PLACES = {"s": "s", "me": "s.mine[s.active]", "foe": "s.foes[s.foeActive]", "to": "s.mine[s.actions[a].to]"} | {v: f"{x}[{v}]" for v, x in LISTS.items()}  # fmt: skip
# Tables of our Pokémon against theirs, and who can stand for the row and the column.
TABLES, ROWS, COLUMNS = ("give", "take", "faster"), {"me": "s.active", "to": "s.actions[a].to", "i": "i"}, {"foe": "s.foeActive", "j": "j"}  # fmt: skip
# Blocks by kind, with the kinds of their parts. A block that looks over a list names its variable first.
PLAIN = {
    "+": (NUM, (NUM, NUM)), "-": (NUM, (NUM, NUM)), "*": (NUM, (NUM, NUM)), "if": (NUM, (YES, NUM, NUM)),
    "<": (YES, (NUM, NUM)), "and": (YES, (YES, YES)), "or": (YES, (YES, YES)), "not": (YES, (YES,)), "when": (ACT, (YES, ACT, ACT)),
}  # fmt: skip
OVER = {"most": (NUM, NUM), "least": (NUM, NUM), "sum": (NUM, NUM), "count": (NUM, YES), "any": (YES, YES)}  # fmt: skip
MEMORY = 2
CHANGES = ("replace", "delete", "wrap", "copy", "nudge")
# How deep a fresh branch may grow, and the most blocks of a program.
DEEP, MOST = 4, 150
HEAD = """const n = x => (typeof x === "boolean" ? +x : Number.isFinite(x) ? x : 0);
const over = (list, f) => list.map((_, k) => n(f(k)));
const most = (list, f) => Math.max(...over(list, f), list.length ? -Infinity : 0);
const least = (list, f) => Math.min(...over(list, f), list.length ? Infinity : 0);
const sum = (list, f) => over(list, f).reduce((x, y) => x + y, 0);
const count = (list, f) => list.filter((_, k) => f(k)).length;
const any = (list, f) => list.some((_, k) => f(k));
function best(s, f) {
  let pick = 0, top = -Infinity;
  // Of several that are rated alike the first is taken, and who comes first moves on every turn. Otherwise a player without any use for its actions
  // repeats the same one for the whole battle.
  s.actions.forEach((_, i, all) => {
    const k = (s.turn + i) % all.length;
    const v = n(f(k));
    if (v > top) {
      top = v;
      pick = k;
    }
  });
  return pick;
}
"""


class Facts:
    """The fields of positions: numbers with their usual size, yes or no, and words with their values. A field is drawn as often as it makes a difference."""

    def __init__(self, positions: list[dict]):
        seen: dict = defaultdict(list)
        for s in positions:
            comes = [s["mine"][x["to"]] for x in s["actions"] if "to" in x]
            groups = {"s": [s], "a": s["actions"], "m": s["foeMoves"], "i": s["mine"], "j": s["foes"],
                      "me": [s["mine"][s["active"]]], "foe": s["foes"][s["foeActive"]:][:1], "to": comes}  # fmt: skip
            for v, some in groups.items():
                rows = [dict(self.flat(x)) for x in some]
                for k in {k for r in rows for k in r}:
                    seen[v, k].append([r.get(k) for r in rows])
        self.known: dict = {}
        for (v, k), groups in sorted(seen.items()):
            values = [x for g in groups for x in g if x is not None]
            kinds = {type(x) for x in values}
            # How often it differs: within one position, or for what there is only one of, how often it is not as usual.
            if v in ("s", "me", "foe"):
                differs = 1 - Counter(map(str, values)).most_common(1)[0][1] / len(values)
            else:
                differs = float(np.mean([len({*map(str, g)}) > 1 for g in groups]))
            if not differs or k == "to" or v == "s" and k in ("active", "foeActive"):
                continue
            fact = dict(often=float(differs) * len(groups) / len(positions))
            if kinds <= {int, float}:
                size = float(np.quantile(np.abs([x for x in values if x] or [1]), 0.9))
                fact |= dict(kind=NUM, size=round(max(size, 1), 1) if size > 1.5 else 1)
            elif kinds == {bool}:
                fact |= dict(kind=YES)
            elif kinds == {str}:
                fact |= dict(kind="word", words=sorted({*values}))
            else:
                continue
            self.known[v, k] = fact

    def flat(self, x: dict, name: str = ""):
        for k, v in x.items():
            if isinstance(v, dict):
                yield from self.flat(v, f"{name}{k}.")
            elif not isinstance(v, list):
                yield name + k, v

    def draw(self, rng, kind: str, scope: tuple) -> list | None:
        """A fact of a kind about something in scope: a number, or a yes or no, which may be about a word."""
        some, often = [], []
        for v in ("s", "me", "foe", *scope, *(("to",) if "a" in scope else ())):
            for (w, k), x in self.known.items():
                if w == v and (x["kind"] == kind or kind == YES and x["kind"] == "word"):
                    some.append((v, k, x))
                    often.append(max(x["often"], 0.02))
        if kind == NUM:
            for t in TABLES:
                for row in ("me", *(("to",) if "a" in scope else ()), *(("i",) if "i" in scope else ())):  # fmt: skip
                    for column in ("foe", *(("j",) if "j" in scope else ())):
                        some.append((t, row, column))
                        often.append(1)
        x = some[rng.choice(len(some), p=np.array(often) / sum(often))]
        if x[0] in TABLES:
            return [*x]
        v, k, fact = x
        if fact["kind"] == "word":
            return ["is", v, k, str(rng.choice(fact["words"]))]
        return ["fact", v, k, *([fact["size"]] if kind == NUM else [])]


def kind(x: list) -> str:
    if x[0] in ("number", "memory", *TABLES) or x[0] == "fact" and len(x) == 4:
        return NUM
    if x[0] in ("fact", "is"):
        return YES
    return ACT if x[0] == "best" else (PLAIN.get(x[0]) or OVER.get(x[0]))[0]


def parts(x: list) -> list[tuple[int, tuple]]:
    """The places of the parts of a block, each with the variables that it brings into scope."""
    if x[0] in OVER:
        return [(2, (x[1],))]
    if x[0] == "best":
        return [(1, ("a",))]
    return [(k, ()) for k in range(1, len(x))] if x[0] in PLAIN or x[0] == "player" else []


def walk(x: list, scope: tuple = (), at: tuple = ()):
    """Every branch with its place and the variables in scope there. The root itself is no branch."""
    for k, new in parts(x):
        yield (*at, k), x[k], scope + new
        yield from walk(x[k], scope + new, (*at, k))


def put(x: list, at: tuple, new: list) -> list:
    out = copy.deepcopy(x)
    spot = out
    for k in at[:-1]:
        spot = spot[k]
    spot[at[-1]] = copy.deepcopy(new)
    return out


def size(x: list) -> int:
    return 1 + sum(1 for _ in walk(x))


def free(x: list, bound: tuple = ()) -> set:
    """The variables that a branch needs from outside."""
    own = set()
    if x[0] in ("fact", "is"):
        own = {"a"} if x[1] == "to" else {x[1]} & {*LISTS}
    elif x[0] in TABLES:
        own = {"a" if v == "to" else v for v in x[1:]} & {*LISTS}
    for k, new in parts(x):
        own |= free(x[k], bound + new)
    return own - {*bound}


def sound(x: list) -> bool:
    """Whether every block that looks over a list depends on what it looks at."""
    own = {"best": "a"}.get(x[0]) or (x[1] if x[0] in OVER else None)
    return (own is None or any(own in free(x[k]) for k, _ in parts(x))) and all(sound(x[k]) for k, _ in parts(x))  # fmt: skip


class Grower:
    def __init__(self, facts: Facts, rng):
        self.facts, self.rng = facts, rng

    def pick(self, some):
        return some[self.rng.integers(len(some))]

    def grow(self, want: str, scope: tuple = (), deep: int = DEEP) -> list:
        """A random branch of a kind. Half of all branches end at each step."""
        rng = self.rng
        if want == ACT:
            if deep > 1 and rng.random() < 0.5:
                return ["when", self.grow(YES, scope, deep - 1), self.grow(ACT, scope, deep - 1), self.grow(ACT, scope, deep - 1)]  # fmt: skip
            return ["best", self.about("a", NUM, scope, deep)]
        if deep <= 0 or rng.random() < 0.5:
            if want == NUM and (dice := rng.random()) < 0.3:
                return ["memory", int(rng.integers(MEMORY))] if dice < 0.05 else ["number", round(float(rng.normal()), 2)]  # fmt: skip
            return self.facts.draw(rng, want, scope)
        open_ = [v for v in LISTS if v not in scope]
        some = [b for b, (k, _) in PLAIN.items() if k == want]
        some += [b for b, (k, _) in OVER.items() if k == want and open_]
        block = self.pick(some)
        if block in OVER:
            v = self.pick(open_)
            return [block, v, self.about(v, OVER[block][1], scope, deep - 1)]
        return [block, *(self.grow(k, scope, deep - 1) for k in PLAIN[block][1])]

    def about(self, v: str, want: str, scope: tuple, deep: int) -> list:
        """A random branch that depends on a variable. Without it, a block that looks over a list would find all of it alike."""
        tries = 0
        # A short branch may have no fact of this kind to use, so it may grow deeper after a while.
        while v not in free(x := self.grow(want, (*scope, v), deep + tries // 20)):
            tries += 1
        return x

    def player(self) -> list:
        """A random player. It remembers nothing yet."""
        return ["player", *(["number", 0.0] for _ in range(MEMORY)), self.grow(ACT)]

    def mutate(self, x: list, weights: dict | None = None) -> tuple[list, dict]:
        """One change, and what it was. `weights` says how likely each kind is."""
        p = np.array([(weights or {}).get(k, 1.0) for k in CHANGES])
        for _ in range(50):
            how = str(self.rng.choice(CHANGES, p=p / p.sum()))
            # What nobody reads is left alone: a change there would change nothing.
            read = {w[1][1] for w in walk(x) if w[1][0] == "memory"}
            some = [w for w in walk(x) if (how != "nudge" or w[1][0] == "number") and (w[0][0] > MEMORY or w[0][0] - 1 in read)]  # fmt: skip
            if not some:
                continue
            at, old, scope = self.pick(some)
            new = getattr(self, how)(x, old, scope)
            if new is None or new == old:
                continue
            child = put(x, at, new)
            if size(child) <= MOST and sound(child):
                return child, dict(kind=how, old=show(old), new=show(new))
        return x, dict(kind="none", old="", new="")

    def replace(self, _x, old, scope):
        return self.grow(kind(old), scope, int(self.rng.integers(DEEP)))

    def delete(self, _x, old, scope):
        """The branch shrinks to one of its own parts."""
        some = [w[1] for w in walk(old) if kind(w[1]) == kind(old) and free(w[1]) <= {*scope}]
        return self.pick(some) if some else None

    def wrap(self, _x, old, scope):
        """The branch becomes a part of a new block of its kind."""
        k = kind(old)
        some = [(b, n) for b, (out, want) in PLAIN.items() if out == k for n, w in enumerate(want) if w == k]  # fmt: skip
        block, n = self.pick(some)
        return [block, *(old if m == n else self.grow(w, scope, 1) for m, w in enumerate(PLAIN[block][1]))]  # fmt: skip

    def copy(self, x, old, scope):
        """Another branch of the program of the same kind takes its place, and what it was there stays too."""
        some = [w[1] for w in walk(x) if kind(w[1]) == kind(old) and free(w[1]) <= {*scope}]
        return self.pick(some) if some else None

    def nudge(self, _x, old, _scope):
        return ["number", round(old[1] * float(np.exp(self.rng.normal(0, 0.7))) + float(self.rng.normal(0, 0.05)), 3)]  # fmt: skip

    def mate(self, a: list, b: list) -> tuple[list, list[dict]]:
        """A child of both, and each place where they differ with whose branch it got."""
        genes: list[dict] = []

        def join(x, y):
            same = x[0] == y[0] and [k for k, _ in parts(x)] == [k for k, _ in parts(y)]
            if x == y or same and parts(x) and (x[0] not in OVER or x[1] == y[1]):
                return x if x == y else [join(x[k], y[k]) if k in dict(parts(x)) else x[k] for k in range(len(x))]  # fmt: skip
            taken = bool(self.rng.random() < 0.5)
            genes.append(dict(old=show(x), new=show(y), fate="taken" if taken else "left"))
            return y if taken else x

        child = copy.deepcopy(join(a, b))
        return (child, genes) if size(child) <= MOST and sound(child) else (copy.deepcopy(a), [])


def show(x: list) -> str:
    """A branch in brackets, for reading."""
    if x[0] == "number":
        return f"{x[1]:g}"
    if x[0] in ("fact", "is"):
        return f"{x[1]}.{x[2]}" + (f"={x[3]}" if x[0] == "is" else "")
    if x[0] in TABLES or x[0] == "memory":
        return f"{x[0]}[{','.join(map(str, x[1:]))}]"
    return f"({' '.join(show(y) if isinstance(y, list) else str(y) for y in x)})"


def js(x: list) -> str:
    match x:
        case ["number", v]:
            return f"({v})"
        case ["memory", k]:
            return f"n(notes.m{k})"
        case ["fact" | "is", v, path, *more]:
            field = f"{PLACES[v]}?.{path.replace('.', '?.')}"
            if x[0] == "is":
                return f"({field} === {json.dumps(more[0])})"
            return f"({field} === true)" if not more else f"n({field})" + (f" / {more[0]}" if more[0] != 1 else "")  # fmt: skip
        case [t, row, column] if t in TABLES:
            return f"n(s.{t}[{ROWS[row]}]?.[{COLUMNS[column]}])"
        case ["if" | "when", yes, a, b]:
            return f"({js(yes)} ? {js(a)} : {js(b)})"
        case ["not", a]:
            return f"!{js(a)}"
        case ["best", a]:
            return f"best(s, a => {js(a)})"
        case [over, v, a] if over in OVER:
            return f"{over}({LISTS[v]}, {v} => {js(a)})"
        case [sign, a, b]:
            return f"({js(a)} { {'and': '&&', 'or': '||'}.get(sign, sign) } {js(b)})"
    raise ValueError(x)


def program(x: list) -> str:
    """The JavaScript of a player. All numbers to remember are worked out from the old ones before any changes."""
    *memory, act = x[1:]
    new = ", ".join(f"m{k}: {js(m)}" for k, m in enumerate(memory))
    return f"{HEAD}function act(s, notes) {{\n  Object.assign(notes, {{ {new} }});\n  return {js(act)};\n}}\nmodule.exports = {{ act }};\n"  # fmt: skip


def chunks(x: list, sources: dict) -> list[dict]:
    """The largest branches of a tree that others have, with who has them. `sources` maps a name to the shown branches of a tree."""
    text = show(x)
    has = [k for k, some in sources.items() if text in some]
    if has or not parts(x):
        return [dict(branch=text, of=has)]
    return [dict(branch=f"({x[0]} ...)", of=[]), *(c for k, _ in parts(x) for c in chunks(x[k], sources))]  # fmt: skip


def branches(x: list) -> list[str]:
    """Every different branch, shown, and the whole."""
    return list(dict.fromkeys([show(x), *(show(w[1]) for w in walk(x))]))


def manual(facts: Facts) -> str:
    """The language for a reader: every block, and every fact with what it can be."""
    names = {"s": "the position", "a": "an action", "m": "a move of the opponent in front", "i": "one of our Pokémon", "j": "one of theirs that was seen",
             "me": "ours in front", "foe": "theirs in front", "to": "the one that a switch `a` brings in"}  # fmt: skip
    out = ["A branch is a number, a fact, or a block in brackets: (block part part ...). Blocks and the kinds of their parts:", ""]  # fmt: skip
    out += [f"- ({b} {' '.join(f'<{k}>' for k in want)}) gives <{k_}>" for b, (k_, want) in PLAIN.items()]  # fmt: skip
    out += [f"- ({b} v <{want}>) gives <{k}>, looking over everything that v stands for" for b, (k, want) in OVER.items()]  # fmt: skip
    out += ["- (best <number>) gives <action>: the action `a` with the largest number. Those with equal numbers take turns", "- memory[0] and memory[1] are numbers that the program worked out at this choice, from the position and from their old values"]  # fmt: skip
    out += ["", "v is one of " + ", ".join(f"`{v}` ({names[v]})" for v in LISTS) + ". `to` needs `a`.",
            "`give[x,y]`, `take[x,y]` and `faster[x,y]` have x from me, to, i and y from foe, j.", ""]  # fmt: skip
    for v, name in names.items():
        some = []
        for (w, k), x in facts.known.items():
            if w == v:
                some.append(k + (f" (divided by {x['size']:g})" if x.get("size", 1) != 1 else " (yes or no)" if x["kind"] == YES else f"={'|'.join(x['words'])} (yes or no)" if x["kind"] == "word" else ""))  # fmt: skip
        out.append(f"- `{v}.`, {name}: {', '.join(sorted(some))}")
    return "\n".join(out)


def parse(text: str, facts: Facts) -> list:
    """The branch that `show` would show like this. Raises ValueError for anything that is not one."""
    words = text.replace("(", " ( ").replace(")", " ) ").split()

    def leaf(x: str) -> list:
        if x[:6] == "memory" and x[6:] in [f"[{k}]" for k in range(MEMORY)]:
            return ["memory", int(x[7])]
        name, _, rest = x.partition("[")
        if name in TABLES:
            row, _, column = rest.rstrip("]").partition(",")
            if row in ROWS and column in COLUMNS:
                return [name, row, column]
        try:
            value = float(x)
        except ValueError:
            v, _, k = x.partition(".")
            k, _, word = k.partition("=")
            fact = facts.known.get((v, k))
            if not fact or v not in PLACES or (fact["kind"] == "word") != bool(word) or word and word not in fact["words"]:  # fmt: skip
                raise ValueError(f"unknown: {x}") from None
            return ["is", v, k, word] if word else ["fact", v, k, *([fact["size"]] if fact["kind"] == NUM else [])]  # fmt: skip
        if not np.isfinite(value) or abs(value) > 1e6:
            raise ValueError(f"no usable number: {x}")
        return ["number", value]

    def branch() -> list:
        if not words:
            raise ValueError("a bracket is not closed")
        x = words.pop(0)
        if x != "(":
            return leaf(x)
        block = words.pop(0) if words else ""
        if block not in PLAIN and block not in OVER and block != "best":
            raise ValueError(f"unknown block: {block}")
        out: list = [block]
        if block in OVER:
            out.append(words.pop(0) if words else "")
            if out[1] not in LISTS:
                raise ValueError(f"unknown variable: {out[1]}")
        want = PLAIN[block][1] if block in PLAIN else (OVER[block][1],) if block in OVER else (NUM,)
        for k in want:
            out.append(y := branch())
            if kind(y) != k:
                raise ValueError(f"{show(y)} is a {kind(y)}, not a {k}")
        if not words or words.pop(0) != ")":
            raise ValueError(f"too many or too few parts in ({block} ...)")
        return out

    tree = branch()
    if words:
        raise ValueError("text after the branch")
    return tree


def read(reply: str, want: str, scope: tuple, facts: Facts) -> tuple[list[list], list[str]]:
    """The branches in a reply, one per line after `BRANCH:`, and what was wrong with the others."""
    good, faults = [], []
    for line in reply.split("\n"):
        if not line.strip().startswith("BRANCH:"):
            continue
        text = line.split("BRANCH:", 1)[1].strip().strip("`")
        try:
            x = parse(text, facts)
            if kind(x) != want:
                raise ValueError(f"it is a {kind(x)}, not a {want}")
            if not sound(x):
                raise ValueError("a block looks over a list without using its variable")
            if out := free(x) - {*scope}:
                raise ValueError(f"not known in this place: {', '.join(sorted(out))}")
            if size(x) > MOST // 2:
                raise ValueError("too long")
            good.append(x)
        except ValueError as e:
            faults.append(f"{text}: {e}")
    return good, faults
