"""Players as trees of small blocks, grown at random.

A tree is a nested list, [block, part, ...], and every part has a kind: a number, a yes or no, or an action. Nothing here says how to play. The blocks are arithmetic,
comparisons, conditions, two numbers remembered from turn to turn, and looking over the actions, the opponent's moves and the Pokémon of both sides. The game asks a
player two things: what to do, and whom to send in after a faint (`s.forced`). A player has a branch for each, so that each can be mated and changed alone. The facts are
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
# A player can also be a program that somebody wrote: this and the text. It is a tree of one leaf, which `author.py` makes and which has no places to change here.
CODE = "code"
# The place of the branch that sends in, after those of the memory and of the action, and what its scope has beside the variables.
SENDS, FORCED = MEMORY + 2, "forced"
CHANGES = ("replace", "delete", "wrap", "copy", "nudge")
# How deep a fresh branch may grow, and the most blocks of a program.
DEEP, MOST = 4, 150
# With half of the draws by what facts tell, 18 of 140 random players won at least 40% against a plain hard hitter, instead of 3.
TOLD = 0.5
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


def told(battles: list[list[dict]]) -> dict:
    """How many bits each fact of an action tells about the health won or lost two choices later, where `picked` was chosen without looking.

    As the choices were arbitrary, a fact cannot look good only because good players like it. Nobody has to say which facts matter.
    """
    lead = lambda s: sum(x["hp"] for x in s["mine"]) - sum(x["hp"] for x in s["foes"]) - s["unseen"]  # noqa: E731  # fmt: skip
    seen: dict = {"a": [], "to": [], FORCED: []}
    for battle in battles:
        for s, then in zip(battle, battle[2:], strict=False):
            a = s["actions"][s["picked"]]
            if len(s["actions"]) > 1:
                came = lead(then) - lead(s)
                if not s["forced"]:
                    seen["a"].append((came, dict(Facts.flat(a))))
                if "to" in a:
                    seen[FORCED if s["forced"] else "to"].append((came, dict(Facts.flat(s["mine"][a["to"]]))))  # fmt: skip
    out = {}
    for v, rows in seen.items():
        for k in sorted({k for _, r in rows for k in r}):
            # Only among actions that have it. Otherwise each fact of a move also tells that it is no switch.
            some = [(x, r[k]) for x, r in rows if k in r]
            after, fact = quarters([x for x, _ in some]), quarters([x for _, x in some])
            table = np.zeros((max(fact) + 1, max(after) + 1))
            np.add.at(table, (fact, after), 1)
            p, both = table / len(some), table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / len(some) ** 2  # fmt: skip
            bits = float(np.sum(p[p > 0] * np.log2(p[p > 0] / both[p > 0])))
            # What a fact seems to tell by luck alone.
            luck = (len({*fact}) - 1) * (len({*after}) - 1) / 2 / len(some) / np.log(2)
            out[v, k] = max(0.0, bits - luck) * len(some) / len(seen[FORCED if v == FORCED else "a"])  # fmt: skip
    return out


def quarters(values: list) -> list[int]:
    """Numbers as the quarter that they fall into, and other values as they are, all numbered from 0."""
    numbers = [x for x in values if isinstance(x, int | float) and not isinstance(x, bool)]
    cuts = np.unique(np.quantile(numbers, [0.25, 0.5, 0.75])) if numbers else []
    names = [str(np.searchsorted(cuts, x)) if isinstance(x, int | float) and not isinstance(x, bool) else f"{x}" for x in values]  # fmt: skip
    at = {x: k for k, x in enumerate(sorted({*names}))}
    return [at[x] for x in names]


class Facts:
    """The fields of positions: numbers with their usual size, yes or no, and words with their values. A field is drawn as often as it makes a difference, which is
    counted on its own for the choices after a faint (`often_forced`).

    With `told`, the share TOLD of the draws among the facts of an action goes to those that tell what comes of it.
    """

    def __init__(self, positions: list[dict], told: dict | None = None):
        seen: dict = defaultdict(list)
        for s in positions:
            comes = [s["mine"][x["to"]] for x in s["actions"] if "to" in x]
            groups = {"s": [s], "a": s["actions"], "m": s["foeMoves"], "i": s["mine"], "j": s["foes"],
                      "me": [s["mine"][s["active"]]], "foe": s["foes"][s["foeActive"]:][:1], "to": comes}  # fmt: skip
            for v, some in groups.items():
                rows = [dict(self.flat(x)) for x in some]
                for k in {k for r in rows for k in r}:
                    seen[v, k].append(([r.get(k) for r in rows], s["forced"]))
        self.known: dict = {}
        asked = Counter(bool(s["forced"]) for s in positions)
        for (v, k), rows in sorted(seen.items()):
            groups = [g for g, _ in rows]
            values = [x for g in groups for x in g if x is not None]
            kinds = {type(x) for x in values}
            often, forced = (self.differs(v, [g for g, f in rows if bool(f) == which]) / max(asked[which], 1) for which in (False, True))  # fmt: skip
            # What can be looked up about a Pokémon or a move is for players that are code. Trees have not been tried with it.
            if k in ("type", "power") or k.startswith("base."):
                continue
            if not often + forced or k == "to" or v == "s" and k in ("active", "foeActive"):
                continue
            fact: dict = dict(often=often, often_forced=forced)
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
        for often, name, of in (("often", "bits", ("a", "to")), ("often_forced", "bits_forced", ("to",))):  # fmt: skip
            some = {k: x for k, x in self.known.items() if k[0] in of}
            bits = {k: (told or {}).get(k if often == "often" else (FORCED, k[1]), 0) for k in some}
            if any(bits.values()):
                scale = sum(x[often] for x in some.values()) / sum(bits.values())
                for k, x in some.items():
                    x |= {often: (1 - TOLD) * x[often] + TOLD * scale * bits[k], name: round(bits[k], 4)}  # fmt: skip

    @staticmethod
    def differs(v: str, groups: list[list]) -> float:
        """In how many positions it differs: within one, or for what there is only one of, how many are not as usual."""
        if v in ("s", "me", "foe"):
            values = [str(x) for g in groups for x in g if x is not None]
            return len(groups) * (1 - Counter(values).most_common(1)[0][1] / len(values)) if values else 0.0  # fmt: skip
        return float(sum(len({*map(str, g)}) > 1 for g in groups))

    @staticmethod
    def flat(x: dict, name: str = ""):
        for k, v in x.items():
            if isinstance(v, dict):
                yield from Facts.flat(v, f"{name}{k}.")
            elif not isinstance(v, list):
                yield name + k, v

    def draw(self, rng, kind: str, scope: tuple) -> list:
        """A fact of a kind about something in scope: a number, or a yes or no, which may be about a word."""
        some, often, which = [], [], "often_forced" if FORCED in scope else "often"
        for v in ("s", "me", "foe", *scope, *(("to",) if "a" in scope else ())):
            for (w, k), x in self.known.items():
                if w == v and (x["kind"] == kind or kind == YES and x["kind"] == "word"):
                    some.append((v, k, x))
                    often.append(max(x[which], 0.02) if x[which] else 0)
        if kind == NUM:
            for t in TABLES:
                for row in ("me", *(("to",) if "a" in scope else ()), *(("i",) if "i" in scope else ())):  # fmt: skip
                    for column in ("foe", *(("j",) if "j" in scope else ())):
                        some.append((t, row, column))
                        often.append(1)
        # In few recorded positions there may be nothing that differs.
        weights = np.array(often if any(often) else [1] * len(often), float)
        x = some[rng.choice(len(some), p=weights / weights.sum())]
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
    return ACT if x[0] == "best" else (PLAIN.get(x[0]) or OVER.get(x[0]))[0]  # ty: ignore[not-subscriptable]


def parts(x: list) -> list[tuple[int, tuple]]:
    """The places of the parts of a block, each with the variables that it brings into scope."""
    if x[0] in OVER:
        return [(2, (x[1],))]
    if x[0] == "best":
        return [(1, ("a",))]
    if x[0] == "player":
        return [*((k, ()) for k in range(1, SENDS)), (SENDS, (FORCED,))]
    return [(k, ()) for k in range(1, len(x))] if x[0] in PLAIN else []


def walk(x: list, scope: tuple = (), at: tuple = ()):
    """Every branch with its place and the variables in scope there. The root itself is no branch."""
    for k, new in parts(x):
        yield (*at, k), x[k], scope + new
        yield from walk(x[k], scope + new, (*at, k))


def given(x: list, at: tuple) -> list[str]:
    """What holds whenever the place is worked out, from the conditions above it."""
    out = [f"s.forced is {'true' if at[0] == SENDS else 'false'}"] if x[0] == "player" and at[0] > MEMORY else []  # fmt: skip
    for k in at:
        if x[0] in ("when", "if") and k > 1 or x[0] in ("and", "or") and k > 1:
            out.append(f"{show(x[1])} is {'true' if (k == 2) == (x[0] != 'or') else 'false'}")
        x = x[k]
    return out


def put(x: list, at: tuple, new: list) -> list:
    out = copy.deepcopy(x)
    spot = out
    for k in at[:-1]:
        spot = spot[k]
    spot[at[-1]] = copy.deepcopy(new)
    return out


def size(x: list) -> int:
    """How many blocks, or lines of code."""
    if x[0] == CODE:
        return sum(1 for line in x[1].splitlines() if line.strip())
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


def truth(x: list, known: dict) -> bool | None:
    """What a condition is sure to be, or None for either."""
    if x[0] == "not":
        t = truth(x[1], known)
        return None if t is None else not t
    if x[0] == "<":
        if x[1] == x[2]:  # also false of NaN
            return False
        if x[1][0] == x[2][0] == "number":
            return x[1][1] < x[2][1]
    return known.get(json.dumps(x), (None,))[0]


def learn(known: dict, x: list, value: bool) -> dict:
    """What is known once a condition has a value, each with the variables it speaks of."""
    known = {**known, json.dumps(x): (value, free(x))}
    if x[0] == "not":
        return learn(known, x[1], not value)
    if x[0] == ("and" if value else "or"):
        return learn(learn(known, x[1], value), x[2], value)
    return known


def shorter(x: list, known: dict) -> list:
    match x[0]:
        case "if" | "when":
            c = shorter(x[1], known)
            if (t := truth(c, known)) is not None:
                return shorter(x[2 if t else 3], known)
            a, b = shorter(x[2], learn(known, c, True)), shorter(x[3], learn(known, c, False))
            return a if a == b else [x[0], c, a, b]
        case "and" | "or":
            stop = x[0] == "or"  # the value of one part that settles the whole
            p = shorter(x[1], known)
            then = learn(known, p, not stop)
            q = shorter(x[2], then)
            if truth(p, known) is (not stop):
                return q
            if truth(p, known) is stop or truth(q, then) is (not stop) or p == q:
                return p
            # q was shortened as if p had not settled it, so only what holds without that counts here.
            return q if truth(q, known) is stop else [x[0], p, q]
    out = list(x)
    for k, new in parts(x):
        if x[0] == "player":
            out[k] = shorter(x[k], known if k <= MEMORY else learn(known, ["fact", "s", FORCED], k == SENDS))  # fmt: skip
            continue
        # Inside a list its variable means something else, so what was known of it is forgotten.
        out[k] = shorter(x[k], {c: w for c, w in known.items() if not w[1] & {*new}})
        if new and new[0] not in free(out[k]):
            out[k] = x[k]  # keeps the tree `sound`
    match out:
        case ["not", ["not", a]]:
            return a
        case ["+" | "-" | "*" as sign, ["number", a], ["number", b]]:
            # Python and JavaScript round these alike. A number that could not be read back is left unworked.
            v = a + b if sign == "+" else a - b if sign == "-" else a * b
            return ["number", v] if abs(v) <= 1e6 else out
        # A leaf is finite; a sum or product may not be, and then the difference is no number.
        case ["-", a, b] if a == b and not parts(a):
            return ["number", 0.0]
    return out


def simplify(x: list) -> list:
    """The same player, or branch, without what can never matter: equal in every position, ties and memory included."""
    while (new := shorter(x, {})) != x:
        x = new
    return copy.deepcopy(x)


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
        return ["player", *(["number", 0.0] for _ in range(MEMORY)), self.grow(ACT), self.grow(ACT, (FORCED,))]  # fmt: skip

    def mutate(self, x: list, weights: dict | None = None) -> tuple[list, dict]:
        """One change, and what it was. `weights` says how likely each kind is."""
        p = np.array([(weights or {}).get(k, 1.0) for k in CHANGES])
        for _ in range(50):
            how = str(self.rng.choice(CHANGES, p=p / p.sum()))
            # Both questions are as likely to get the change, however long their branches are.
            sends = self.rng.random() < 0.5
            # What nobody reads is left alone: a change there would change nothing.
            read = {w[1][1] for w in walk(x) if w[1][0] == "memory"}
            some = [w for w in walk(x) if (how != "nudge" or w[1][0] == "number") and (w[0][0] == SENDS) == sends and (w[0][0] > MEMORY or w[0][0] - 1 in read)]  # fmt: skip
            if not some:
                continue
            at, old, scope = self.pick(some)
            new = getattr(self, how)(x, old, scope)
            if new is None or new == old:
                continue
            child = put(x, at, new)
            if size(child) <= MOST and sound(child):
                return child, dict(kind=how, at=[*at], old=show(old), new=show(new))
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

        def join(x, y, at=()):
            same = x[0] == y[0] and [k for k, _ in parts(x)] == [k for k, _ in parts(y)]
            if x == y or same and parts(x) and (x[0] not in OVER or x[1] == y[1]):
                return x if x == y else [join(x[k], y[k], (*at, k)) if k in dict(parts(x)) else x[k] for k in range(len(x))]  # fmt: skip
            taken = bool(self.rng.random() < 0.5)
            genes.append(
                dict(at=[*at], old=show(x), new=show(y), fate="taken" if taken else "left")
            )
            return y if taken else x

        child = copy.deepcopy(join(a, b))
        return (child, genes) if size(child) <= MOST and sound(child) else (copy.deepcopy(a), [])


def show(x: list) -> str:
    """A branch in brackets, for reading."""
    if x[0] == CODE:
        return x[1]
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
            if not more:
                return f"({field} === true)"
            return f"n({field})" if more[0] == 1 else f"(n({field}) / {more[0]})"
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
    if x[0] == CODE:
        return x[1]
    *memory, act, sends = x[1:]
    new = ", ".join(f"m{k}: {js(m)}" for k, m in enumerate(memory))
    return f"{HEAD}function act(s, notes) {{\n  Object.assign(notes, {{ {new} }});\n  return s.forced ? {js(sends)} : {js(act)};\n}}\nmodule.exports = {{ act }};\n"  # fmt: skip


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
