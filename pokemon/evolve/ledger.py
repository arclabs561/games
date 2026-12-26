"""What a run has learnt so far, added up for a language model: past edits by place and kind, and choices by situation.

python -m pokemon.evolve.ledger RUN [LINE]   (also what each source of edits gained and cost)

Single results are mostly luck, so the ledger shows sums with their errors. Which sums to show was tested on two runs
that edited the same program apart from each other: what one run found on a line, and with a kind of edit, foretold
the other run's results (experiments/plans/P132.md).
"""

import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

# A group needs this many results before it is worth a line.
FEW = 4
# So many ideas from conversations are shown, the clearest results first in line. The list would else grow with every cycle.
IDEAS = 24
NUMBER = re.compile(r"\d*\.?\d+")
# Two ideas are one if their words agree this much, and ideas that change the same line of code need less. On 121 ideas
# of one run this gave 43 groups, and reading the largest ones found few strays.
ALIKE, SAME_LINE = 0.3, 0.25


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open()] if path.exists() else []


def shapes(source: str) -> list[tuple[str, int]]:
    """Each line of code without its numbers, so that it is still known after they were tuned.

    Lines that then look alike are told apart by their order.
    """
    out: list = []
    seen: dict = defaultdict(int)
    for text in source.split("\n"):
        x = NUMBER.sub("#", text).strip()
        out.append((x, seen[x]))
        seen[x] += 1
    return out


def pooled(some: list[dict]) -> tuple[float, float]:
    """The mean effect of a group of edits, and its error. The edits themselves differ by about one point."""
    m, w = np.array([x["m"] for x in some]), np.array([1 / (x["s"] ** 2 + 1) for x in some])
    return float((m * w).sum() / w.sum()), float(w.sum() ** -0.5)


def together(tries: list[dict]) -> tuple[float, float]:
    """The mean effect of one idea tried several times, and its error.

    Tries of one cycle met the same battles, so more of them make it no surer.
    """
    by = defaultdict(list)
    for x in tries:
        by[x.get("cycle")].append(x)
    m, s = (np.array([np.mean([x[k] for x in some]) for some in by.values()]) for k in "ms")
    w = 1 / np.maximum(s, 1e-3) ** 2
    return float((m * w).sum() / w.sum()), float(w.sum() ** -0.5)


def changed(replace: list) -> set[str]:
    """The lines of code that an edit takes away or alters, without their numbers."""
    out = set()
    for old, new in replace:
        a, b = ({NUMBER.sub("#", x).strip() for x in t.split("\n")} for t in (old, new))
        out |= {x for x in a - b if len(x) > 8}
    return out


def alike(ideas: list[dict]) -> list[list[dict]]:
    """Ideas grouped by what they say and which lines they change. A model often has one idea again in other words."""
    n = len(ideas)
    if not n:
        return []
    said = [{w[:6] for w in re.findall(r"\w+", x["idea"].lower())} for x in ideas]
    often = Counter(w for x in said for w in x)
    place = {w: k for k, w in enumerate(often)}
    words = np.zeros((n, len(place) + 1))
    for row, x in zip(words, said, strict=True):
        for w in x:
            row[place[w]] = np.log((n + 1) / often[w])
    words /= np.linalg.norm(words, axis=1, keepdims=True) + 1e-9
    at = [x["at"] for x in ideas]
    near = words @ words.T + SAME_LINE * np.array([[bool(a & b) for b in at] for a in at])
    # Join the two groups that agree most on average, until none agree enough.
    groups, count = [[x] for x in ideas], np.ones(n)
    np.fill_diagonal(near, -np.inf)
    while True:
        i, j = sorted(np.unravel_index(np.argmax(near / np.outer(count, count)), near.shape))
        if near[i, j] < ALIKE * count[i] * count[j]:
            return [x for x in groups if x]
        near[i] += near[j]
        near[:, i] = near[i]
        near[i, i], near[j], near[:, j] = -np.inf, -np.inf, -np.inf
        groups[i] += groups[j]
        groups[j] = []
        count[i] += count[j]


def sides(some: list[dict]) -> str:
    good, bad = (sum(k * x["m"] > 2 * x["s"] for x in some) for k in (1, -1))
    return f"{len(some)} | {good} | {bad} | {len(some) - good - bad}"


def edits(run: Path, line: str, now: str) -> tuple[dict, str]:
    """The history of one line of programs: notes for lines of its current program `now`, by number, and the rest in words."""
    log = [x for x in rows(run / "log.jsonl") if x["line"] == line]
    leader = {x["cycle"]: x["leader"] for x in log}
    past = [
        x
        for x in rows(run / "edits.jsonl")
        if x["line"] == line and x["cycle"] in leader and not x.get("crashed")
    ]
    # An edit that stays in the bank is judged again each cycle. Its last estimate holds all of its results.
    texts = {c: (run / f"players/{p}.js").read_text() for c, p in leader.items()}
    known = {c: shapes(t) for c, t in texts.items()}
    last: dict = {}
    for x in past:
        source = texts[x["cycle"]]
        x["at"] = {known[x["cycle"]][source.count("\n", 0, a)] for a, *_ in x["edit"]}
        last[json.dumps([sorted(x["at"]), x["did"][0] | dict(line=0), [new for *_, new in x["edit"]]])] = x  # fmt: skip
    past = list(last.values())
    at = defaultdict(list)
    # A tuned edit moves numbers all over the program, so it says nothing about one place.
    for x in past:
        for k in x["at"] if x["did"][0]["edit"] != "tuned" else ():
            at[k].append(x)
    notes = {}
    for n, k in enumerate(shapes(now), 1):
        if len(at[k]) >= FEW:
            m, e = pooled(at[k])
            if abs(m) > 2 * e:
                notes[n] = f"{len(at[k])} edits, {m:+.1f} ± {e:.1f}"
    out = []
    for x in log[-8:]:
        if "gain" in x:
            what = "It now leads." if x["won"] else "It was not kept."
            out.append(f"- Round {x['cycle']}: {len(x['taken'])} edits together, expected {x['hoped']:+.1f}, gained {x['gain']:+.1f} ± {x['gain_error']:.1f} in new battles. {what}")  # fmt: skip
        else:
            out.append(f"- Round {x['cycle']}: no edit looked good enough.")
    # A verdict from new battles counts more than one from a conversation, so an idea with both is listed by the first.
    ideas = [x | dict(idea=x["did"][0]["idea"], at={t for t, _ in x["at"]},
                      how="now in the program" if x["taken"] and leader_won(log, x) else "judged in new battles")
             for x in past if x["did"][0].get("idea")]  # fmt: skip
    done = {x["idea"] for x in ideas}
    ideas += [x | dict(at=changed(x.get("replace") or []), how="tried in a conversation")
              for x in rows(run / "talks.jsonl") if x["line"] == line and x.get("s") and x["idea"] not in done]  # fmt: skip
    groups = [(*together(x), x) for x in alike(ideas)]
    groups.sort(
        key=lambda x: (all(y["how"] == "tried in a conversation" for y in x[2]), -abs(x[0]) / x[1])
    )
    firm = sum(any(y["how"] != "tried in a conversation" for y in x[2]) for x in groups)
    shown, rest = groups[: firm + IDEAS], groups[firm + IDEAS :]
    if shown:
        out += ["", "Ideas a language model had before. One idea in several wordings has one line, with its mean gain:", ""]  # fmt: skip
    for m, e, some in sorted(shown, key=lambda x: -x[0]):
        top = max(some, key=lambda x: (x["how"] == "now in the program", x["m"]))
        many = f"tried {len(some)} times, best {top['m']:+.1f}, " if len(some) > 1 else ""
        low = min(some, key=lambda x: x["m"])
        # Where one wording clearly beat another, the difference between the two is the lesson.
        clear = top["m"] - low["m"] > 3 * (top["s"] ** 2 + low["s"] ** 2) ** 0.5
        worst = f" But worst {low['m']:+.1f}: {low['idea']}" if clear else ""
        out.append(f"- {m:+.1f} ± {e:.1f}, {many}{top['how']}: {top['idea']}{worst}")
    if rest:
        out.append(f"- {len(rest)} more from conversations made no clear difference.")
    made, gone = origins(lineage(run, line, now))
    for n, old in made.items():
        notes[n] = "; ".join(
            [f"evolution made this from: {old}", *([notes[n]] if n in notes else [])]
        )
    if gone:
        out += ["", "Lines that evolution took out of the program, because it won more without them or just as much:", ""]  # fmt: skip
        out += [f"- `{x}`" for x in gone[-12:]]
    return notes, "\n".join(out).strip()


def origins(programs: list[str]) -> tuple[dict, list[str]]:
    """The lines of the last program that edits rewrote on the way from the first, by number, each with what stood there
    at first, and the lines that went. Changes of numbers alone are left out.

    A model that reads only the last program takes such lines for slips and mends them, and mostly loses by it.
    """
    lines = [[x.strip() for x in t.split("\n") if x.strip()] for t in programs]
    was, gone = [None] * len(lines[0]), []
    for a, b in zip(lines, lines[1:], strict=False):
        new: list = [None] * len(b)
        for tag, i, j, k, m in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag == "equal":
                new[k:m] = was[i:j]
                continue
            # Old and new lines that agree most belong together, if they agree at all.
            near = [(SequenceMatcher(None, a[x], b[y], autojunk=False).ratio(), x, y) for x in range(i, j) for y in range(k, m)]  # fmt: skip
            pairs: dict = {}
            for agree, x, y in sorted(near, reverse=True):
                if agree > 0.5 and x not in pairs and y not in pairs.values():
                    pairs[x] = y
            for x in range(i, j):
                old = was[x] or a[x]
                if x not in pairs:
                    gone.append(old)
                elif NUMBER.sub("#", old) != NUMBER.sub("#", b[pairs[x]]):
                    new[pairs[x]] = old
        was = new
    # The numbers of the lines as they stand in the text, with its empty lines.
    at = [n for n, x in enumerate(programs[-1].split("\n"), 1) if x.strip()]
    here = set(lines[-1])
    return {n: x for n, x in zip(at, was, strict=True) if x}, [
        x for x in gone if x not in here and len(x) > 8
    ]


def lineage(run: Path, line: str, now: str) -> list[str]:
    """The programs of one line in order, from `before-LINE.js` if the run has one, to `now`."""
    log = [x for x in rows(run / "log.jsonl") if x["line"] == line]
    before = run / f"before-{line}.js"
    files = [
        *([before] if before.exists() else []),
        *(run / f"players/{x['leader']}.js" for x in log),
    ]
    return [*(f.read_text() for f in files), now]


def leader_won(log: list[dict], x: dict) -> bool:
    return any(k["cycle"] == x["cycle"] and k["won"] for k in log)


SITUATIONS = dict(
    always="in all positions",
    kill="you can probably knock the foe out now",
    danger="the foe can probably knock you out now",
    first="you are faster",
    ahead="you have more HP left in total",
    behind="you have less HP left in total",
    weak="your active Pokémon is below a third of its HP",
    boosted="the foe has raised its stats",
    late="at most two of yours are left",
)


def choices(facts: list[dict], battles: int, a: object, b: object) -> str:
    """Where two programs part, and which one's choice wins more, by what they chose and by situation.

    `facts` has one row for each battle in which they part: what each chose, the situation, and the gap in win rate from
    there on, a's minus b's. Every such battle counts, so nothing here is picked for its size.
    """
    if not facts:
        return f"# {a} against {b}\n\nThey never chose differently in {battles} battles.\n"
    gap = 100 * np.array([x["gap"] for x in facts])
    groups = [("situation", text, [bool(k == "always" or x["state"].get(k)) for x in facts]) for k, text in SITUATIONS.items()]  # fmt: skip
    pairs = sorted({(x["a"], x["b"]) for x in facts})
    groups += [("choice", f"{a} would {p}, {b} would {q}", [(x["a"], x["b"]) == (p, q) for x in facts]) for p, q in pairs]  # fmt: skip
    table = []
    for kind, text, inside in groups:
        g = gap[inside]
        if len(g) >= 2 * FEW:
            table.append((kind, text, len(g), g.mean(), g.std(ddof=1) / len(g) ** 0.5))
    out = [f"# {a} against {b}", "",
           f"They part in {len(gap)} of {battles} battles. Each position was played on with both. The gap is how much more {a}'s choice won than",
           f"{b}'s, in points, with one standard error. The last column is what that group adds to {a}'s lead over all battles.",
           f"{len(table)} groups were looked at, so one or two gaps of twice their error are expected by luck.", "",
           "| group | battles | gap | adds |", "|---|---|---|---|"]  # fmt: skip
    for _, text, n, m, e in sorted(table, key=lambda x: (x[0] != "situation", -abs(x[2] * x[3]))):
        out.append(f"| {text} | {n} | {m:+.0f} ± {e:.0f} | {n * m / battles:+.1f} |")
    return "\n".join(out) + "\n"


def swaps(facts: list[dict], most: int = 8) -> str:
    """What came of choosing one kind of action where the leader chose another, over all edits that did so.

    `facts` has one row for each battle that an edit changed. Many edits change the same battle, so whole
    contests are resampled for the errors, by adding up each contest first.
    """
    groups: dict = defaultdict(lambda: defaultdict(list))
    for x in facts:
        for k in SITUATIONS:
            if k == "always" or x["state"].get(k):
                groups[k, x["a"], x["b"]][x["contest"]].append(100 * x["gap"])
    table = []
    for (k, a, b), by in groups.items():
        if len(by) >= 5 * FEW:
            total, n = (np.array([f(v) for v in by.values()]) for f in (sum, len))
            m = total.sum() / n.sum()
            e = float(((total - m * n) ** 2).sum() ** 0.5 / n.sum())
            if abs(m) > 1.5 * e:
                table.append((m, e, int(n.sum()), k, a, b))
    if not table:
        return ""
    table.sort(key=lambda x: x[0] / x[1])
    picked = table if len(table) <= 2 * most else table[-most:] + table[:most]
    out = ["| situation | the program would | an edit made it | changed battles | gain |", "|---|---|---|---|---|"]  # fmt: skip
    for m, e, n, k, a, b in sorted(picked, key=lambda x: -x[0] / x[1]):
        a = f"{a} differently" if a == b else a
        out.append(f"| {SITUATIONS[k]} | {b} | {a} | {n} | {m:+.0f} ± {e:.0f} |")
    return "\n".join(out) + "\n"


def totals(run: Path) -> list[dict]:
    """What each source of edits gave to the leaders, and what it cost.

    The gain is what the edits added in their retest, so only edits that passed count and it is a little too high.
    Judging a bank is shared out by the number of edits from each source.
    """
    log = {(x["cycle"], x["line"]): x for x in rows(run / "log.jsonl")}
    spent = [x for x in rows(run / "costs.jsonl") if (x["cycle"], x["line"]) in log]
    past = [x for x in rows(run / "edits.jsonl") if (x["cycle"], x["line"]) in log]
    kinds = {"model": "talk", "tuned": "tune", "part": "part", "bundle": "bundle"}
    banks: dict = defaultdict(list)
    for x in past:
        x["part"] = kinds.get(x["did"][0]["edit"], "random")
        banks[x["cycle"], x["line"]].append(x)
    judged = {(x["cycle"], x["line"]): x["cpu"] for x in spent if x["part"] == "bank"}
    out = []
    for part, name in (
        ("talk", "language model"),
        ("tune", "tuning"),
        ("part", "parts of edits"),
        ("bundle", "bundles that nearly won"),
        ("random", "random edits"),
    ):
        mine = [x for x in past if x["part"] == part]
        good = [x for x in mine if x["taken"] and log[x["cycle"], x["line"]]["won"]]
        cpu = sum(x["cpu"] for x in spent if x["part"] == part)
        cpu += sum(c * np.mean([x["part"] == part for x in banks[k]]) for k, c in judged.items() if banks[k])  # fmt: skip
        gain, error = sum(x["m"] for x in good), sum(x["s"] ** 2 for x in good) ** 0.5
        tokens = sum(x.get("output_tokens", 0) for x in spent if x["part"] == part)
        out.append(dict(name=name, judged=len(mine), joined=len(good), gain=gain, error=error, hours=cpu / 3600, tokens=tokens))  # fmt: skip
    return out


def sources(run: Path) -> str:
    """The totals as a table."""
    out = ["source | edits judged | joined a leader | points gained | processor hours | tokens written", "---|---|---|---|---|---"]  # fmt: skip
    for x in totals(run):
        out.append(f"{x['name']} | {x['judged']} | {x['joined']} | {x['gain']:+.2f} ± {x['error']:.2f} | {x['hours']:.1f} | {x['tokens']}")  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    run = Path(sys.argv[1])
    print(sources(run), end="\n\n")
    log = rows(run / "log.jsonl")
    for name in sys.argv[2:] or sorted({x["line"] for x in log}):
        newest = [x["new"] for x in log if x["line"] == name][-1]
        print(*edits(run, name, (run / f"players/{newest}.js").read_text()), sep="\n\n")
