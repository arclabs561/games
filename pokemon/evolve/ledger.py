"""What a run has learnt so far, added up for a language model: past edits by place and kind, and choices by situation.

python -m pokemon.evolve.ledger RUN [LINE]   (also what each source of edits gained and cost)

Single results are mostly luck, so the ledger shows sums with their errors. Which sums to show was tested on two runs
that edited the same program apart from each other: what one run found on a line, and with a kind of edit, foretold
the other run's results (experiments/plans/P132.md).
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# A group needs this many results before it is worth a line.
FEW = 4
# So many ideas from conversations are shown, the clearest results first in line. The list would else grow with every cycle.
IDEAS = 24
NUMBER = re.compile(r"\d*\.?\d+")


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
    # Ideas with a verdict from new battles come first. The others were only tried in a conversation.
    ideas = [(x["m"], x["s"], x["did"][0], "now in the program" if x["taken"] and leader_won(log, x) else "judged in new battles") for x in past if x["did"][0].get("idea")]  # fmt: skip
    done = {d["idea"] for _, _, d, _ in ideas}
    talked = [(x["m"], x["s"], x, "tried in a conversation") for x in rows(run / "talks.jsonl")
              if x["line"] == line and x.get("s") and x["idea"] not in done]  # fmt: skip
    ideas += sorted(talked, key=lambda x: -abs(x[0]) / x[1])[:IDEAS]
    if ideas:
        out += ["", "Ideas a language model had before:", ""]
        out += [f"- {m:+.1f} ± {e:.1f}, {how}: {d['idea']}" for m, e, d, how in sorted(ideas, key=lambda x: -x[0])]  # fmt: skip
    if len(talked) > IDEAS:
        out.append(f"- {len(talked) - IDEAS} more from conversations made no clear difference.")
    return notes, "\n".join(out).strip()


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
    kinds = {"model": "talk", "tuned": "tune", "part": "part"}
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
