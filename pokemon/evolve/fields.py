"""What each field that a program can read really holds, taken from positions of real battles.

`state.md` explains the fields by hand. This adds the type, the range and how often each value occurs, so that a
language model need not guess them.
"""

import json
from collections import Counter, defaultdict

import numpy as np

# Fields by name whose own names are facts, not places: one row for all of them.
STAGES = ("stats", "myStats", "foeStats")
INDEX = dict(mine="[i]", foes="[j]", actions="[k]", foeMoves="[m]")


def positions(x):
    """Every state in a nest of lists."""
    if isinstance(x, dict):
        yield x
    else:
        for y in x:
            yield from positions(y)


def values(state: dict) -> tuple[dict, Counter]:
    """All values by field, and how often the object that could hold the field occurs."""
    found, holders = defaultdict(list), Counter()

    def walk(name: str, x) -> None:
        if isinstance(x, dict):
            holders[name] += 1
            for k, v in x.items():
                stage = name.split(".")[-1] in STAGES
                walk(f"{name}.*" if stage else f"{name}.{k}".lstrip("."), v)
            if name.split(".")[-1] in STAGES:
                found[f"{name}.*"] += []
        elif isinstance(x, list):
            for v in x:
                at = INDEX.get(name, "[]")
                # A move and a switch have different fields.
                kind = f", {v['kind']}" if isinstance(v, dict) and "kind" in v else ""
                walk(name + at.replace("]", kind + "]"), v)
        else:
            found[name].append(x)

    walk("", state)
    return found, holders


def gather(states) -> tuple[dict, Counter, int]:
    found, holders, count = defaultdict(list), Counter(), 0
    for s in positions(states):
        f, h = values(s)
        holders += h
        count += 1
        for k, v in f.items():
            found[k] += v
    return found, holders, count


def number(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def holds(some: list) -> str:
    """The values of one field in words."""
    if all(isinstance(x, bool) for x in some):
        share = sum(some) / len(some)
        return f"true or false, true in {100 * share:.1f}%"
    if all(isinstance(x, int | float) for x in some):
        a = np.array(some, float)
        low, high = np.percentile(a, (25, 75))
        kind = "whole number" if (a == a.round()).all() else "number"
        return f"{kind}, {number(a.min())} to {number(a.max())}, middle half {number(low)} to {number(high)}, not 0 in {100 * (a != 0).mean():.1f}%"  # fmt: skip
    often = Counter(json.dumps(x) for x in some).most_common(8)
    return ", ".join(f"{k} {100 * n / len(some):.0f}%" for k, n in often)


def table(states, of: str = "battles between a recent leader and an old player") -> str:
    """One row for each field."""
    found, holders, count = gather(states)
    out = [f"From {count} positions of {of}:", "", "| Field | Holds |", "|---|---|"]  # fmt: skip
    same = defaultdict(list)
    for name, some in found.items():
        if not some:
            continue
        if len(set(some)) == 1:
            same[json.dumps(some[0])].append(f"`{name}`")
            continue
        text = holds(some)
        owner = name.rpartition(".")[0]
        if "*" not in name and "[]" not in name and len(some) < holders[owner]:
            text += f"; there in {100 * len(some) / holders[owner]:.0f}%, else undefined"
        out.append(f"| `{name}` | {text} |")
    if same:
        out += ["", "Fields that held one value in all of these positions. Another value can still occur, but rarely:", ""]  # fmt: skip
        out += [f"- {value}: {', '.join(names)}" for value, names in same.items()]
    return "\n".join(out)


def brief(states, of: str) -> str:
    """The same with no more than a program needs to handle each field: its kind and range, or its words. How often a value occurs is left out, and fields alike in all are on one line."""
    found, holders, count = gather(states)
    rows: dict = defaultdict(list)
    for name, some in found.items():
        owner, _, field = name.rpartition(".")
        if not some or field == "kind":
            continue
        if field == "*":
            owner, _, field = owner.rpartition(".")
            field += ".*"
        # A Pokémon has the same fields on both sides, and so have the moves of both.
        rows[owner, field] = rows[owner, field] + some
    lines: dict = defaultdict(list)
    for (owner, field), some in rows.items():
        if all(isinstance(x, bool) for x in some):
            text = "true or false"
        elif all(isinstance(x, int | float) for x in some):
            whole = all(float(x).is_integer() for x in some)
            text = f"{number(min(some))} to {number(max(some))}{'' if whole else ' in parts'}" if len({*some}) > 1 else f"{number(some[0])} here"  # fmt: skip
        else:
            words = sorted({*map(json.dumps, some)})
            text = ", ".join(words) if len(words) < 10 else f"words such as {', '.join(words[1:4])}"
        lines[owner, text].append(f"`{field}`")
    out = [f"The values in {count} positions of {of}. Others can occur. With \"in parts\" a number need not be whole.", ""]  # fmt: skip
    for owner in dict.fromkeys(o for o, _ in lines):
        some = "; ".join(f"{', '.join(x)}: {text}" for (o, text), x in lines.items() if o == owner)
        out.append(f"- {f'`{owner}`' if owner else 'The position'} has {some}.")
    return "\n".join(out)
