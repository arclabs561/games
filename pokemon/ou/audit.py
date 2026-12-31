"""Pick the moments worth reading from battles recorded with `versus --trace`.

PYTHONPATH=. TORCH_PYTHON -m pokemon.ou.audit ROWS.jsonl [EACH]

Prints how often each kind of luck came with the largest falls in the network's estimate of its
chance to win, then EACH battles of every kind, no battle twice:
  lead    lost although the estimate was once high, highest first
  fall    the largest fall from one decision to the next, in any battle
  sure    lost, by the average estimate over the battle, highest first
  random  drawn from the rest, so the others can be compared with ordinary play

A fall mixes a poor choice, a surprise by the opponent and bad luck. The luck named here is only what
the log states outright. Nothing here proves that another choice was better.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

SKIP = re.compile(
    r"^\|(t:|gametype|gen|tier|rule|player|teamsize|clearpoke|start|upkeep|debug|)(\||$)"
)


def shown(log: list[str]) -> list[str]:
    """The log as someone who sees both sides reads it. After |split| the first line is the full one."""
    out, k = [], 0
    while k < len(log):
        if log[k].startswith("|split|"):
            out.append(log[k + 1])
            k += 3
        else:
            out.append(log[k])
            k += 1
    return [x for x in out if x and not SKIP.match(x)]


def luck(log: list[str], me: str) -> set[str]:
    """Bad luck for side `me` that these lines state."""
    out = set()
    for line in shown(log):
        part = line.split("|")
        kind, who = part[1], part[2] if len(part) > 2 else ""
        if kind == "-crit" and who.startswith(me):
            out.add("critical hit on us")
        elif kind == "-miss" and who.startswith(me):
            out.add("our move missed")
        elif kind == "cant" and who.startswith(me) and part[3] in ("par", "slp", "frz", "flinch"):
            out.add("we could not move: " + part[3])
        elif kind == "-status" and who.startswith(me) and part[3] == "frz":
            out.add("we were frozen")
    return out


def falls(row: dict) -> list[tuple[float, int]]:
    """How much the estimate fell after each decision. The result follows the last one."""
    win = [d["win"] for d in row["decisions"]] + [row["won"]]
    return [(a - b, k) for k, (a, b) in enumerate(zip(win, win[1:], strict=False))]


def between(row: dict, k: int) -> list[str]:
    """What happened after decision k and before the next."""
    at = [d["at"] for d in row["decisions"]] + [len(row["log"])]
    return row["log"][at[k] : at[k + 1]]


def side(row: dict) -> str:
    return "p2" if row["job"][1] // 2 % 2 else "p1"  # as versus.requests seats it


def pick(rows: list[dict], each: int, seed: int = 0) -> list[tuple[str, dict, int]]:
    """(kind, battle, decision): the decision after which the estimate fell most in that battle."""
    lost = [r for r in rows if r["won"] == 0]
    worst = {tuple(r["job"]): max(falls(r)) for r in rows}
    orders = dict(
        lead=sorted(lost, key=lambda r: -max(d["win"] for d in r["decisions"])),
        fall=sorted(rows, key=lambda r: -worst[tuple(r["job"])][0]),
        sure=sorted(lost, key=lambda r: -np.mean([d["win"] for d in r["decisions"]])),
        random=[rows[i] for i in np.random.default_rng(seed).permutation(len(rows))],
    )
    out, used = [], set()
    for kind, order in orders.items():
        fresh = [r for r in order if tuple(r["job"]) not in used][:each]
        used |= {tuple(r["job"]) for r in fresh}
        out += [(kind, r, worst[tuple(r["job"])][1]) for r in fresh]
    return out


def story(kind: str, row: dict, k: int, around: int = 3) -> str:
    """The decisions around k, each with the network's thoughts and what followed."""
    me, ds = side(row), row["decisions"]
    out = [
        f"## {kind}: battle {row['job']}, we are {me}, {'won' if row['won'] == 1 else 'lost' if row['won'] == 0 else 'drew'} on turn {row['turns']}",
        "estimates: " + " ".join(f"{100 * d['win']:.0f}" for d in ds),
    ]
    for j in range(max(k - around, 0), min(k + around + 1, len(ds))):
        odds = sorted(ds[j]["odds"].items(), key=lambda x: -x[1])[:4]
        ways = ", ".join(f"{c} {100 * p:.0f}%" for c, p in odds)
        out += [
            f"{'>>' if j == k else '--'} turn {ds[j]['turn']}, win {100 * ds[j]['win']:.0f}%, chose {ds[j]['choice']} ({ways})",
            *("   " + x for x in shown(between(row, j))),
        ]
    return "\n".join(out)


def main() -> None:
    rows = [json.loads(x) for x in Path(sys.argv[1]).open()]
    each = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    steps = [(drop, luck(between(r, k), side(r))) for r in rows for drop, k in falls(r)]
    steps.sort(key=lambda s: -s[0])
    top = steps[: len(steps) // 20]
    print(
        f"{len(rows)} battles, {len(steps)} decisions, score {np.mean([r['won'] for r in rows]):.3f}"
    )
    print(f"The largest twentieth of falls: {100 * top[-1][0]:.0f} points or more")
    for name, some in (("those falls", top), ("all decisions", steps)):
        kinds = sorted({x for _, s in steps for x in s})
        said = ", ".join(f"{x} {100 * np.mean([x in s for _, s in some]):.0f}%" for x in kinds)
        print(f"  {name}: none of this {100 * np.mean([not s for _, s in some]):.0f}%, {said}")
    for kind, row, k in pick(rows, each):
        print("\n" + story(kind, row, k))


if __name__ == "__main__":
    main()
