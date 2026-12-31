"""Practice battles of finished evolution runs, cut into forecasts to make.

python -m pokemon.beliefs.data FACTS.json OUT_FOLDER [after=8,20,40,80] RUN...

In a practice battle one player leads both an evolved team and a human one, so it says which team is
better. A forecast stands after some generation: it may learn from the battles up to then and has to
say how the teams born next will do in their first ones. FACTS.json is what `evolve/universe.js`
prints. A human team is only a number here, as in the runs themselves.
"""

import json
import sys
from pathlib import Path

AFTER = (8, 20, 40, 80)  # generations after which a forecast is made
RECENT = 700  # it learns from this many of the latest teams, as the forecast in the runs does


def member(m: dict) -> dict:
    keep = ("species", "moves", "item", "ability", "nature", "evs", "ivs")
    # Some know fewer than four moves. The gaps get a name of their own.
    return {k: m[k] for k in keep} | dict(moves=(m["moves"] + ["-"] * 4)[:4])


def read(run: Path, after: tuple[int, ...] = AFTER) -> dict:
    """The teams and battles of one run that its forecasts need."""
    needed: dict[int, dict] = {}
    cuts = []

    def spar(generation: int) -> dict[int, list]:
        got = json.loads((run / f"generations/{generation}/sparring.json").read_text())
        return {int(i): rows for i, rows in got.items()}

    first = min(int(p.parent.name) for p in run.glob("generations/*/sparring.json"))
    seen: dict[int, list] = {}  # battles of each team so far
    for g in range(first, max(after) + 2):
        now = spar(g)
        if g - 1 in after:
            new = [i for i in now if i not in seen]
            old = sorted(seen)[-RECENT:]
            rows = [[i, -h - 1, won] for i in old for h, won in seen[i]]
            asked = [[i, -h - 1, won] for i in new for _, h, won, _ in now[i]]
            needed |= dict.fromkeys(old + new, {})
            cuts.append(dict(after=g - 1, learn=rows, ask=asked))
        for i, battles in now.items():
            seen.setdefault(i, []).extend([h, won] for _, h, won, _ in battles)
    teams = {}
    for i in needed:
        (team,) = json.loads((run / f"entities/{i}/entity.json").read_text())["teams"].values()
        teams[i] = [member(m) for m in team]
    return dict(run=f"{run.parent.name}/{run.name}", teams=teams, cuts=cuts)


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    (out / "facts.json").write_text(Path(sys.argv[1]).read_text())
    names, after = sys.argv[3:], AFTER
    if names[0].startswith("after="):
        after = tuple(int(x) for x in names.pop(0)[6:].split(","))
    for name in names:
        got = read(Path(name), after)
        (out / f"{got['run'].replace('/', '-')}.json").write_text(json.dumps(got))
        sizes = [(c["after"], len(c["learn"]), len(c["ask"])) for c in got["cuts"]]
        print(got["run"], len(got["teams"]), "teams; after, learn from, asked:", sizes, flush=True)
