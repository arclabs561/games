"""Check one general player: names, errors, speed, sameness and order. check_general.py FILE"""

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pokemon.evolve import battles, coevolve


def report(file: Path, parent: Path) -> dict:
    """Every fault that would keep a program out, and facts its writer should know."""
    faults = []
    node = [
        "node",
        str(battles.HERE / "names.js"),
        str(battles.DEPS / "showdown/dist/sim"),
        str(file),
    ]
    found = json.loads(subprocess.run(node, capture_output=True, text=True, check=True).stdout)
    # The state itself uses these words for conditions.
    named = sorted({n for k, v in found.items() if k != "file" for n in v} - {"confusion"})
    if named:
        faults.append(f"names a move, Pokémon, item or ability: {named}")
    workers, facts = battles.Workers(file.parent, 2), dict(size=coevolve.size(file.read_text()))
    asked = []
    for game in battles.GAMES:
        t = battles.splits(game)
        for against in ("plan", "estimate"):
            base = dict(rules=t["rules"], turns=300, player=str(file), against=against,
                        games=battles.matchups(t["train"], 12, f"check-{game}-{against}"))  # fmt: skip
            asked += [
                base | dict(job="match"),
                base | dict(job="match", player=str(parent)),
                base | dict(job="trace", parent=str(parent)),
                base | dict(job="shuffled"),
            ]
    # Rare states break programs that pass a short trial, so play many more battles for errors alone.
    more = [
        dict(job="match", rules=t["rules"], turns=300, player=str(file), against=against,
             games=battles.matchups(t["train"], 25, f"check-more-{k}-{game}-{against}"))
        for game in battles.GAMES
        for t in [battles.splits(game)]
        for against in ("plan", "estimate")
        for k in range(4)
    ]  # fmt: skip
    replies = workers.ask(asked + more, 120)
    errors = {r["error"] for r in replies if "error" in r}
    if errors:
        return dict(faults=[*faults, *sorted(errors)], facts=facts)
    own, old, traces, orders = (replies[: len(asked)][k::4] for k in range(4))
    differs = [x is not None for r in traces for x in r["ok"]]
    facts["times the parent's thinking time"] = round(
        sum(r["cpu"] for r in own) / sum(r["cpu"] for r in old), 1
    )
    facts["battles in which it acts differently from the parent"] = (
        f"{sum(differs)} of {len(differs)}"
    )
    moved, count = (sum(r["ok"][k] for r in orders) for k in ("moved", "asked"))
    facts["choices that change when moves and bench are listed in reverse"] = f"{moved} of {count}"
    if sum(differs) < 0.05 * len(differs):
        faults.append("acts like its parent in almost every battle")
    if moved > 0.1 * count:
        faults.append("depends on the order of its moves or its bench")
    return dict(faults=faults, facts=facts)


if __name__ == "__main__":
    os.nice(19)
    file = Path(sys.argv[1]).resolve()
    found = report(file, file.parent / "parent.js")
    print("FIX:", "; ".join(found["faults"]) if found["faults"] else "nothing")
    for k, v in found["facts"].items():
        print(f"  {k}: {v}")
