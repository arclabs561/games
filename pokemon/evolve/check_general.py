"""Format and check one general player: code, names, fields, errors, speed, sameness and order.

check_general.py FILE
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pokemon.evolve import battles, coevolve

STATS = "attack defense specialAttack specialDefense speed accuracy evasion".split()

# Rules that find mistakes, not matters of taste. An unused variable is only waste, so it is a fact.
LINT = "no-undef no-unreachable no-const-assign no-redeclare no-self-compare no-constant-condition no-unsafe-negation use-isnan".split()
# A stage that nothing changed is absent, and a move has no `to`. The writers are told so.
ABSENT = {
    *(f"state.{who}[i].stats.{k}" for who in ("mine", "foes") for k in STATS),
    *(f"state.{who}[i].{own}.{k}" for who in ("actions", "foeMoves") for own in ("myStats", "foeStats") for k in STATS),
}  # fmt: skip


def tidy(file: Path) -> str | None:
    """Format a program in place. Returns the syntax error if it has one.

    Call it before a program joins a population: its text decides which kind it belongs to.
    """
    done = subprocess.run(
        ["prettier", "--no-config", "--print-width", "120", "--write", str(file)],
        capture_output=True, text=True,
    )  # fmt: skip
    return done.stderr.strip().split("\n")[0] if done.returncode else None


def lint(file: Path) -> tuple[list, list]:
    """Mistakes a reader of the code alone can see, and names it declares but never uses."""
    with tempfile.TemporaryDirectory() as folder:
        config = Path(folder) / "lint.json"
        rules = {r: "error" for r in LINT} | {"no-unused-vars": ["warn", {"args": "none"}]}
        config.write_text(
            json.dumps(
                dict(env=dict(es2022=True), globals=dict(module="writable"),
                     categories=dict(correctness="off"), rules=rules)
            )
        )  # fmt: skip
        tool = battles.DEPS / "showdown/node_modules/.bin/oxlint"
        done = subprocess.run(
            [str(tool), "-c", str(config), "-f", "json", str(file)], capture_output=True, text=True
        )
    found = json.loads(done.stdout)["diagnostics"]
    rows = [
        (d["severity"], f"line {d['labels'][0]['span']['line']}: {d['message']}") for d in found
    ]
    node = ["node", str(battles.HERE / "truths.js"), str(battles.DEPS / "showdown/node_modules")]
    words = json.loads(
        subprocess.run([*node, str(file)], capture_output=True, text=True, check=True).stdout
    )
    faults = [t for s, t in rows if s == "error"] + [
        f'line {n}: `{field}` is a word, and "none" counts as true; compare it with "none"'
        for n, field in words
    ]
    return faults, [t for s, t in rows if s != "error"]


def still(file: Path) -> tuple[list, list | None]:
    """Faults that show without a battle, and unused names, or None if the program does not parse. Formats the file."""
    if error := tidy(file):
        return [f"{file.name} does not parse: {error}"], None
    faults, unused = lint(file)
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
    return faults, unused


def report(file: Path, parent: Path) -> dict:
    """Every fault that would keep a program out, and facts its writer should know."""
    if error := tidy(parent):
        return dict(faults=[f"{parent.name} does not parse: {error}"], facts={})
    faults, unused = still(file)
    if unused is None:
        return dict(faults=faults, facts={})
    workers, facts = battles.Workers(file.parent, 2), dict(size=coevolve.size(file.read_text()))
    if unused:
        facts["unused"] = "; ".join(unused)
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
                base | dict(job="fields"),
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
    own, old, traces, orders, reads = (replies[: len(asked)][k::5] for k in range(5))
    missing = {k for r in reads for k in r["ok"]} - {
        k for r in reads for k, v in r["ok"].items() if v
    }
    if missing - ABSENT:
        faults.append(f"reads fields that were never there: {sorted(missing - ABSENT)}")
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
