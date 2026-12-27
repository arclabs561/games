"""Format one general player and find the faults that show without a battle: syntax, names and fields."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pokemon.evolve import battles

# Rules that find mistakes, not matters of taste. An unused variable is only waste, so it is a fact.
LINT = "no-undef no-unreachable no-const-assign no-redeclare no-self-compare no-constant-condition no-unsafe-negation use-isnan".split()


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
    wrong = json.loads(
        subprocess.run([*node, str(file)], capture_output=True, text=True, check=True).stdout
    )
    faults = [t for s, t in rows if s == "error"] + [
        f'line {n}: `{field}` is a word, and "none" counts as true; compare it with "none"'
        for n, field in wrong["words"]
    ]
    faults += [f"line {n}: a state has no field `{field}`" for n, field in wrong["unknown"]]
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
