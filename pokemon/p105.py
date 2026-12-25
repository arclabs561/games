"""Exact whole-member crossover with shared species aligned."""

import argparse
import hashlib
import itertools
import json
import subprocess
from copy import deepcopy
from pathlib import Path

from pokemon.p69_analysis import identity
from pokemon.p69_pool import Pool
from pokemon.p74_builds import NoCrossError, align
from pokemon.p76_analysis import contributions
from pokemon.p98 import restrict_routes

HERE = Path(__file__).parent


def mappings(a, b, *, expanded=True):
    """Keep common species paired; enumerate bijections of all remaining slots."""
    fixed = align(a, b)
    if not expanded:
        return [fixed]
    names = {m["species"] for m in b["team"]}
    unmatched = [i for i, m in enumerate(a["team"]) if m["species"] not in names]
    result = []
    for perm in itertools.permutations(fixed[i] for i in unmatched):
        mapping = fixed.copy()
        for i, other in zip(unmatched, perm, strict=True):
            mapping[i] = other
        result.append(mapping)
    return result


def children(a, b, compatible, *, expanded=True):
    """Enumerate unique ordered whole-member children accepted by a caller's gate.

    The gate must supply teaching-resource and any required simulator checks.
    Built-in checks exclude duplicate species/items, parent clones and children
    without distinguishable surviving contributions from both recorded donors.
    No mutations or within-member block exchanges occur.
    """
    unique = {}
    parent_keys = {identity(a["team"]), identity(b["team"])}
    for mapping in mappings(a, b, expanded=expanded):
        for mask in itertools.product((0, 1), repeat=3):
            team = [
                deepcopy((a, b)[source]["team"][mapping[i] if source else i])
                for i, source in enumerate(mask)
            ]
            held = [m["item"] for m in team if m["item"]]
            if len({m["species"] for m in team}) != 3 or len(held) != len(set(held)):
                continue
            key = identity(team)
            if key in parent_keys or key in unique:
                continue
            candidate = dict(
                team=team,
                parents=[0, 1],
                op="crossover",
                slot=None,
                inherited=[[v] * 4 for v in mask],
                second_slots=mapping.copy(),
                order=None,
            )
            if "states" in a and "states" in b:
                candidate["states"] = [
                    (a, b)[s]["states"][mapping[i] if s else i] for i, s in enumerate(mask)
                ]
            if contributions(candidate, [a, b]) == [0, 1] and compatible(team):
                unique[key] = candidate
    return list(unique.values())


def sample(rng, a, b, compatible, *, expanded=True):
    """Sample uniformly over unique children, independently of path multiplicity."""
    options = children(a, b, compatible, expanded=expanded)
    if not options:
        raise NoCrossError("No compatible two-parent whole-member child")
    return rng.choice(options)


def keysets(options):
    ordered = {identity(c["team"]) for c in options}
    return dict(
        ordered=ordered,
        unordered={tuple(sorted(k)) for k in ordered},
        trios={tuple(sorted(m["species"] for m in c["team"])) for c in options},
    )


def counts(base, expanded):
    return {
        kind: dict(
            positional=len(base[kind]),
            expanded=len(expanded[kind]),
            added=len(expanded[kind] - base[kind]),
        )
        for kind in base
    }


def report(source, root):
    data = json.loads(source.read_text())
    rows = [r for r in data["rows"] if r["arm"] == "refined"]
    names = {m["species"] for r in rows for b in r["entries"] for m in b["team"]}
    pool = Pool(root, names)
    restrict_routes(pool)
    comparisons, all_children = [], {}
    for row in rows:
        for i, entry in enumerate(row["entries"]):
            if len(entry["parents"]) != 2:
                continue
            a, b = [row["entries"][j] for j in entry["parents"]]
            arms = [children(a, b, pool.valid, expanded=mode) for mode in (False, True)]
            comparisons.append((row["run"], i, entry["parents"], arms))
            for arm in arms:
                all_children.update({identity(c["team"]): c for c in arm})
    sim = root.parent / "showdown/dist/sim/index.js"
    rejected = set()
    validation = dict(status="proposal_filter_only", checked=0, rejected=0)
    if sim.is_file():
        keys = list(all_children)
        batches = [keys[i : i + 128] for i in range(0, len(keys), 128)]
        payload = "".join(
            json.dumps(dict(teams=[all_children[k]["team"] for k in batch], level=50)) + "\n"
            for batch in batches
        )
        done = subprocess.run(
            ["node", str(HERE / "p18_validate.js"), str(sim)],
            input=payload,
            text=True,
            capture_output=True,
            check=True,
            timeout=120,
        )
        verdicts = [v for line in done.stdout.splitlines() for v in json.loads(line)]
        if len(verdicts) != len(keys) or any(type(v) is not bool for v in verdicts):
            raise ValueError("Incomplete validator response")
        rejected = {k for k, valid in zip(keys, verdicts, strict=True) if not valid}
        validation = dict(
            status="p18_validated",
            checked=len(keys),
            rejected=len(rejected),
            script_sha256=hashlib.sha256((HERE / "p18_validate.js").read_bytes()).hexdigest(),
        )
    pooled = [{k: set() for k in ("ordered", "unordered", "trios")} for _ in range(2)]
    pairs = []
    for run, i, parents, arms in comparisons:
        sets = [keysets([c for c in arm if identity(c["team"]) not in rejected]) for arm in arms]
        for kind in pooled[0]:
            if not sets[0][kind] <= sets[1][kind]:
                raise AssertionError("Expanded operator lost baseline coverage")
            for j in (0, 1):
                pooled[j][kind].update(sets[j][kind])
        pairs.append(dict(run=run, entry=i, parents=parents, coverage=counts(*sets)))
    return dict(
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        validation=validation,
        pairs=len(pairs),
        coverage=counts(*pooled),
        improved_pairs={
            kind: sum(p["coverage"][kind]["added"] > 0 for p in pairs) for kind in pooled[0]
        },
        empty_pairs={
            arm: sum(p["coverage"]["ordered"][arm] == 0 for p in pairs)
            for arm in ("positional", "expanded")
        },
        records=pairs,
    )


def markdown(result):
    lines = [
        "# Does positional alignment hide whole-member children?",
        "",
        f"Across {result['pairs']} recorded P101 revised donor pairs:",
        "",
        "| Unique feasible outcomes | Positional | All unmatched mappings | Added |",
        "|---|---:|---:|---:|",
    ]
    labels = dict(
        ordered="Ordered genomes", unordered="Unordered genomes", trios="Unordered species trios"
    )
    for kind, row in result["coverage"].items():
        lines.append(
            f"| {labels[kind]} | {row['positional']} | {row['expanded']} | {row['added']} |"
        )
    v = result["validation"]
    lines += [
        "",
        f"Validation: {v['status']}; {v['checked']} unique proposals checked, {v['rejected']} rejected.",
        f"Pairs gaining unordered genomes: {result['improved_pairs']['unordered']}; "
        f"pairs gaining species trios: {result['improved_pairs']['trios']}.",
        "",
        "Both operators copy whole members, preserve shared-species alignment and require",
        "two distinguishable donors under P76. They reject parent clones and repeated species",
        "or nonempty held items, and enforce the P98-restricted joint teaching pool.",
        "Counts are pooled unions across the recorded pairs, not independent trials.",
        "",
        "The reusable sampler chooses uniformly among unique accepted ordered genomes.",
        "Permuting unmatched slots can reveal different member subsets as well as orders.",
        "This is an exact coverage audit of recorded pairs, not evidence of stronger teams.",
        "Whole-member crossover does not replace same-species block crossover or local edits.",
        "Capture history and preparation cost remain outside the validator's guarantee.",
        "",
        "Reproduce: `python -m pokemon.p105 --root ~/Data/Pokemon/Simulator/pokeemerald`.",
        "See [plan](../../experiments/plans/P105.md) and [counts](p105.json).",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = report(HERE / "results/p101.json", args.root)
    (HERE / "results/p105.json").write_text(json.dumps(result, indent=2) + "\n")
    (HERE / "results/p105.md").write_text(markdown(result))
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))
