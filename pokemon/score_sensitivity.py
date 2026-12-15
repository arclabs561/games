"""Keep the same starters and change only the catalogue used to normalize their scores.

Run ``python -m pokemon.score_sensitivity`` to rebuild results/score-sensitivity.md.
"""

from itertools import combinations
from pathlib import Path

from pokemon.scoring import (
    by_typing,
    percentile,
    pokemon_table,
    starter,
    typing_scores,
)

OUT = Path(__file__).with_name("results") / "score-sensitivity.md"


def comparisons():
    """Six reference choices, with the same 21 candidates and Generation 6 chart."""
    table = pokemon_table(7)
    species = [r for r in table if r["name"] == r["species"]]
    candidates = [r for r in species if starter(r["ndex"], final=True)]
    no_mega = [r for r in table if not r["mega"]]
    rows = []
    baseline = None
    for label, stats, types in (
        ("All forms", table, table),
        ("Exclude Megas from both references", no_mega, no_mega),
        ("One base form per species", species, species),
        ("Only starters for stats", candidates, table),
        ("Only starter typings", table, candidates),
        ("Only starters for both", candidates, candidates),
    ):
        scores = typing_scores(list(by_typing(types)))
        total = [r["total"] for r in stats]
        cover = [sum(s) for s in scores.values()]
        parts = {
            r["name"]: (percentile(total, r["total"]), percentile(cover, sum(scores[r["typing"]])))
            for r in candidates
        }
        combined = {name: sum(p) for name, p in parts.items()}
        ranked = sorted(combined, key=lambda name: (-combined[name], name))
        if baseline is None:
            baseline = combined
        reversals = sum(
            (combined[a] - combined[b]) * (baseline[a] - baseline[b]) < 0
            for a, b in combinations(combined, 2)
        )
        rows.append(
            {
                "label": label,
                "parts": parts,
                "combined": combined,
                "ranked": ranked,
                "reversals": reversals,
            }
        )
    return rows


def report():
    rows = comparisons()
    lines = [
        "# The best starter changes when the comparison list changes",
        "",
        "Keep the same 21 final starter species from Generations 1 to 7. Use each species' "
        "base form, the Generation 7 stats and the Generation 6 type chart throughout. "
        "No opponent or move changes in this comparison. Only the lists used to turn stats "
        "and typing into percentile scores change.",
        "",
        "The notebook adds a base-stat percentile to a typing percentile. The typing "
        "percentile itself comes from adding separately rescaled attack and defense sums. "
        "For every row below, use exactly that rule with the stated references.",
        "",
        "| Reference | First | Second | Strict reversals among 210 pairs |",
        "|---|---|---|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['label']} | {r['ranked'][0]} | {r['ranked'][1]} | {r['reversals']} |")
    original, changed = rows[0], rows[3]
    a, b = "empoleon", "infernape"
    old_gap = original["parts"][b][0] - original["parts"][a][0]
    new_gap = changed["parts"][b][0] - changed["parts"][a][0]
    lines += [
        "",
        "**Why it flips.** Empoleon has a base-stat total of 530 and Infernape 534. "
        f"Across all forms their stat percentiles differ by {old_gap:.2f} points. "
        f"Among the starters the same four base-stat points become {new_gap:.2f} "
        f"percentile points, a {new_gap / old_gap:.1f}-fold increase. "
        "The typing scores can stay exactly as they were and Infernape still takes first place. "
        "Stat totals are crowded together among starters. Percentiles stretch those small "
        "differences until they outweigh Empoleon's typing advantage.",
        "",
        "Removing Megas or counting one base form per species does preserve the winner "
        "and every strict pairwise order here. The sensitivity comes from comparing starters "
        "with other starters. Neither reference is established as a measure of battle value. "
        "Equal weights on two percentiles do not define equal importance in play. "
        "The claim that Empoleon wins this particular scoring exercise survives. "
        "A claim that it is the best starter needs a battle objective and a test against that objective.",
        "",
        "The notebook's displayed filter includes 23 forms of those 21 species. "
        "It also includes Battle Bond Greninja and Ash Greninja. This comparison uses "
        "only each species' base form in every row, so those extra candidates cannot explain the flip.",
        "",
        "Rebuild with `python -m pokemon.score_sensitivity`. "
        "The tests independently calculate the midranks using exact fractions and check "
        "the changed winner, reversals and fixed typing component. "
        "This is a deterministic sensitivity check, with no sampled battles.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    OUT.write_text(report())
