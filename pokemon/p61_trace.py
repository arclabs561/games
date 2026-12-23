"""Derive population diagnostics only after P61's held-out evaluation completes."""

from collections import Counter

from pokemon.p61 import ARMS, best, summarize
from pokemon.scale_audit import verify

CATEGORIES = ("attack", "explosion", "recovery", "setup", "status")


def counts(outcomes):
    return {key: outcomes.count(key) for key in "WDLC"}


def trace(result):
    """Return descriptive counts; move use in losses does not establish causation."""
    verify(result.get("stage") == 4, "Diagnostics require completed final evaluation")
    summarize(result["rows"])
    history = result["history"]
    verify([h["stage"] for h in history] == list(range(4)), "Incomplete history")
    generations = []
    ancestry = []
    for stage, h in enumerate(history):
        verify([r["i"] for r in h["rows"]] == list(range(8)), "History run order")
        for arm in ARMS:
            stats, losses, outcomes = Counter(), Counter(), Counter()
            duplicates = assignments = unchanged = unchanged_children = 0
            for row in h["rows"]:
                pop = row[arm]
                verify(len(pop) == 6, "Population size")
                duplicates += len(pop) - len({tuple(p["genes"]) for p in pop})
                for player in pop:
                    outcomes.update(player["s"])
                    for outcome, values in player["stats"].items():
                        stats.update(values)
                        if outcome == "L":
                            losses.update(values)
                    if "edits" in player:
                        assignments += len(player["edits"])
                        unchanged += player["same"]
                        unchanged_children += player["same"] == len(player["edits"])
            decisions = stats["decisions"]
            generations.append(
                dict(
                    generation=stage,
                    arm=arm,
                    evaluated_players=48,
                    outcomes={k: outcomes[k] for k in "WDLC"},
                    decisions=decisions,
                    changed_v2=stats["changes_v2"],
                    changed_v2_share=stats["changes_v2"] / decisions if decisions else None,
                    categories={
                        k: dict(available=stats["available_" + k], chosen=stats["chosen_" + k])
                        for k in CATEGORIES
                    },
                    top_moves_in_losses=[
                        dict(move=k[5:], choices=v)
                        for k, v in sorted(losses.items(), key=lambda kv: (-kv[1], kv[0]))
                        if k.startswith("move_")
                    ][:10],
                    mutation_assignments=assignments,
                    unchanged_assignments=unchanged,
                    mutation_noop_children=unchanged_children,
                    duplicate_genomes_within_populations=duplicates,
                    counters=dict(stats),
                )
            )
    for row in result["rows"]:
        i = row["i"]
        for arm in ARMS:
            champion = best(history[-1]["rows"][i][arm])[0]
            verify(
                history[-1]["rows"][i][arm][champion]["genes"] == row["winners"][arm],
                "Champion mismatch",
            )
            pending, seen, nodes = [(3, champion)], set(), []
            while pending:
                stage, index = pending.pop()
                if (stage, index) in seen:
                    continue
                seen.add((stage, index))
                p = history[stage]["rows"][i][arm][index]
                parents = p.get("parents", [])
                verify(not parents or stage > 0, "Founder parent")
                nodes.append(
                    dict(
                        generation=stage,
                        index=index,
                        genes=p["genes"],
                        parents=parents,
                        mask=p.get("mask"),
                        edits=p.get("edits", {}),
                    )
                )
                pending.extend((stage - 1, parent) for parent in parents)
            ancestry.append(
                dict(
                    run=i,
                    arm=arm,
                    champion=champion,
                    nodes=sorted(nodes, key=lambda n: (n["generation"], n["index"])),
                )
            )
    test = {
        key: counts("".join(row["test"][key] for row in result["rows"]))
        for key in result["rows"][0]["test"]
    }
    return dict(
        schema=1,
        scope="All evaluated training players, including elites and duplicate genomes",
        caveats=[
            "Available categories can overlap within a decision; chosen categories exclude switches.",
            "Move counts in lost battles are exposure counts, not evidence those moves caused losses.",
            "No-op mutations compare assignments with the crossover child before mutation.",
            "Duplicate counts are excess identical genomes within each run and generation.",
            "Test action diagnostics were not retained; only test outcomes are available.",
            "Ancestry edges include both nominated crossover parents; masks show gene sources.",
        ],
        generations=generations,
        ancestry=ancestry,
        test_outcomes=test,
    )
