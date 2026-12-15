"""Sensitivity of C4's guesser comparison to players shared across test games.

Run ``python -m codenames.c4_dependence`` after fetching Cultural Codes. This uses
the saved replies and embeddings' hit vectors. It makes no model calls.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from codenames.c8 import teacher_test_hits
from codenames.split import Turn, turns
from codenames.stats import DRAWS, cluster_draws, clustered

RESULTS = Path(__file__).parent / "results"


def player_components(data: tuple[Turn, ...]) -> list[str]:
    """Join games sharing a giver or guesser, including chains of shared players."""
    parent = {p: p for t in data for p in (t.giver, t.guesser)}

    def root(p):
        while parent[p] != p:
            p = parent[p]
        return p

    for t in data:
        a, b = sorted((root(t.giver), root(t.guesser)))
        parent[b] = a
    return [root(t.guesser) for t in data]


def findings() -> dict:
    data = turns("game:test")
    c4 = json.loads((RESULTS / "c4.json").read_text())
    cal = json.loads((RESULTS / "calibrate-game.json").read_text())
    teacher = teacher_test_hits(c4["guess"]["per_turn"])
    base = np.array(list(map(int, cal["google/embeddinggemma-2"]["best"]["test"]["hits"])))
    if len(data) != len(teacher) or len(data) != len(base):
        raise ValueError("saved hits do not cover the test turns")
    components = player_components(data)
    out = {
        "turns": len(data),
        "players": len({p for t in data for p in (t.giver, t.guesser)}),
        "component_sizes": sorted(Counter(components).values(), reverse=True),
        "draws": DRAWS,
        "seed": 0,
    }
    for name, groups in (("games", [t.game for t in data]), ("shared_players", components)):
        index, counts = cluster_draws(groups)
        out[name] = {
            "clusters": len(set(groups)),
            "gpt": clustered(teacher, index, counts),
            "embeddinggemma": clustered(base, index, counts),
            "paired_gain": clustered(teacher - base, index, counts),
        }
    # Board size is observed before either prediction, so both arms get the same slices.
    for name, full in (("full_board", True), ("reduced_board", False)):
        selected = np.array([(len(t.guess.words) == 25) == full for t in data])
        groups = [t.game for t, keep in zip(data, selected, strict=True) if keep]
        out[name] = {
            "turns": int(selected.sum()),
            "gpt_hits": int(teacher[selected].sum()),
            "embeddinggemma_hits": int(base[selected].sum()),
            "paired_gain": clustered((teacher - base)[selected], *cluster_draws(groups)),
        }
    return out


if __name__ == "__main__":
    path = RESULTS / "c4-dependence.json"
    path.write_text(json.dumps(findings(), indent=2) + "\n")
    print(path)
