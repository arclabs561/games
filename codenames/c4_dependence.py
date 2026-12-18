"""Sensitivity of C4's guesser comparison to players shared across test games.

Run ``python -m codenames.c4_dependence`` after fetching Cultural Codes. This uses
the saved replies and embeddings' hit vectors. It makes no model calls.
"""

import json
from collections import Counter, defaultdict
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


def response_lookup(train: tuple[Turn, ...], test: tuple[Turn, ...], *, exclude_pair=False):
    """Count distinct past replies on the board. With none, score a uniform random guess."""
    replies: dict[str, list[Turn]] = defaultdict(list)
    for t in train:
        replies[t.guess.clue].append(t)

    available = []
    scores = []
    ties = 0
    for t in test:
        g = t.guess
        excluded = {t.giver, t.guesser} if exclude_pair else set()
        counts = Counter(
            row.guess.picked
            for row in replies.get(g.clue, ())
            if row.guess.picked in g.words
            and row.giver not in excluded
            and row.guesser not in excluded
        )
        available.append(len(counts))
        if not counts:
            scores.append(1 / len(g.words))
            continue
        high = max(counts.values())
        winners = [w for w, count in counts.items() if count == high]
        ties += len(winners) > 1
        # Only now use the human answer. Integrate over a uniform tie break.
        scores.append((g.picked in winners) / len(winners))
    return np.array(available), np.array(scores), ties


def lookup_comparison(data, teacher, base, components):
    """Exploratory reuse of C4's test turns. Retain aggregates only."""
    train = turns("game:train")
    available, score, ties = response_lookup(train, data)
    hybrid = np.where(available > 0, score, base)
    games = cluster_draws([t.game for t in data])
    groups = cluster_draws(components)
    slices = {}
    for label, mask in (
        ("one", available == 1),
        ("several", available > 1),
        ("none", available == 0),
    ):
        slices[label] = {
            "turns": int(mask.sum()),
            "gpt_hits": int(teacher[mask].sum()),
            "embedding_hits": int(base[mask].sum()),
            "expected_hits": float(hybrid[mask].sum()),
        }

    # Exclude either person's training turns in both roles. This also shrinks the sample.
    other_n, other_score, _ = response_lookup(train, data, exclude_pair=True)
    other = np.where(other_n > 0, other_score, base)
    # C1's other split holds out guessers. C4 has no GPT predictions for this split.
    p_train, p_test = turns("player:train"), turns("player:test")
    n, pure, _ = response_lookup(p_train, p_test)
    return {
        "training_turns": len(train),
        "slices": slices,
        "one_reply_lookup_only": int(((available == 1) & (score == 1) & (teacher == 0)).sum()),
        "one_reply_gpt_only": int(((available == 1) & (score == 0) & (teacher == 1)).sum()),
        "ties_on_covered_turns": ties,
        "uniform_fallback": float(score.mean()),
        "embedding_fallback": float(hybrid.mean()),
        "minus_gpt_by_game": clustered(hybrid - teacher, *games),
        "minus_gpt_by_group": clustered(hybrid - teacher, *groups),
        "minus_embedding_by_group": clustered(hybrid - base, *groups),
        "exclude_pair": {
            "covered": int((other_n > 0).sum()),
            "embedding_fallback": float(other.mean()),
            "minus_gpt_by_group": clustered(other - teacher, *groups),
        },
        "held_out_guessers": {
            "training_turns": len(p_train),
            "turns": len(p_test),
            "guessers": len({t.guesser for t in p_test}),
            "covered": int((n > 0).sum()),
            "uniform_fallback": float(pure.mean()),
            "one_available": int((n == 1).sum()),
            "one_available_hits": int(pure[n == 1].sum()),
        },
    }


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
    out["response_lookup"] = lookup_comparison(data, teacher, base, components)
    return out


if __name__ == "__main__":
    path = RESULTS / "c4-dependence.json"
    path.write_text(json.dumps(findings(), indent=2) + "\n")
    print(path)
