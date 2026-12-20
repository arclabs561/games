"""Certificates and retrieval checks behind the Maps notebook's worked examples."""

import json
from pathlib import Path

import numpy as np
import pytest

from maps import colors, data, paths

RESULTS = Path(__file__).resolve().parents[1] / "maps" / "results"


def test_saved_som_minimizes_largest_css_shelf_jump():
    names, hexes = data.css_shelf()
    dist = colors.distances(colors.oklab(hexes))
    black, blue = names.index("black"), names.index("midnightblue")
    others = dist[black].copy()
    others[black] = np.inf
    assert others.argmin() == blue
    lower_bound = others.min()
    assert np.count_nonzero(others == lower_bound) == 1
    assert lower_bound == pytest.approx(0.3219330440971997, abs=1e-14)
    # Every Hamiltonian path has an edge incident to black. No such edge is
    # shorter than this bound. No edge of the saved permutation exceeds it.
    saved = json.loads((RESULTS / "maps.json").read_text())["css"]
    order = saved["1D SOM"]["order"]
    assert sorted(order) == list(range(len(names)))
    jumps = dist[order[:-1], order[1:]]
    assert jumps.max() == pytest.approx(lower_bound, abs=1e-14)
    shortest = saved["shortest"]["order"]
    shortest_jumps = dist[shortest[:-1], shortest[1:]]
    assert shortest_jumps.sum() < jumps.sum()
    assert shortest_jumps.max() > lower_bound + 0.08


def test_two_shelves_cover_every_total_and_largest_jump_tradeoff():
    names, hexes = data.css_shelf()
    dist = colors.distances(colors.oklab(hexes))
    black, maroon = names.index("black"), names.index("maroon")
    bound = min(d for i, d in enumerate(dist[black]) if i != black)
    assets = RESULTS.parents[1] / "book" / "assets"
    _, first, som = json.loads((assets / "shelves.json").read_text())
    second = json.loads((assets / "constrained.json").read_text())
    for row in (first, som, second):
        order = [names.index(name) for name in row["names"]]
        assert sorted(order) == list(range(len(names)))
        assert row["palette"] == [hexes[i] for i in order]
        np.testing.assert_allclose(row["ds"], dist[order[:-1], order[1:]], atol=1e-14, rtol=0)
    assert second["names"] == [names[i] for i in second["nums"]]

    # Every shelf containing this pair is at least as bad on both scores as first.
    assert first["names"][:2] == ["black", "maroon"]
    assert max(first["ds"]) == pytest.approx(dist[black, maroon], abs=1e-14)
    total, _ = paths.exact_path(dist)
    assert sum(first["ds"]) == pytest.approx(total, abs=1e-9, rel=0)

    # Charge more than an entire feasible shelf for that one pair. The optimum
    # now bounds every shelf omitting it, and reaches the universal jump bound.
    assert max(som["ds"]) == pytest.approx(bound, abs=1e-14)
    cost = dist.copy()
    cost[black, maroon] = cost[maroon, black] = sum(som["ds"]) + 1
    restricted, _ = paths.exact_path(cost)
    assert total < restricted < sum(som["ds"])
    assert max(second["ds"]) == pytest.approx(bound, abs=1e-14)
    assert sum(second["ds"]) == pytest.approx(restricted, abs=1e-9, rel=0)
    assert round(100 * (restricted / total - 1), 3) == 0.069
    assert round((restricted - total) / (dist[black, maroon] - bound), 4) == 0.0657


def test_pokemon_nearest_on_map_is_not_always_nearest_in_stats():
    names, stats, _ = data.pokemon()
    with np.load(RESULTS / "maps.npz") as saved:
        embedded = saved["pokemon/t-SNE"]
    original = colors.distances(stats)
    mapped = colors.distances(embedded)
    np.fill_diagonal(original, np.inf)
    np.fill_diagonal(mapped, np.inf)
    chosen = mapped.argmin(axis=1)
    # Competition rank: an equally close original neighbor also counts as first.
    chosen_dist = original[np.arange(len(names)), chosen]
    rank = 1 + (original < chosen_dist[:, None]).sum(axis=1)
    assert len(names) == 705
    assert np.count_nonzero(rank == 1) == 458
    assert np.count_nonzero(rank <= 20) == 690
    cranidos = names.index("Cranidos")
    assert names[chosen[cranidos]] == "Lampent"
    assert rank[cranidos] == 501

    # Clauncher has two equally good answers. The map chooses neither.
    c = names.index("Clauncher")
    squared = ((stats - stats[c]) ** 2).sum(axis=1)
    assert {names[i] for i in np.flatnonzero((squared > 0) & (squared <= 136))} == {
        "Squirtle",
        "Chikorita",
    }
    assert original[c].min() ** 2 == pytest.approx(136)
    assert names[chosen[c]] == "Swirlix"
    assert squared[chosen[c]] == 247
    nearest = np.argsort(mapped[c])
    assert [names[nearest[i]] for i in (2, 4)] == ["Chikorita", "Squirtle"]


def test_recorded_paired_seed_ranking_changes_with_neighborhood_size():
    saved = json.loads((RESULTS / "maps.json").read_text())
    runs = saved["ranktsne"]["pokemon"]["random"]
    # Columns are T(5), T(10), T(20), in the existing study's saved seed order.
    difference = np.array(runs["kNN"]["T"]) - np.array(runs["Gaussian"]["T"])
    assert difference.shape == (20, 3)
    assert (difference > 0).sum(axis=0).tolist() == [0, 7, 20]


def test_som_shared_positions_make_the_comparison_ambiguous():
    from maps import ranks, som, study

    model, stats = study.pokemon_map()
    positions = som.positions(model, stats)
    names, _, _ = data.pokemon()
    assert np.array_equal(positions[names.index("Chansey")], positions[names.index("Blissey")])
    here = positions[names.index("Clauncher")]
    same = np.flatnonzero((positions == here).all(axis=1))
    assert {names[i] for i in same} == {"Clauncher", "Swirlix", "Eevee"}
    adjacent = positions[names.index("Squirtle")]
    assert np.array_equal(adjacent, positions[names.index("Chikorita")])
    assert np.linalg.norm(here - adjacent) == 1
    _, counts = np.unique(positions, axis=0, return_counts=True)
    assert len(counts) == 240
    assert np.count_nonzero(counts > 1) == 205
    assert counts[counts > 1].sum() == 670
    assert counts.max() == 8
    scores = ranks.trust_continuity(colors.distances(stats), colors.distances(positions), [5, 10])
    assert scores["trust_worst"][0] == pytest.approx(0.9355, abs=0.00005)
    assert scores["trust_best"][0] == pytest.approx(0.9898, abs=0.00005)
    with np.load(RESULTS / "maps.npz") as saved:
        tsne = saved["pokemon/t-SNE"]
    tsne_scores = ranks.trust_continuity(colors.distances(stats), colors.distances(tsne), [10])
    assert scores["trust_worst"][1] < tsne_scores["trust"][0] < scores["trust_best"][1]
    assert scores["cont_best"][1] < tsne_scores["cont"][0]


def test_real_projected_pick_can_be_safe_or_lose_immediately():
    from codenames.game import SPLIT, Board, Clue, play
    from codenames.luce import ASSASSIN, NEUTRAL, OPPONENT, TEAM
    from maps import guesses, jl

    words, vectors = data.codenames_words()
    projected = vectors @ jl.projection(256, 256, "gaussian", np.random.default_rng(0))
    clue = words.index("bay")
    original_scores = guesses.cosines(vectors)[clue, :25]
    projected_scores = guesses.cosines(projected)[clue, :25]
    board_words = tuple(words[:25])
    original_pick = board_words[int(original_scores.argmax())]
    projected_pick = board_words[int(projected_scores.argmax())]
    assert (original_pick, projected_pick) == ("ball", "bag")
    assert original_scores[board_words.index("ball")] == pytest.approx(0.150595, abs=1e-6)
    assert original_scores[board_words.index("bag")] == pytest.approx(0.141711, abs=1e-6)

    # Two legal colorings of the same board. Both picks are teammates first;
    # then swap BAG's team color with the assassin's color.
    rest = [word for word in board_words if word not in ("ball", "bag")]
    labels = {"ball": TEAM, "bag": TEAM}
    for word, kind in zip(
        rest, [TEAM] * 7 + [OPPONENT] * 8 + [NEUTRAL] * 7 + [ASSASSIN], strict=True
    ):
        labels[word] = kind
    for dangerous in (False, True):
        if dangerous:
            labels["bag"], labels[rest[-1]] = labels[rest[-1]], labels["bag"]
        for pick in (original_pick, projected_pick):
            board = Board(board_words, tuple(labels[w] for w in board_words))
            assert {kind: board.kinds.count(kind) for kind in SPLIT} == SPLIT
            result = play(
                board,
                lambda _: Clue("bay", 1),
                lambda *_, chosen=pick: [chosen],
                max_turns=2 if dangerous and pick == "bag" else 1,
            )
            if dangerous and pick == "bag":
                assert not result.won
                assert result.turns == 1
                assert board.left(TEAM) == 9
                assert board.left(ASSASSIN) == 0
            else:
                assert board.left(TEAM) == 8
                assert board.left(ASSASSIN) == 1


def test_one_tsne_step_changes_the_middle_point_on_a_line():
    from maps import sne

    points = np.array([[0.0], [1.0], [2.0]])
    initial = np.array([[0.0], [0.01], [0.03]])
    distances = sne.sq_distances(points)
    target = sne.joint_p(sne.conditional_p(distances, 1.5)[0])
    _, gradient = sne.tsne_q_grad(initial, 4 * target)
    # First step has zero momentum. Reproduce the adaptive gain and recentering.
    gains = np.where(gradient > 0, 1.2, 0.8)
    expected = initial - gains * gradient
    expected -= expected.mean(axis=0)
    actual = sne.embed(
        distances, dims=1, perplexity=1.5, iterations=1, learning_rate=1, init=initial
    ).y
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    assert np.argsort(actual[:, 0]).tolist() == [2, 0, 1]
    assert np.argsort(actual[:, 0])[1] != np.argsort(initial[:, 0])[1]
