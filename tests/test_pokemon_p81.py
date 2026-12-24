from itertools import permutations

import pytest

from pokemon.p53_report import read
from pokemon.p80 import FIELD
from pokemon.p81 import BUDGET, ORDERED, checkpoint, pick
from pokemon.p81_orders import HERE, variants


def test_fixed_builds_travel_with_every_slot():
    first = read(HERE / "results/p80.json")["teams"][0]
    trial = read(HERE / "results/p81-orders.json")
    assert variants(first) == trial["teams"] == [list(t) for t in permutations(first)]
    assert len(trial["scores"]) == 6
    assert all(len(r) == 256 for r in trial["scores"])
    assert sum(min(v + 1, 70) for r in trial["scores"] for v in r) == trial["games"]
    assert FIELD * 6 == ORDERED == 209 * 208 * 207
    assert BUDGET == 9418152


def test_promote_each_species_set_once_and_retain_tie_rules():
    scores = [[0, 8, 8, 0, 3, 1], [8] * 6, [0, 0, 0, 0, 0, 9]]
    assert pick(scores, [9, 7, 4], 3) == [(4, 5), (7, 0), (9, 1)]
    with pytest.raises(ValueError):
        pick([[0] * 5], [7], 1)


def test_reuse_only_complete_matched_scores(tmp_path):
    rows = [dict(games=7, caps=0, lengths=[6])]
    assert checkpoint(tmp_path, "block", "a", lambda: rows, 1, 1) == rows
    assert checkpoint(tmp_path, "block", "a", lambda: pytest.fail("replayed"), 1, 1) == rows
    with pytest.raises(ValueError):
        checkpoint(tmp_path, "block", "b", lambda: rows, 1, 1)


def test_gallery_rejects_an_item_left_in_its_slot():
    from pokemon.scale_review import order_panel

    trial = read(HERE / "results/p81-orders.json")
    panel = order_panel(trial)
    assert panel["scores"] == trial["scores"]
    assert panel["items"] == [m["item"] for m in trial["teams"][0]]
    trial["teams"][1][2]["item"] = trial["teams"][0][2]["item"]
    with pytest.raises(ValueError, match="Order identity"):
        order_panel(trial)


def test_screen_archive_accounts_for_all_prior_games():
    import gzip
    import json

    archive = json.loads(gzip.decompress((HERE / "results/p81-screen.json.gz").read_bytes()))
    counts = read(HERE / "results/p80.json")["totals"]["screen"]
    blocks = archive["blocks"]
    assert sum(len(b["streaks"]) for b in blocks) == FIELD
    assert sum(len(b["capped"]) for b in blocks) == counts["caps"]
    assert sum(min(v + 1, 70) for b in blocks for v in b["streaks"]) == counts["games"]
