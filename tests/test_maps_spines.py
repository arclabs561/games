"""Check the illustrated spines against the photos and replay the paired samples."""

import json
import math
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from maps import colors, quartets, spines


def test_illustrated_spines_are_the_first_draw_and_reproduce_both_crops():
    saved = json.loads(spines.OUT.read_text())
    example = saved["analysis"]["examples"][0]
    assert example["draw"] == 0
    assert example["ids"] == [f"train/{n}.webp" for n in [1040, 1317, 581, 867]]
    for file in example["ids"]:
        with Image.open(spines.OUT.parents[1] / "data" / "spines" / Path(file).name) as image:
            rgb = np.asarray(image.convert("RGB"))
        for central, data in [(False, saved), (True, saved["central_half"])]:
            row = next(r for r in data["books"] if r["id"] == file)
            points = spines.sample_points(rgb, central)
            centers, counts = spines.clusters(points)
            assert counts.tolist() == row["counts"]
            np.testing.assert_allclose(centers, row["centers"], rtol=0, atol=5.1e-10)
            np.testing.assert_allclose(points.mean(0), row["mean"], rtol=0, atol=5.1e-10)


def test_three_means_recovers_weighted_colors_and_empty_clusters():
    points = np.repeat([[0.1, 0, 0], [0.4, 0.1, 0], [0.9, 0, 0.1]], [8, 4, 2], axis=0)
    centers, counts = spines.clusters(points)
    np.testing.assert_allclose(centers, [[0.1, 0, 0], [0.4, 0.1, 0], [0.9, 0, 0.1]], atol=1e-15)
    assert counts.tolist() == [8, 4, 2]
    centers, counts = spines.clusters(np.zeros((12, 3)))
    np.testing.assert_array_equal(centers, 0)
    assert counts.tolist() == [12, 0, 0]


def test_chamfer_ignores_empty_target_centers_and_averages_both_directions():
    records = [
        {"mean": [0, 0, 0], "centers": [[0, 0, 0], [10, 0, 0], [10, 0, 0]], "counts": [8, 0, 0]},
        {"mean": [8, 0, 0], "centers": [[10, 0, 0], [2, 0, 0], [0, 0, 0]], "counts": [6, 2, 0]},
    ]
    d = spines.distances(records)
    assert d["mean"][0, 1] == 8
    assert d["dominant"][0, 1] == 10
    # A to B: 2. B to A: 3/4*10 + 1/4*2 = 8. Their mean is 5.
    assert d["palette"].tolist() == [[0, 5], [5, 0]]


def test_committed_summaries_and_pair_distances():
    saved = json.loads(spines.OUT.read_text())
    records = saved["books"]
    assert len(records) == len({row["id"] for row in records}) == 697
    assert all(sum(row["counts"]) == 768 for row in records)
    for row in records:
        assert row["counts"] == sorted(row["counts"], reverse=True)
        weighted = np.average(row["centers"], axis=0, weights=row["counts"])
        np.testing.assert_allclose(weighted, row["mean"], atol=1.1e-9, rtol=0)
    matrices = spines.distances(records)
    for i, j in [(0, 1), (7, 88), (126, 554), (500, 696)]:
        a, b = records[i], records[j]
        assert matrices["mean"][i, j] == pytest.approx(math.dist(a["mean"], b["mean"]))
        assert matrices["dominant"][i, j] == pytest.approx(
            math.dist(a["centers"][0], b["centers"][0])
        )
        directional = []
        for first, second in [(a, b), (b, a)]:
            directional.append(
                sum(
                    w
                    * min(
                        math.dist(c, t)
                        for t, tw in zip(second["centers"], second["counts"], strict=True)
                        if tw
                    )
                    for c, w in zip(first["centers"], first["counts"], strict=True)
                )
                / 768
            )
        assert matrices["palette"][i, j] == pytest.approx(sum(directional) / 2)
    for matrix in matrices.values():
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-15)
        np.testing.assert_allclose(matrix.diagonal(), 0, atol=1e-15)


def test_saved_sampling_and_counts_reproduce_without_images():
    saved = json.loads(spines.OUT.read_text())
    assert spines.result(saved["books"], saved["central_half"]["books"]) == saved
    a = saved["analysis"]
    assert {key: value["count"] for key, value in a["conflicts"].items()} == {
        "mean": 501,
        "dominant": 397,
        "palette": 926,
    }
    assert a["order_changes"]["mean_to_dominant"]["no_shared_shortest_order"]["count"] == 5512
    assert a["order_changes"]["mean_to_palette"]["no_shared_shortest_order"]["count"] == 8212


def test_paired_decisions_against_all_24_orders_for_first_64_draws():
    records = json.loads(spines.OUT.read_text())["books"]
    expected = spines.analyze(records, draws=64)
    matrices = {
        key: np.rint(d * 10**9).astype(np.int64) for key, d in spines.distances(records).items()
    }
    rng = np.random.default_rng(18)
    conflict = dict.fromkeys(matrices, 0)
    changed = {key: 0 for key in expected["order_changes"]}
    for _ in range(64):
        group = sorted(rng.choice(697, 4, replace=False).tolist())
        assert len(set(group)) == 4
        best_orders = {}
        for key, matrix in matrices.items():
            outcomes = []
            for order in permutations(group):
                steps = [int(matrix[a, b]) for a, b in zip(order, order[1:], strict=False)]
                outcomes.append((sum(steps), max(steps), min(order, order[::-1])))
            total = min(row[0] for row in outcomes)
            best_orders[key] = {row[2] for row in outcomes if row[0] == total}
            b = min(row[1] for row in outcomes)
            c = min(row[1] for row in outcomes if row[0] == total)
            conflict[key] += c > b
        for key in changed:
            a, b = key.split("_to_")
            changed[key] += not (best_orders[a] & best_orders[b])
    assert conflict == {key: value["count"] for key, value in expected["conflicts"].items()}
    assert changed == {
        key: value["no_shared_shortest_order"]["count"]
        for key, value in expected["order_changes"].items()
    }


def test_tied_representations_do_not_report_a_forced_change():
    records = [
        {"id": str(i), "mean": [0, 0, 0], "centers": [[0, 0, 0]] * 3, "counts": [768, 0, 0]}
        for i in range(6)
    ]
    result = spines.analyze(records, draws=10)
    assert all(v["count"] == 0 for v in result["conflicts"].values())
    assert all(
        v["no_shared_shortest_order"]["count"] == 0 for v in result["order_changes"].values()
    )
    assert result["examples"] == []
    assert spines.interval(5, 10)["wilson95"] == pytest.approx([0.23659309, 0.76340691])
    assert quartets.SCALE == 10**9


def test_central_half_sampling_excludes_the_border_without_resizing():
    rgb = np.zeros((100, 200, 3), dtype=np.uint8)
    rgb[25:75, 50:150] = [255, 0, 0]
    center = spines.sample_points(rgb, central=True)
    assert center.shape == (768, 3)
    np.testing.assert_allclose(
        center, np.repeat(colors.oklab(["#ff0000"]), 768, axis=0), atol=1e-15
    )
    full = spines.sample_points(rgb)
    assert np.any(np.all(full == 0, axis=1))
    np.testing.assert_allclose(
        center.mean(0),
        spines.sample_points(rgb.transpose(1, 0, 2), central=True).mean(0),
        atol=1e-15,
    )


def test_central_summaries_keep_the_same_ids_and_valid_mixture_weights():
    saved = json.loads(spines.OUT.read_text())
    central = saved["central_half"]
    assert [r["id"] for r in saved["books"]] == [r["id"] for r in central["books"]]
    assert central["analysis"]["seed"] == saved["analysis"]["seed"] == 18
    assert central["analysis"]["draws"] == saved["analysis"]["draws"] == 10_000
    for row in central["books"]:
        assert sum(row["counts"]) == 768
        np.testing.assert_allclose(
            np.average(row["centers"], axis=0, weights=row["counts"]),
            row["mean"],
            atol=1.1e-9,
            rtol=0,
        )
