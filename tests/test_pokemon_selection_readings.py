"""Reconcile the archived figure captions with the entries that supply the plots."""

import json
import os
from pathlib import Path

import pytest

from pokemon import p18_phone, scale_choices, scale_review, scale_tree, selection_readings


def test_substitution_caption_uses_the_same_lead_rows_as_plot():
    def row(a, b, n, slot="lead", arm="Evolution"):
        return dict(a=a, b=b, panels=n, slot=slot, arm=arm)

    rows = [
        row("Abra", "Latios", 1),
        row("Latios", "Pikachu", 2),
        row("Abra", "Wynaut", 3),
        row("Latios", "Scizor", 4, "bench"),
        row("Latios", "Skitty", 5, arm="Control"),
    ]
    assert selection_readings.lead_options(dict(rows=rows)) == [rows[1], rows[0]]


@pytest.mark.skipif(not os.getenv("P11_ARCHIVE"), reason="Requires the archived 20-run comparison")
def test_all_published_figures_have_reproducible_readings():
    base = Path(os.environ["P11_ARCHIVE"])
    run = base / "scale-run"
    if not (run / "results.json").exists():
        pytest.skip("P11 incomplete")
    out = base / "plot-review"
    step = 20000
    choices = scale_choices.dataset(base, step)
    winners = scale_tree.read_winners(run, step)
    readings = p18_phone.readings(out)
    readings.update(
        selection_readings.series(out, scale_review.recent(run, step), winners, choices)
    )
    keys = json.loads((p18_phone.HERE / "plot_keys.json").read_bytes())
    assert readings.keys() == keys.keys()
    for series in readings.values():
        assert series and all(len(record) >= 2 and all(record) for record in series)
    assert "8,202 of 13,372" in readings["S5"][1][1]
    assert "2,986 first-place finishes in 152,156 entries" in readings["S6"][0][1]
    assert "1,203 first-place finishes in 38,613 entries" in readings["S6"][1][1]
    assert "18,520 of 18,522" in readings["E3"][0][1]
    assert "100.0%" not in readings["E3"][0][1]
    assert all("280 fresh wins across 5 searches" in row[1] for row in readings["H6"][:3])
    assert readings["H2"][0][1:3] == [
        "Starting trio · original player 179 → selected player 171 (-8)",
        "Selected trio · original player 185 → selected player 192 (+7)",
    ]
    assert "96 paired comparisons" in readings["H4"][0][1]
