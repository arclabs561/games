"""P90 and P91 summaries recover answers built into synthetic records."""

import json
from pathlib import Path

import numpy as np
import pytest

from pokemon.p90_analysis import contrast, decisions, kind, matchups, report, survival
from pokemon.p91 import LISTS, SEEDS


def test_survival_matches_a_hand_calculation():
    assert survival(np.array([[0.5, 0.5]])) == (0.75, 0.25)
    assert survival(np.ones((2, 70))) == (70.0, 1.0)


def test_constant_gap_has_a_point_interval():
    old = np.tile(np.arange(8.0), (3, 1))
    assert contrast(old + 2, old) == dict(mean=2.0, interval=[2.0, 2.0])


def record(bad):
    """One team that always loses the battles in `bad` and wins every other."""
    n = LISTS * 70
    return dict(
        teams=[dict(set="model", team=[dict(species=s) for s in "ABC"])],
        opponents=[[1022 if i % 70 == 34 else i % 70, ["X", "Y", "Z"]] for i in range(n)],
        wins=[("0" if i in bad else "1") * SEEDS for i in range(n)],
        faints=[{"X": 96} if i in bad else {} for i in range(n)],
    )


def test_matchup_loss_sits_where_it_was_planted():
    row = matchups(record({70 * r + 34 for r in range(LISTS)}))[0]
    assert row["streak"] == 34 and row["chance70"] == 0
    assert row["tiers"] == {"3": 0.0, "Anabel": 1.0}
    assert row["hardest_tenth"] == dict(
        losses=1.0, streak_now=34.0, streak_if_won=70.0, chance70_if_won=1.0
    )
    assert row["bins"]["under half"]["losses"] == 1
    assert row["killers"][0] == dict(species="X", share=1.0, battles=LISTS * 70)


def play(battle, chance, win, changes=()):
    return dict(
        team=0, battle=battle, chance=chance, win=win, decisions=5, games=9, changes=list(changes)
    )


def test_removed_share_uses_sampling_weights():
    raw = record({0, 1})
    c = dict(usual="move 1", chosen="switch 2", first=0.5, fresh=0.25, turn=1, active="A")
    # Battle 0 is fixed and weighs 10. Battle 1 is still lost and weighs 30.
    raw["plays"] = [play(0, 1 / 10, True, [c])] * 3 + [play(1, 1 / 30, False)] * 3
    out = decisions(raw)
    assert out["removed"] == pytest.approx(0.25)
    assert out["kinds"] == {"move to switch": dict(count=3, fresh=0.25, share=1.0)}
    assert out["turn1"] == dict(count=3, share=1.0) and out["stay_in"] == {"A": 3}
    raw["plays"][1] = play(1, 1 / 30, False)
    with pytest.raises(ValueError, match="order"):
        decisions(raw)


def test_kind_names_both_commands():
    assert kind(dict(usual="switch 2", chosen="move 1")) == "switch to move"


RESULTS = Path(__file__).parents[1] / "pokemon/results"


@pytest.fixture(scope="module")
def summary():
    return report(*(json.loads((RESULTS / f"p{n}.json").read_bytes()) for n in (90, 91)))


def test_committed_summary_is_what_the_script_writes(summary):
    assert (RESULTS / "p90-summary.json").read_text() == json.dumps(summary, indent=2) + "\n"


def test_notes_quote_the_summary(summary):
    p90, p91 = ((RESULTS / f"p{n}.md").read_text().replace("−", "-") for n in (90, 91))
    a = summary["p90"]
    for label, k in (
        ("Highest member scores", "model"),
        ("Latios, Metagross and a random partner", "anchor"),
        ("P75 finalists", "finalists"),
        ("Random trios", "random"),
    ):
        assert f"| {label} |" in p90
        assert f"| {a['means'][k]:.2f} | {a['silver'][k]:.1%} |" in p90
    for k in ("primary", "model_minus_anchor", "model_minus_finalists_with_both"):
        low, high = a[k]["interval"]
        assert f"{a[k]['mean']:.2f} wins" in " ".join(p90.split())
        assert f"{low:.2f} to {high:.2f})" in " ".join(p90.split())
    rows = summary["p91"]["matchups"]
    for b in range(10):
        cells = " | ".join(f"{r['blocks'][b]:.1%}" for r in rows)
        assert f"| {7 * b + 1}–{7 * b + 7} | {cells} |" in p91
    d = summary["p91"]["decisions"]
    low, high = d["interval"]
    assert f"{d['removed']:.0%} of the losses" in " ".join(p91.split())
    assert f"interval {low:.0%} to {high:.0%}" in " ".join(p91.split())
    for k in d["kinds"].values():
        assert f"| {k['count']} | {k['fresh']:+.3f} | {k['share']:.0%} |" in p91
