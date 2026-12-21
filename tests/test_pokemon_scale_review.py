import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg

from pokemon import scale_review


def test_current_window_uses_one_seed_and_counts_distinct_trios(monkeypatch, tmp_path):
    def load(root, step):
        assert step == 1001
        team = [["Latios"], ["Shedinja"], ["Regice"], "damage"]
        other = [*team[:3][::-1], "damage"]
        return dict(
            races=[
                dict(
                    seed=2,
                    generation=1,
                    arm=arm,
                    champion=team,
                    wins=230,
                    traits=[[team, "near", 0.1, 1]] * 32,
                    entrants=[team, other] * 32,
                )
                for arm in ("evolution", "control")
            ],
            batches=[dict(teams=[team], results=[[[0, i == 4]]]) for i in range(8)],
        )

    monkeypatch.setattr(scale_review, "read_step", load)
    rows = scale_review.recent(tmp_path, 1001)
    assert len(rows) == 1
    assert [a["trios"] for a in rows[0]["arms"]] == [1, 1]
    assert [a["caps"] for a in rows[0]["arms"]] == [0, 1]
    assert rows[0]["arms"][1]["winner_caps"] == 1
    assert rows[0]["arms"][1]["surviving_trios"] == 1
    fig = scale_review.live(rows, 2)
    FigureCanvasAgg(fig).draw()
    assert fig.axes[0].patches[0].get_height() == 0


def test_chart_matches_fixed_selection_receipt():
    report = json.loads(
        (Path(scale_review.__file__).parent / "results/p11-funnel.json").read_text()
    )
    assert report["battles"] == report["steps"] * 7888
    for arm in ("evolution", "control"):
        total = report["aggregate"][arm]["tied_cutoffs_by_round"]
        assert total == [
            sum(s[arm]["tied_cutoffs_by_round"][i] for s in report["seeds"]) for i in range(4)
        ]
    chart = scale_review.funnel(report)
    FigureCanvasAgg(chart).draw()
    assert "98.3%" in [t.get_text() for t in chart.texts]
