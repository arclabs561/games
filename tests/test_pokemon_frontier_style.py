from matplotlib.backends.backend_agg import FigureCanvasAgg

from pokemon.frontier_guide import render
from pokemon.frontier_style import Screen
from pokemon.scale_plot import draw


def test_guide_embeds_escaped_answers_and_images(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(b"abc")
    page = render("# Sheet\n\n**How?** A < B\n\n## Data\n\n**Who?** Team", [("Snapshot", path)])
    assert page.count("<summary>") == 3
    assert "A &lt; B" in page
    assert "data:image/png;base64,YWJj" in page


def test_benchmark_report_preserves_bar_and_sample_data():
    choices = [
        dict(schedule=k, median=2000, rates=[1900, 2000, 2100])
        for k in ("static", "16", "32")
        for _ in range(3)
    ]
    fig = draw(dict(choices=choices))
    FigureCanvasAgg(fig).draw()
    ax = fig.axes[0]
    assert [p.get_height() for p in ax.patches] == [2000] * 9
    assert [list(c.get_offsets()[:, 1]) for c in ax.collections] == [[1900, 2000, 2100]] * 9


def test_screen_does_not_require_portraits(tmp_path):
    screen = Screen("BATTLE TOWER", "LV 50")
    screen.sprite(tmp_path / "missing.png", 20, 40, 144)
    assert len(screen.finish().axes) == 1
