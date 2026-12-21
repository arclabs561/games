"""Build an offline index for the rendered Dome and Tower studies."""

import argparse
import json
from pathlib import Path

from pokemon.dome_figures import HERE
from pokemon.tower_width import WIDTHS


def build(out):
    d = json.loads((HERE / "results/width.json").read_text())
    charts = [
        ("width", "Wider searches"),
        ("duel", "Pick one"),
        ("singles", "Six on six"),
        ("tower", "Player swaps"),
        ("fitness", "Dome fitness"),
        ("scouting", "Matchups"),
        ("audit", "Battle audit"),
    ]
    options = "".join(
        f'<option value="{w}">' + (f"Width {w:,}" if w else "Random") + "</option>" for w in WIDTHS
    )
    links = "".join(f'<a href="#{k}">{name}</a>' for k, name in charts)
    images = "".join(f'<img id="{k}" src="{k}.png" alt="{name}">' for k, name in charts)
    data = {k: d[k] for k in ("details", "provenance", "trials")}
    template = (HERE / "frontier_gallery.html").read_text()
    result = (
        template.replace("WIDTH_CHOICES", options)
        .replace("PLOT_LINKS", links)
        .replace("PLOT_IMAGES", images)
    )
    result = result.replace(
        "TRIAL_DATA", json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    )
    for name in (
        [k for k, _ in charts]
        + [f"width-{w}-{s}" for w in WIDTHS for s in range(1, 6)]
        + [f"T{i:02}" for i in range(1, 53)]
        + [f"tower-{lv}-{s}" for lv in (50, 60) for s in range(1, 6)]
    ):
        if not (out / (name + ".png")).is_file():
            raise FileNotFoundError(name)
    (out / "index.html").write_text(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    build(p.parse_args().directory)
