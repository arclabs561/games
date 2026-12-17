"""Re-score the saved Oklab shelves under CIEDE2000, then optimize the new cost.

Run ``python -m maps.shelf_distance`` to write results/shelf-distance.json.
The existing SOM and t-SNE are held fixed. Their algorithms are not retrained
using a different geometry. The integer program solves the new cost directly.
"""

import json
from pathlib import Path

import numpy as np

from maps import color_difference, colors, data, draw, paths, study

OUT = Path(__file__).parent / "results" / "shelf-distance.json"
EXAMPLE = ["black", "midnightblue", "darkslategray"]
FIGURE = Path(__file__).parent / "figures" / "shelf-distance.svg"


def assess(order: list[int], distances: np.ndarray) -> dict:
    """Both meanings of smoothness for one ordering under one color difference."""
    jumps = distances[order[:-1], order[1:]]
    return {"total": round(float(jumps.sum()), 9), "largest": round(float(jumps.max()), 9)}


def results(optimal: list[int] | None = None) -> dict:
    """Compare every saved ordering, and the two new orders, in both sets of units."""
    names, hexes = data.css_shelf()
    oklab = colors.distances(colors.oklab(hexes))
    cie = color_difference.differences(hexes)
    if optimal is None:
        optimal = paths.canonical(paths.exact_path(cie)[1])
    original = {name: row["order"] for name, row in study.stored()["css"].items()}
    orders = original | {
        "CIEDE2000 greedy + 2-opt": paths.nn_two_opt(cie),
        "CIEDE2000 shortest": optimal,
    }
    costs = {"Oklab": oklab, "CIEDE2000": cie}
    ix = [names.index(name) for name in EXAMPLE]
    black = names.index("black")
    return {
        "white": "D65, CIELAB without chromatic adaptation",
        "factors": {"kL": 1, "kC": 1, "kH": 1},
        "colors": len(names),
        "orders": {
            name: ({"order": order} if name == "CIEDE2000 shortest" else {})
            | {key: assess(order, d) for key, d in costs.items()}
            for name, order in orders.items()
        },
        "three_books": {
            "names": EXAMPLE,
            "distances": {key: np.round(d[np.ix_(ix, ix)], 9).tolist() for key, d in costs.items()},
            "best": {
                key: [
                    EXAMPLE[i]
                    for i in paths.canonical(paths.brute_force_path(d[np.ix_(ix, ix)])[1])
                ]
                for key, d in costs.items()
            },
        },
        "black_nearest": {
            key: names[min((i for i in range(len(names)) if i != black), key=lambda i: d[black, i])]
            for key, d in costs.items()
        },
    }


def draw_example(record: dict, target: Path = FIGURE) -> None:
    """Show the same three named colors in the two optimum orders."""
    orders = {
        key: [EXAMPLE.index(n) for n in order]
        for key, order in record["three_books"]["best"].items()
    }
    hexes = [colors.css_colors()[name] for name in EXAMPLE]
    names = ("Black", "Blue", "Gray")
    with draw.style():
        fig, axes = draw.plt.subplots(1, 2, figsize=(6, 2.45))
        fig.subplots_adjust(left=0, right=1, top=0.99, bottom=0.22, wspace=0)
        for ax, (label, order) in zip(axes, orders.items(), strict=True):
            draw.draw_shelf(ax, hexes, order)
            # The spines have fixed sizes across both shelves. Label each one in place.
            for patch, i in zip(ax.patches, order, strict=True):
                ax.text(
                    patch.get_x() + patch.get_width() / 2,
                    0.35,
                    names[i],
                    ha="center",
                    va="center",
                    rotation=90,
                    color="white",
                    fontsize=18,
                )
            ax.text(0.5, -0.13, label, transform=ax.transAxes, ha="center", fontsize=17)
        draw.save_svg(fig, target)
        # Matplotlib leaves a space before each line break inside SVG paths.
        lines = target.read_text().splitlines()
        target.write_text("".join(line.rstrip() + "\n" for line in lines))


if __name__ == "__main__":
    record = results()
    OUT.write_text(json.dumps(record, indent=1) + "\n")
    draw_example(record)
    print(OUT)
