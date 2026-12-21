"""Render separate six-on-six and pick-one experiment summaries from retained data."""

import argparse
import json
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.style
import numpy as np

from pokemon.dome_figures import BLUE, GREEN, INK, MUTED, axes, page, text


def plot(d, art, duel=False):
    """Show fixed seed-one examples alongside every search seed's fresh score."""
    f = page(
        "Choose one. Fight one." if duel else "Six Pokémon, six-on-six singles",
        "Species preview selects one of three   /   Separate blind single comparison"
        if duel
        else "All six enter battle   /   Five search seeds per method   /   Generation III mechanics",
    )
    widths = [16, 64, 0]
    colors = [GREEN, BLUE, "#b77336"]
    sizes = [c["size"] for c in d["trials"][0]["checkpoints"]]
    text(f, 0.065, 0.81, "Fresh wins across search budgets", 13, INK, True)
    ax = axes(f, [0.075, 0.54, 0.43, 0.22])
    for width, color in zip(widths, colors, strict=True):
        trials = [t for t in d["trials"] if t["width"] == width]
        scores = np.array([[c["test"]["wins"] for c in t["checkpoints"]] for t in trials])
        label = f"Width {width}" if width else "Random"
        ax.plot(sizes, scores.mean(axis=0), marker="o", color=color, label=label, lw=2)
    ax.set(
        xticks=sizes,
        ylim=(0, 56),
        yticks=[0, 14, 28, 42, 56],
        xlabel="Candidate evaluations",
    )
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    text(f, 0.57, 0.81, "Final checkpoint / fresh wins out of 56", 13, INK, True)
    for i, (width, color) in enumerate(zip(widths, colors, strict=True)):
        values = [t["checkpoints"][-1]["test"]["wins"] for t in d["trials"] if t["width"] == width]
        label = f"Width {width}" if width else "Random"
        y = 0.744 - i * 0.058
        text(f, 0.57, y, label, 11, color, True)
        text(
            f,
            0.95,
            y,
            f"{np.mean(values):.1f} mean   /   {min(values)}–{max(values)} range",
            11,
            color,
            align="right",
        )
    lo, hi = d["interval"]
    text(f, 0.57, 0.532, "Width 64 − 16 / paired 95% interval", 10, MUTED)
    text(
        f,
        0.57,
        0.502,
        f"{100 * lo:+.1f} to {100 * hi:+.1f} percentage points",
        12,
        INK,
        True,
    )
    sample = next(t for t in d["trials"] if t["seed"] == 1 and t["width"] == 16)["checkpoints"][-1]
    text(
        f,
        0.055,
        0.425,
        "Prespecified example / seed 1, width 16, final checkpoint",
        12,
        INK,
        True,
    )
    team = sample["team"]
    text(
        f,
        0.055,
        0.39,
        f"Policy {sample['player']}   /   {sample['wins']}/28 selection   /   {sample['test']['wins']}/56 fresh",
        10,
        MUTED,
    )
    for i, name in enumerate(team):
        x = 0.055 + i * (0.88 / len(team))
        picture = art / f"{d['details'][name]['num']}.png"
        a = f.add_axes([x, 0.19, min(0.13, 0.88 / len(team)), 0.17])
        a.imshow(mpimg.imread(picture), interpolation="nearest")
        a.set_axis_off()
        text(f, x, 0.17, name, 11, INK, True)
        text(f, x, 0.139, d["sets"][name]["nature"], 9, MUTED)
    if duel:
        blind = d["blind"]
        text(
            f,
            0.055,
            0.085,
            f"Blind single / {blind['team'][0]} / policy {blind['player']} / {blind['wins']}/28 selection / {blind['test']['wins']}/56 fresh",
            11,
            GREEN,
            True,
        )
        note = "Blind and preview conditions differ. Fresh scores never selected the displayed examples."
    else:
        note = "Fixed sets and sampled opponents. A weak member can survive roster selection when teammates carry the wins."
    text(f, 0.055, 0.037, note, 10, MUTED)
    return f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--singles", type=Path, required=True)
    p.add_argument("--duel", type=Path, required=True)
    p.add_argument("--art", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with matplotlib.style.context("default"):
        for name, source, duel in (
            ("singles", args.singles, False),
            ("duel", args.duel, True),
        ):
            plot(json.loads(source.read_text()), args.art, duel).savefig(
                args.out / f"{name}.png", dpi=150
            )


if __name__ == "__main__":
    main()
