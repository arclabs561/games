"""Draw the recorded Dome search, held-out matchups and optional portrait sheets."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.style
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from pokemon.dome_summary import summary
from pokemon.teams_figures import TYPE_COLOR

HERE = Path(__file__).parent
INK = "#16383c"
MUTED = "#50676d"
GREEN = "#00866b"
BLUE = "#5369bc"
CORAL = "#ce5b3e"
PAPER = "#f7f9f4"
GRID = "#d9e3de"


def audit(d):
    """Recount wins from side assignments, including ties as zero wins."""
    candidates = d["candidates"]
    keys = [r["id"] for r in candidates if r["id"] in d["test"]]
    batches = d["records"]
    results = {}
    for i, (r, batch) in enumerate(
        zip(candidates + [{"id": k} for k in keys], batches, strict=True)
    ):
        fresh = i >= len(candidates)
        opponents = d["held" if fresh else "train"]
        if len(batch) != 2 * len(opponents):
            raise ValueError("Incomplete trio batch")
        wins = []
        for j, b in enumerate(batch):
            side = "p2" if j % len(opponents) % 2 else "p1"
            if b["winner"] not in ("p1", "p2", "") or b["win"] != int(b["winner"] == side):
                raise ValueError("Side mismatch")
            wins.append(b["win"])
        if fresh:
            if wins != d["test"][r["id"]]:
                raise ValueError("Fresh scores differ")
            results[r["id"]] = batch
        elif sum(wins) != r["wins"]:
            raise ValueError("Selection scores differ")
    return results


def diagnostics(d):
    batches = audit(d)
    rows = {r["id"]: r for r in d["candidates"]}
    evo, random = (d["history"][-1][k] for k in ("evo", "random"))
    diffs = [r["wins"] - rows[r["parent"]]["wins"] for r in rows.values() if r["parent"]]
    picks = Counter(n for b in batches[evo] for n in b["pairs"][0])
    # Both actions are moves on ordinary turns. Forced replacements have their own request.
    turns = Counter(
        sum(any(a.startswith("move ") for a in pair) for pair in b["actions"])
        for batch in d["records"]
        for b in batch
    )
    a, b = (d["test"][k] for k in (evo, random))
    paired = Counter(zip(a, b, strict=True))
    return dict(
        evo=evo,
        random=random,
        deltas=diffs,
        picks=dict(picks),
        turns=dict(sorted(turns.items())),
        paired=[paired[k] for k in ((1, 1), (1, 0), (0, 1), (0, 0))],
        summary=summary(d),
    )


def text(fig, x, y, label, size=11, color=INK, bold=False, align="left", mono=False):
    fig.text(
        x,
        y,
        label,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        ha=align,
        va="center",
        family="DejaVu Sans Mono" if mono else "DejaVu Sans",
    )


def block(fig, x, y, w, h, color):
    fig.add_artist(
        Rectangle(
            (x, y), w, h, transform=fig.transFigure, facecolor=color, edgecolor="none", zorder=-1
        )
    )


def page(title, subtitle):
    f = Figure(figsize=(12, 7.6), facecolor=PAPER)
    text(f, 0.05, 0.942, title, 21, INK, True)
    text(f, 0.05, 0.89, subtitle, 11, MUTED)
    return f


def axes(f, rect):
    ax = f.add_axes(rect, facecolor=PAPER)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors=MUTED, pad=7)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    return ax


def fitness(d, z):
    f = page(
        "Fitness across six generations",
        "Dome singles   /   48 selection battles per roster   /   4 shared founders, then 4 new rosters per method at each step",
    )
    ax = axes(f, [0.075, 0.477, 0.85, 0.34])
    rows = {r["id"]: r for r in d["candidates"]}
    for key, color, name, shift, marker in [
        ("random", BLUE, "Random", 0.11, "s"),
        ("evo", GREEN, "Evolution", -0.11, "o"),
    ]:
        values = [rows[h[key]]["wins"] for h in d["history"]]
        ax.step(range(len(values)), values, where="post", lw=2.6, color=color)
        ax.text(
            len(values) - 0.91, values[-1], str(values[-1]), color=color, weight="bold", va="center"
        )
        for i in range(1, len(values)):
            scores = sorted(
                r["wins"] for r in rows.values() if r["arm"] == key and r["generation"] == i
            )
            ax.scatter(
                i + shift + np.linspace(-0.055, 0.055, len(scores)),
                scores,
                marker=marker,
                color=color,
                s=48,
                edgecolor=PAPER,
                lw=1,
                zorder=4,
            )
        text(
            f,
            0.57 if key == "evo" else 0.795,
            0.943,
            ("●  " if key == "evo" else "■  ") + name,
            11,
            color,
            True,
        )
    founders = sorted(r["wins"] for r in rows.values() if not r["generation"])
    ax.scatter(np.linspace(-0.07, 0.07, len(founders)), founders, color=INK, s=40, zorder=5)
    ax.set(
        xticks=range(len(values)),
        ylim=(0, 48),
        yticks=[0, 12, 24, 36, 48],
        xlim=(-0.24, len(values) - 0.68),
    )
    text(
        f,
        0.075,
        0.405,
        "Generation     /     Dots and squares show new rosters. Steps track the best score so far.",
        10,
        MUTED,
    )
    text(f, 0.05, 0.322, "Change in wins per swap", 14, INK, True)
    ax = axes(f, [0.075, 0.108, 0.37, 0.16])
    deltas = z["deltas"]
    ax.axhline(0, color=INK, lw=1)
    ax.bar(
        range(len(deltas)),
        sorted(deltas),
        color=[GREEN if x > 0 else CORAL for x in sorted(deltas)],
    )
    ax.set(xticks=[], yticks=[-10, -5, 0, 5], ylim=(-12, 7))
    text(
        f,
        0.05,
        0.048,
        f"{sum(x > 0 for x in deltas)} improved   /   {deltas.count(0)} tied   /   {sum(x < 0 for x in deltas)} declined",
        10,
        MUTED,
    )
    text(f, 0.535, 0.322, "Wins on fresh opponents", 14, INK, True)
    for i, (label, k, c) in enumerate(
        [
            ("Founder", d["history"][0]["evo"], MUTED),
            ("Random", z["random"], BLUE),
            ("Evolution", z["evo"], GREEN),
        ]
    ):
        y = 0.25 - 0.059 * i
        v = d["test"][k]
        text(f, 0.535, y, label + "  " + k, 10, c, True)
        block(f, 0.69, y - 0.012, 0.19, 0.024, GRID)
        block(f, 0.69, y - 0.012, 0.19 * sum(v) / len(v), 0.024, c)
        text(f, 0.95, y, f"{sum(v)}/{len(v)}", 11, c, True, "right")
    lo, hi = z["summary"]["interval"]
    text(
        f,
        0.535,
        0.048,
        f"Evolution − random   /   95% interval  {100 * lo:+.1f} to {100 * hi:+.1f} pp",
        10,
        MUTED,
    )
    return f


def scouting(d, z):
    f = page(
        "Where the two finalists differed",
        "Each column is one fresh opposing trio. Read down to compare the same draw across both methods and both registration slots.",
    )
    ax = axes(f, [0.145, 0.592, 0.8, 0.182])
    mat = np.array([d["test"][k] for k in (z["evo"], z["random"])]).reshape(4, -1)
    ax.grid(False)
    ax.imshow(
        mat,
        aspect="auto",
        interpolation="nearest",
        cmap=mpl.colors.ListedColormap(["#f1c8b9", GREEN]),
        vmin=0,
        vmax=1,
    )
    for j in range(1, mat.shape[1]):
        ax.axvline(j - 0.5, color=PAPER, lw=1)
    for i in range(1, 4):
        ax.axhline(i - 0.5, color=PAPER, lw=4 if i == 2 else 1)
    ax.set_yticks(
        range(4),
        [
            f"{key}   {val.sum():2}"
            for key, val in zip(["Evo A", "Evo B", "Random A", "Random B"], mat, strict=True)
        ],
    )
    ticks = [1, 8, 16, 24, 32, 40, 48]
    ax.set_xticks([x - 1 for x in ticks], ticks)
    for x, label, color in [(0.145, "Win", GREEN), (0.235, "Loss or draw", "#f1c8b9")]:
        block(f, x, 0.813, 0.015, 0.024, color)
        text(f, x + 0.022, 0.825, label, 10)
    text(f, 0.945, 0.825, "Both trios face all 48 opponents", 10, MUTED, False, "right")
    a, b, c, e = z["paired"]
    text(
        f,
        0.145,
        0.501,
        f"Both won  {a}       Evolution only  {b}       Random only  {c}       Neither won  {e}",
        12,
        INK,
        True,
    )
    text(f, 0.05, 0.398, "Who got picked?", 14, INK, True)
    text(f, 0.05, 0.35, "Evolved finalist   /   2 picks from each trio", 10, MUTED)
    team = next(r["team"] for r in d["candidates"] if r["id"] == z["evo"])
    for i, n in enumerate(team):
        y = 0.296 - 0.044 * i
        text(f, 0.05, y, "AB"[i // 3] + "   " + n, 10)
        count = z["picks"].get(n, 0)
        block(f, 0.19, y - 0.009, 0.195, 0.018, GRID)
        block(
            f, 0.19, y - 0.009, 0.195 * count / len(d["held"]), 0.018, GREEN if i < 3 else "#528985"
        )
        text(f, 0.45, y, f"{count}/48", 10, INK, True, "right")
    text(f, 0.53, 0.398, "Battle length", 14, INK, True)
    text(
        f,
        0.53,
        0.35,
        f"{sum(z['turns'].values()):,} battles   /   Forced replacements excluded",
        10,
        MUTED,
    )
    ax = axes(f, [0.58, 0.121, 0.367, 0.176])
    ax.bar(list(z["turns"]), list(z["turns"].values()), color=BLUE)
    ax.set_xticks(range(2, max(z["turns"]) + 1, 2))
    text(f, 0.58, 0.045, "Turns with a move request", 10, MUTED)
    return f


def members(f, d, team, art, top=0.474):
    for i, n in enumerate(team):
        x = 0.033 + (i % 3) * 0.315
        y = top - (i // 3) * 0.401
        s, m = d["sets"][n], d["details"][n]
        block(f, x, y, 0.303, 0.377, "#f6f6e6")
        block(f, x, y + 0.212, 0.303, 0.165, "#a1e3c5")
        for j in range(23):
            block(f, x, y + 0.212 + j * 0.007, 0.303, 0.002, "#8edaba")
        ax = f.add_axes((x + 0.002, y + 0.219, 0.10, 0.15))
        ax.imshow(mpimg.imread(art / f"{m['num']}.png"), interpolation="nearest")
        ax.set_axis_off()
        text(f, x + 0.108, y + 0.342, n, 15, INK, True)
        text(f, x + 0.108, y + 0.309, f"Lv. {s['level']}   /   {s['nature']}", 10, INK, True)
        text(f, x + 0.108, y + 0.277, re.sub("([a-z])([A-Z])", r"\1 \2", s["ability"]), 10)
        text(f, x + 0.108, y + 0.245, s["item"] or "No item", 10)
        for j, move in enumerate(m["moves"]):
            u = x + 0.012 + 0.144 * (j % 2)
            v = y + 0.182 - 0.037 * (j // 2)
            block(f, u, v - 0.01, 0.007, 0.02, TYPE_COLOR[move["type"].lower()])
            text(f, u + 0.012, v, move["name"], 10, INK, True)
        for j, (stat, short) in enumerate(
            zip(
                ("hp", "atk", "def", "spa", "spd", "spe"),
                ["HP", "Atk", "Def", "SpA", "SpD", "Spe"],
                strict=True,
            )
        ):
            u = x + 0.052 + j * 0.044
            text(f, u, y + 0.105, short, 9, MUTED, True, "center", True)
            for h, k in enumerate(("stats", "ivs", "evs")):
                v = y + 0.077 - 0.028 * h
                if not j:
                    text(f, x + 0.009, v, ["Stat", "IV", "EV"][h], 9, MUTED, True, mono=True)
                text(f, u, v, str((m if h == 0 else s)[k][stat]), 10, INK, h == 0, "center", True)


def roster(d, key, art):
    r = next(r for r in d["candidates"] if r["id"] == key)
    f = Figure(figsize=(13.5, 9), facecolor="#123c38")
    text(f, 0.035, 0.945, "BATTLE DOME    /    " + key, 21, "#faf7d5", True, mono=True)
    text(
        f,
        0.035,
        0.895,
        f"GENERATION {r['generation']:02}    •    "
        + ("FROM " + r["parent"] if r["parent"] else "RANDOM DRAW"),
        12,
        "#9ae1bc",
        True,
        mono=True,
    )
    fresh = d["test"].get(key)
    text(f, 0.965, 0.942, f"{r['wins']}/48 selection", 16, "#faf7d5", True, "right")
    text(
        f,
        0.965,
        0.893,
        f"{sum(fresh)}/{len(fresh)} fresh"
        if fresh
        else "Fresh test pending"
        if not d["test"]
        else "No fresh test",
        12,
        "#9ae1bc",
        False,
        "right",
    )
    members(f, d, r["team"], art)
    text(
        f,
        0.033,
        0.035,
        "TRIO A   /   TOP ROW       TRIO B   /   BOTTOM ROW",
        10,
        "#9ae1bc",
        True,
        mono=True,
    )
    text(
        f,
        0.965,
        0.035,
        "Gen III singles    •    Emerald portraits via PokeAPI",
        10,
        "#9ae1bc",
        False,
        "right",
    )
    return f


def render(d, out, art=None, all_teams=False):
    out.mkdir(exist_ok=True, parents=True)
    z = diagnostics(d)
    with matplotlib.style.context("default"):
        for name, plot in [("fitness", fitness), ("scouting", scouting)]:
            plot(d, z).savefig(out / f"{name}.png", dpi=150)
        if art:
            keys = [r["id"] for r in d["candidates"]] if all_teams else [z["evo"]]
            for key in keys:
                roster(d, key, art).savefig(out / f"{key}.png", dpi=144)
    (out / "diagnostics.json").write_text(json.dumps(z, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=HERE / "results/dome.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--portraits", type=Path)
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    render(json.loads(args.input.read_text()), args.out, args.portraits, args.all)
