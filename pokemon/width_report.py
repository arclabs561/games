"""Rebuild P6 checkpoints from choices and render width comparisons and team cards."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.style
import numpy as np
from matplotlib.figure import Figure

from pokemon.dome_figures import BLUE, GREEN, HERE, INK, MUTED, axes, members, page, text
from pokemon.tower import interval, streaks
from pokemon.tower_width import BUDGETS, WIDTHS, field, select

COLORS = (GREEN, BLUE, "#aa5b17", "#904e98", MUTED)
LABELS = [f"Width {w:,}" if w else "Random" for w in WIDTHS]


def verify(d, trace, singles=False):
    if not __debug__:
        raise RuntimeError("Recount requires assertions")
    assert field(d["details"], singles) == d["panels"]
    cache = {}
    counts = Counter()
    weather = Counter()
    with trace.open() as f:
        for line in f:
            split, key, batch = json.loads(line)
            wins = []
            assert len(set(key[:-1])) == (6 if singles else 3)
            for i, (opponent, battle) in enumerate(zip(d["panels"][split], batch, strict=True)):
                assert battle["pairs"] == [key[:-1], opponent]
                assert battle["winner"] in ("p1", "p2", "")
                win = int(battle["winner"] == ("p2" if i % 2 else "p1"))
                assert win == battle["win"]
                assert not (battle["capped"] and battle["winner"])
                wins.append(win)
                counts[split] += 1
                counts["capped"] += battle["capped"]
                counts["ties"] += not battle["winner"] and not battle["capped"]
                weather.update(battle["weather"])
            assert (split, tuple(key)) not in cache
            cache[split, tuple(key)] = wins
    assert counts["selection"] + counts["test"] == d["battles"] and counts["capped"] == d["capped"]

    def score(keys, split):
        assert split == "selection"
        return [sum(cache[split, k]) for k in keys]

    trials = select(sorted(d["sets"]), score, singles)
    used = set()
    for t in trials:
        for key, _ in t.pop("records"):
            used.add(("selection", key))
        for c in t["checkpoints"]:
            key = "test", (*c["team"], c["player"])
            used.add(key)
            c["test"] = streaks(cache[key])
    assert used == set(cache)
    assert json.loads(json.dumps(trials)) == d["trials"]
    values = {w: [t["checkpoints"][-1]["test"] for t in trials if t["width"] == w] for w in WIDTHS}
    assert (
        interval(
            [
                dict(test=dict(selected_chosen=a, founder_base=b))
                for a, b in zip(values[64 if singles else 1024], values[16], strict=True)
            ]
        )
        == d["interval"]
    )
    return dict(counts=dict(counts), weather=dict(weather), unique_batches=len(used))


def cells(d, width):
    return [r["checkpoints"] for r in d["trials"] if r["width"] == width]


def report(d):
    rows = []
    for w in WIDTHS:
        attempts = cells(d, w)
        for i, n in enumerate(BUDGETS):
            cs = [r[i] for r in attempts]
            tests = [r["test"] for r in cs]
            rows.append(
                dict(
                    width=w,
                    budget=n,
                    selection=sum(r["wins"] for r in cs),
                    fresh=sum(t["wins"] for t in tests),
                    per_seed=[t["wins"] for t in tests],
                    perfect=sum(t["clears"] for t in tests),
                    longest=max(t["longest"] for t in tests),
                    ceiling=sum(c["wins"] == 14 for c in cs),
                )
            )
    return rows


def plot(d):
    f = page(
        "Does a wider search build a better trio?",
        "Level 50   /   209 species   /   5 paired seeds   /   One evaluation tests an ordered trio and its player on 14 opponents.",
    )
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        text(f, 0.055 + i * 0.188, 0.819, label, 11, color, True)
    for j, title in enumerate(["Selection wins  /  14", "Fresh wins  /  56"]):
        left = 0.065 + j * 0.49
        text(f, left, 0.74, title, 13, INK, True)
        ax = axes(f, [left + 0.02, 0.395, 0.367, 0.287])
        for i, (w, color) in enumerate(zip(WIDTHS, COLORS, strict=True)):
            ys = np.array(
                [[c["test"]["wins"] if j else c["wins"] for c in row] for row in cells(d, w)]
            )
            x = np.array(BUDGETS)
            ax.plot(
                x,
                ys.mean(axis=0),
                color=color,
                lw=2,
                marker="os^DX"[i],
                ms=6,
                ls="--" if not w else "-",
            )
        ax.set_xticks(BUDGETS, ["128", "512", "1,024", "2,048"])
        ax.set_xlabel("Evaluations per search", color=MUTED)
    rows = report(d)
    text(f, 0.055, 0.265, "After 2,048 evaluations", 12, INK, True)
    for x, title in zip([0.32, 0.47, 0.62, 0.77, 0.92], LABELS, strict=True):
        text(f, x, 0.264, title, 10, MUTED, True, "center")
    for j, title in enumerate(["Fresh wins, mean", "Range across seeds", "Perfect sets / 40"]):
        y = 0.207 - 0.044 * j
        text(f, 0.055, y, title, 10)
        for i, w in enumerate(WIDTHS):
            row = next(r for r in rows if r["width"] == w and r["budget"] == max(BUDGETS))
            v = row["per_seed"]
            value = [f"{np.mean(v):.1f}", f"{min(v)}–{max(v)}", str(row["perfect"])][j]
            text(f, 0.32 + i * 0.15, y, value, 11, COLORS[i], True, "center")
    lo, hi = d["interval"]
    last = {r["width"]: r["fresh"] for r in rows if r["budget"] == max(BUDGETS)}
    change = (last[1024] - last[16]) / (len(cells(d, 16)) * len(d["panels"]["test"]))
    text(
        f,
        0.055,
        0.047,
        f"Width 1,024 minus 16   /   {100 * change:+.1f} percentage points on fresh games   /   paired 95% interval {100 * lo:+.1f} to {100 * hi:+.1f}",
        10,
        INK,
        True,
    )
    return f


def location(source):
    if source.startswith("wild_encounters.json/"):
        _, place, method = source.split("/")
        return (
            place.removeprefix("MAP_").replace("_", " ").replace("ROUTE", "ROUTE ").title()
            + " · "
            + method.removesuffix("_mons").replace("_", " ")
        )
    return {
        "src/roamer.c": "Choose blue after the League · roaming encounter",
        "data/maps/MossdeepCity_StevensHouse/scripts.inc": "Steven’s house in Mossdeep City · postgame gift",
        "data/maps/AncientTomb/scripts.inc": "Ancient Tomb · sealed chamber puzzle",
        "data/maps/RustboroCity_DevonCorp_2F/scripts.inc": "Devon Corporation in Rustboro · revive fossil",
    }.get(source, source)


def card(d, t, art):
    f = Figure(figsize=(13.5, 9), facecolor="#123c38")
    c = t["checkpoints"][-1]
    stats = c["test"]
    label = f"WIDTH {t['width']:,}" if t["width"] else "RANDOM"
    text(
        f,
        0.033,
        0.94,
        f"BATTLE TOWER   /   {label}   /   SEED {t['seed']}",
        19,
        "#faf7d5",
        True,
        mono=True,
    )
    text(
        f,
        0.033,
        0.884,
        f"Lv. 50    •    {c['player']} player    •    {c['wins']}/14 selection    •    {stats['wins']}/56 fresh    •    best run {stats['longest']}",
        13,
        "#9ae1bc",
        True,
    )
    members(f, d, c["team"], art, 0.465)
    text(f, 0.033, 0.410, "Fresh games   /   Eight sets of seven", 13, "#faf7d5", True)
    for j, v in enumerate(stats["blocks"]):
        x = 0.033 + j * 0.118
        text(f, x, 0.362, f"Set {j + 1}   {v}/7", 10, "#9ae1bc", True)
        for k in range(7):
            f.add_artist(mpl_box(x + k * 0.014, 0.315, k < v))
    text(f, 0.033, 0.245, "Where to get the team", 13, "#faf7d5", True)
    for j, n in enumerate(c["team"]):
        route = d["routes"][n]["evolution_route"]
        source = d["routes"][route[0]]["source"]
        text(f, 0.033, 0.192 - 0.051 * j, " → ".join(route), 11, "#9ae1bc", True)
        text(
            f,
            0.40,
            0.192 - 0.051 * j,
            location(source),
            10,
            "#faf7d5",
        )
    text(
        f,
        0.033,
        0.034,
        "One Emerald save    /    Selection order is lead first. Blocks show win counts, not win order.    /    Art via PokeAPI",
        10,
        "#9ae1bc",
    )
    return f


def mpl_box(x, y, win):
    from matplotlib.patches import Rectangle

    return Rectangle(
        (x, y), 0.011, 0.023, facecolor="#8ae9bd" if win else "#496863", edgecolor="none"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=HERE / "results/width.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trace", type=Path)
    p.add_argument("--portraits", type=Path)
    args = p.parse_args()
    d = json.loads(args.input.read_text())
    args.out.mkdir(exist_ok=True, parents=True)
    if args.trace:
        checks = verify(d, args.trace)
        (args.out / "width-check.json").write_text(json.dumps(checks, indent=2) + "\n")
    (args.out / "width-summary.json").write_text(json.dumps(report(d), indent=2) + "\n")
    with matplotlib.style.context("default"):
        plot(d).savefig(args.out / "width.png", dpi=150)
        if args.portraits:
            for t in d["trials"]:
                card(d, t, args.portraits).savefig(
                    args.out / f"width-{t['width']}-{t['seed']}.png", dpi=144
                )
