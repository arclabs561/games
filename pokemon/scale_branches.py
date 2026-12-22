"""Connected species prefixes of recurring selection champions."""

import json
from collections import Counter
from pathlib import Path

from pokemon.frontier_style import CREAM, GREEN, MINT, Screen


def branches(rows):
    counts = Counter()
    for row in rows:
        trio = tuple(g[0] for g in row["champion"][:3])
        if len(set(trio)) != 3:
            raise ValueError("Invalid trio")
        for size in range(4):
            counts[trio[:size]] += 1

    def children(prefix, limit):
        options = [
            (p, n) for p, n in counts.items() if len(p) == len(prefix) + 1 and p[:-1] == prefix
        ]
        selected = sorted(options, key=lambda x: (-x[1], x[0]))[:limit]
        return selected, counts[prefix] - sum(n for _, n in selected)

    return counts, children


def draw(rows, art: Path):
    counts, children = branches(rows)
    if not rows:
        raise ValueError("No selection winners")
    info = json.loads((Path(__file__).parent / "results/width.json").read_bytes())["details"]
    s = Screen("WINNER BRANCHES", f"{len(rows):,} champion appearances", height=1600)
    s.text(28, 93, "LEAD / ALL CHAMPIONS", 13, MINT)
    s.text(430, 93, "SECOND / SAME LEAD", 13, MINT)
    s.text(832, 93, "THIRD / SAME PAIR", 13, MINT)
    s.text(
        28,
        121,
        "Of teams with the picks to the left, how many chose this species next? A full bar means all of them.",
        12,
        CREAM,
        bold=False,
    )

    def line(x, y, u, v):
        elbow = (x + u) // 2
        s.rect(x, y - 2, elbow - x, 4, MINT)
        s.rect(elbow - 2, min(y, v), 4, abs(v - y) + 2, MINT)
        s.rect(elbow, v - 2, u - elbow, 4, MINT)

    def card(prefix, n, x, y, width=340, h=86):
        s.panel(x, y - h // 2, width, h)
        name = prefix[-1]
        sprite = art / f"{info[name]['num']}.png"
        s.sprite(sprite, x + 10, y - 34, 68)
        s.text(x + 82, y - 17, name, 13)
        denominator = counts[prefix[:-1]]
        s.text(x + 82, y + 8, f"{n:,} / {denominator:,} · {n / denominator:.1%}", 10, GREEN)
        bar = round((width - 100) * n / denominator)
        s.rect(x + 82, y + 24, width - 100, 4, "#d5e8d9")
        s.rect(x + 82, y + 24, bar, 4, GREEN)

    leads, rest = children((), 3)
    for j, (lead, n) in enumerate(leads):
        center = 350 + 420 * j
        second, omitted = children(lead, 2)
        for k, (pair, m) in enumerate(second):
            y = center - 105 + 210 * k
            line(370, center, 420, y)
            third, tail = children(pair, 2)
            for index, (trio, z) in enumerate(third):
                end = y - 45 + 90 * index
                line(760, y, 810, end)
                card(trio, z, 810, end)
            card(pair, m, 420, y)
            s.text(825, y + 100, f"Other third picks · {tail:,}", 10, CREAM, bold=False)
        card(lead, n, 30, center, h=106)
        s.text(435, center + 160, f"Other second picks · {omitted:,}", 10, CREAM, bold=False)
    s.text(
        30,
        1444,
        f"Other leads omitted · {rest:,} / {len(rows):,} ({rest / len(rows):.1%})",
        12,
        MINT,
    )
    s.text(
        30,
        1482,
        "Top 3 leads → top 2 second picks → top 2 third picks. Rank by appearances.",
        11,
        CREAM,
        bold=False,
    )
    s.text(
        30,
        1514,
        "Repeated champions share ancestors and opponents. Counts are dependent.",
        11,
        CREAM,
        bold=False,
    )
    s.text(
        30,
        1554,
        "Selection archive · both searches · these shares do not estimate battle win rates.",
        11,
        CREAM,
        bold=False,
    )
    return s.finish()
