"""Compare how often a lead entered and how often it headed the winning team."""

import base64
import gzip

import numpy as np

from pokemon.frontier_style import CREAM, GREEN, INK, MINT, NAVY, VIOLET, Screen


def counts(data):
    rows = np.frombuffer(gzip.decompress(base64.b64decode(data["packed"])), dtype="<u2").reshape(
        -1, 4
    )
    won = (rows[:, 3] & 32768) != 0
    if len(rows) != data["step"] * 128 or not np.all(won.reshape(-1, 64).sum(axis=1) == 1):
        raise ValueError("Each race must have one champion among 64 entries")
    n = len(data["builds"])
    return np.bincount(rows[:, 0], minlength=n), np.bincount(rows[won, 0], minlength=n)


def draw(data, art, details):
    entries, wins = counts(data)
    total = int(wins.sum())
    order = sorted(range(len(wins)), key=lambda i: (-int(wins[i]), -int(entries[i]), i))[:8]
    scale = max(4, int(np.ceil(max(100 * wins[i] / entries[i] for i in order))))
    page = Screen(
        "LEAD BUILDS", f"SELECTION   /   {total:,} races   /   {total * 64:,} entries", 922
    )
    page.panel(16, 78, 1168, 760)
    page.text(44, 111, "MOST FREQUENT CHAMPIONS", 14)
    page.text(610, 111, "CHAMPIONS PER 100 ENTRIES", 12, GREEN)
    for tick in range(scale + 1):
        page.text(620 + tick * 300 / scale, 148, tick, 10, INK, "center")
    page.text(46, 148, "RANK   LEAD / HELD ITEM", 10)
    page.text(356, 148, "HP ATK DEF SPA SPD SPE", 10)
    page.text(1150, 148, "CHAMPS / ENTRIES", 10, INK, "right")
    for rank, i in enumerate(order):
        m = data["builds"][i]
        y = 203 + rank * 79
        if rank % 2 == 0:
            page.rect(33, y - 38, 1134, 76, "#e0efe1")
        page.pixel(45, y - 8, str(rank + 1), 3, INK)
        page.sprite(art / f"{details[m['name']]['num']}.png", 73, y - 35, 70)
        page.text(154, y - 11, m["name"], 13)
        page.text(154, y + 12, m["item"] or "No item", 11, GREEN)
        page.text(348, y - 11, " ".join(f"{v:3}" for v in m["stats"]), 11)
        ev = " ".join(f"{v:3}" for v in m["evs"])
        page.text(348, y + 12, ev + " EV", 10, VIOLET)
        page.rect(620, y - 9, 300, 18, "#c9d9cf")
        page.rect(620, y - 9, round(300 * 100 * wins[i] / (entries[i] * scale)), 18, GREEN)
        for tick in range(scale + 1):
            page.rect(round(620 + 300 * tick / scale), y - 14, 1, 28, INK)
        page.rect(round(620 + 300 * 100 / (64 * scale)) - 2, y - 19, 4, 38, VIOLET)
        page.text(1150, y - 11, f"{wins[i]:,} / {entries[i]:,}", 12, INK, "right")
        page.text(1150, y + 12, f"{wins[i] / entries[i]:.2%} selected", 10, GREEN, "right")
    page.text(
        37,
        806,
        "Level 50   •   Stats above EVs   •   Rows ranked by champion count, bars show selection rate",
        12,
        NAVY,
    )
    page.text(
        34,
        863,
        "Purple mark = average across all entries. One of 64 entries becomes champion (1.56 per 100).",
        11,
        MINT,
    )
    page.text(
        34,
        891,
        "Returning teams count again. Teammates, player and matchup difficulty can explain the difference.",
        11,
        CREAM,
    )
    return page.finish()
