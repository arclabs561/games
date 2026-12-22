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
    scale = max(
        1, int(np.ceil(max(max(wins[i] / total, entries[i] / entries.sum()) for i in order) * 100))
    )
    page = Screen(
        "LEAD BUILDS", f"SELECTION   /   {total:,} races   /   {total * 64:,} entries", 922
    )
    page.panel(16, 78, 1168, 760)
    page.text(44, 111, "TOP EIGHT BY CHAMPION APPEARANCES", 14)
    page.rect(659, 103, 18, 13, GREEN)
    page.text(684, 110, "Champion share", 11, GREEN)
    page.rect(889, 103, 18, 13, VIOLET)
    page.text(915, 110, "Entry share", 11, VIOLET)
    page.text(46, 148, "RANK   LEAD / HELD ITEM", 10)
    page.text(356, 148, "HP ATK DEF SPA SPD SPE", 10)
    page.text(657, 148, "0%", 10)
    page.text(933, 148, f"{scale}%", 10, INK, "right")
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
        for offset, amount, denom, color in [
            (-17, wins[i], total, GREEN),
            (5, entries[i], total * 64, VIOLET),
        ]:
            page.rect(657, y + offset, 276, 13, "#c9d9cf")
            page.rect(657, y + offset, round(276 * 100 * amount / (scale * denom)), 13, color)
        page.text(1150, y - 11, f"{wins[i]:,} / {entries[i]:,}", 12, INK, "right")
        page.text(1150, y + 12, f"{wins[i] / entries[i]:.2%} selected", 10, GREEN, "right")
    page.text(
        37,
        806,
        "Level 50   •   Stats above EVs   •   Both searches   •   One champion per race",
        12,
        NAVY,
    )
    page.text(
        34,
        863,
        "A longer green bar means the lead appears more often among champions than among entrants.",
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
