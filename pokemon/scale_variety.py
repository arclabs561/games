"""Track species through the actual P11 field, retention and championship."""

import numpy as np

from pokemon.frontier_style import CREAM, GREEN, INK, MINT, VIOLET, Screen
from pokemon.scale_coverage import entrants, extract

STRIDE = 2 * (64 + 32 + 1) * 3


def encode(payload, ids, step):
    field = extract(payload, ids, step)
    result = bytearray()
    for i, race in enumerate(payload["races"]):
        result.extend(field[i * 192 : (i + 1) * 192])
        kept = [t for t, *_ in race["traits"]]
        if (
            len(kept) != 32
            or len(set(map(str, kept))) != 32
            or race["champion"] not in kept
            or any(t not in race["entrants"] for t in kept)
        ):
            raise ValueError("Invalid survivor set")
        for t in [*kept, race["champion"]]:
            result.extend(ids[g[0]] for g in t[:3])
    return bytes(result)


def load(run, coverage):
    return entrants(run, coverage, encode=encode, stride=STRIDE, namespace="retention-v1-")


def describe(names, block):
    def freq(a):
        return np.bincount(a.ravel(), minlength=len(names))

    stages = [block[..., :64, :], block[..., 64:96, :], block[..., 96:, :]]
    entries, kept, wins = map(freq, stages)
    if np.any(kept > entries) or np.any(wins > kept):
        raise ValueError("Stage counts disagree")
    positions = [freq(stages[2][..., i]) for i in range(3)]
    seeds = sum(freq(stages[2][i : i + 1000]) > 0 for i in range(0, len(block), 1000))

    def distinct(a):
        rows = np.sort(a.reshape(-1, a.shape[-2] * 3), axis=1)
        return 1 + (rows[:, 1:] != rows[:, :-1]).sum(axis=1)

    complete = len(block) // 1000
    windows = {}
    for label, span in (("first", slice(0, 100)), ("last", slice(900, 1000))):
        by_seed = stages[2][: 1000 * complete].reshape(complete, 1000, *stages[2].shape[1:])
        windows[label] = [int(np.unique(seed[span]).size) for seed in by_seed]
    return dict(
        races=int(wins.sum() // 3),
        distinct=[int(np.count_nonzero(x)) for x in (entries, kept, wins)],
        leads=int(np.count_nonzero(positions[0])),
        windows=windows,
        median_per_race=[float(np.median(distinct(s))) for s in stages[:2]],
        species={
            name: dict(
                entries=int(entries[i]),
                kept=int(kept[i]),
                wins=int(wins[i]),
                slots=[int(p[i]) for p in positions],
                seeds=int(seeds[i]),
            )
            for i, name in enumerate(names)
        },
    )


def summarize(names, raw, step, winners):
    if not 0 < step <= len(raw) // STRIDE:
        raise ValueError("Incomplete selection prefix")
    data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 2, 97, 3)[:step]
    ids = {n: i for i, n in enumerate(names)}
    if len(winners) != 2 * step:
        raise ValueError("Winner count mismatch")
    for row in winners:
        i = (row["seed"] - 1) * 1000 + row["generation"] - 1
        arm = int(row["arm"] == "control")
        if list(data[i, arm, 96]) != [ids[g[0]] for g in row["champion"][:3]]:
            raise ValueError("Winner differs from payload")
    return dict(
        step=step,
        combined=describe(names, data),
        evolution=describe(names, data[:, :1]),
        control=describe(names, data[:, 1:]),
    )


def draw(report, art, details):
    both = report["combined"]
    names = sorted(
        (n for n, r in both["species"].items() if r["wins"]),
        key=lambda n: (-both["species"][n]["wins"], n),
    )
    h = 294 + 94 * ((len(names) + 3) // 4)
    s = Screen("CHAMPION ROLL", f"{both['races']:,} selection races   /   both searches", h)
    a, b, c = both["distinct"]
    s.text(
        30,
        95,
        f"{a} species entered    >    {b} survived    >    {c} became champions    /    {both['leads']} led",
        14,
        MINT,
    )
    s.text(
        30,
        129,
        "All winning species, in any slot. Each card counts teams that became generation champions.",
        12,
        CREAM,
    )
    s.text(
        30,
        157,
        "E = enhanced evolution     C = control     Bar = share of all champions carrying this species",
        11,
        CREAM,
    )
    for i, name in enumerate(names):
        x = 12 + 294 * (i % 4)
        y = 182 + 94 * (i // 4)
        s.panel(x, y, 289, 90)
        s.sprite(art / f"{details[name]['num']}.png", x + 10, y + 10, 68)
        n = both["species"][name]["wins"]
        s.text(x + 81, y + 23, name, 12)
        s.text(x + 273, y + 23, f"{n:,}", 11, GREEN, "right")
        e = report["evolution"]["species"][name]["wins"]
        s.text(x + 81, y + 49, f"E {e:,}", 10, GREEN)
        s.text(x + 182, y + 49, f"C {n - e:,}", 10, VIOLET)
        s.rect(x + 81, y + 66, 189, 6, "#d2e7da")
        s.rect(x + 81, y + 66, round(189 * n / both["races"]), 6, GREEN)
    s.text(
        28,
        h - 76,
        "Each champion contributes three species. Returning teams count again. Tiny shares round to zero pixels.",
        11,
        CREAM,
    )
    s.text(
        28,
        h - 42,
        "A rare appearance can come from a strong teammate. Inspect the sample sizes before comparing builds.",
        11,
        MINT,
    )
    return s.finish()


def narrowing(report):
    s = Screen("DO TEAMS CONVERGE", "Different species on champions   /   all three slots", 700)
    s.text(
        34,
        95,
        "Green circle = first 100 generations   /   Purple square = final 100 generations per seed",
        12,
        CREAM,
    )
    for x, key, title in [
        (24, "evolution", "ENHANCED EVOLUTION"),
        (610, "control", "BASELINE CONTROL"),
    ]:
        d = report[key]
        s.panel(x, 130, 566, 466)
        s.pixel(x + 32, 156, title, 3, INK)
        w = d["windows"]
        s.text(
            x + 32,
            207,
            f"{len(w['first'])} complete seeds   /   median {np.median(w['first']):g} to {np.median(w['last']):g} species",
            11,
        )
        ax = s.chart(x + 82, 245, 443, 282)
        xvals = np.arange(1, len(w["first"]) + 1)
        ax.vlines(xvals, w["first"], w["last"], colors="#83a8a4", linewidth=2)
        ax.scatter(xvals, w["first"], color=GREEN, s=55, zorder=3)
        ax.scatter(xvals, w["last"], marker="s", color=VIOLET, s=44, zorder=4)
        hi = max(max(a) for k in ("evolution", "control") for a in report[k]["windows"].values())
        ax.set_ylim(0, hi + 1)
        ax.set_yticks(range(0, hi + 2, 1 if hi <= 10 else 2))
        ax.set_xlim(0.5, len(xvals) + 0.5)
        ax.set_xticks(xvals)
        ax.set_ylabel("Distinct species on champions", color=INK)
        s.text(
            x + 32,
            568,
            f"Seed number   /   {sum(a > b for a, b in zip(w['first'], w['last'], strict=True))} of {len(xvals)} seeds lost variety",
            11,
        )
    s.text(
        32,
        629,
        "A point at 3 means every champion in that window had the same three species, in any order.",
        12,
        MINT,
    )
    s.text(
        32,
        663,
        "One point counts species across 100 champions. The same trio can use different items, moves or players.",
        11,
        CREAM,
    )
    return s.finish()


def paired_counts(records):
    reports = {}
    previous = {}
    for record in records:
        for mode, totals in record.items():
            old = previous.get(mode, dict(pairs=0, preferred=0, alternative=0))
            pairs, a, b = [totals[k] - old[k] for k in ("pairs", "preferred", "alternative")]
            if pairs <= 0 or not (0 <= a <= 15 * pairs and 0 <= b <= 15 * pairs):
                raise ValueError("Invalid cumulative sibling counts")
            row = reports.setdefault(mode, dict(by_seed=[]))
            row["by_seed"].append(
                dict(pairs=pairs, preferred=a, alternative=b, points=100 * (a - b) / (15 * pairs))
            )
            row.update(
                **totals,
                points=100 * (totals["preferred"] - totals["alternative"]) / (15 * totals["pairs"]),
            )
        previous = record
    return reports


def sibling_audit(run, step):
    from pokemon.race_store import Store

    # Read immutable receipts only. Opening a writer would advance the pointer.
    reader = Store.__new__(Store)
    reader.root = run / "checkpoints"
    return paired_counts(reader.read(i)[0]["siblings"] for i in range(1000, step + 1, 1000))


def mating_plot(rows):
    modes = [
        ("predict", "Ridge prediction"),
        ("near", "Similar results"),
        ("cover", "Covers losses"),
        ("far", "Different results"),
        ("random", "Random control"),
    ]
    n = len(rows["predict"]["by_seed"])
    page = Screen("MATE CHOICE", f"{n} complete seeds    /    15 shared opponents per pair", 710)
    page.text(30, 96, "Did the preferred child win more often than its random sibling?", 16, CREAM)
    page.panel(20, 128, 1160, 452)
    page.text(48, 164, "MATING RULE", 11)
    page.text(525, 164, "WIN RATE DIFFERENCE  /  PERCENTAGE POINTS", 11, INK, "center")
    page.text(936, 164, "PAIRS", 11, INK, "right")
    page.text(1035, 164, "POOLED", 11, INK, "right")
    page.text(1146, 164, "SEEDS +", 11, INK, "right")
    ax = page.chart(245, 191, 594, 304)
    ax.grid(False)
    ax.grid(axis="x", color="#c3dacf")
    ax.axvline(0, color=INK, lw=1.6)
    limit = max(1, int(np.ceil(max(abs(t["points"]) for r in rows.values() for t in r["by_seed"]))))
    ax.set_xlim(-limit, limit)
    ax.set_xticks(np.linspace(-limit, limit, 9))
    ax.set_ylim(4.5, -0.5)
    ax.set_yticks([])
    for i, (key, label) in enumerate(modes):
        row = rows[key]
        values = [v["points"] for v in row["by_seed"]]
        ax.scatter(values, i + np.linspace(-0.25, 0.25, n), color=VIOLET, s=24, zorder=3)
        ax.scatter(
            [row["points"]], [i], color=GREEN, marker="D", edgecolors="white", s=92, zorder=4
        )
        y = 191 + (i + 0.5) * 304 / 5
        page.text(48, y, label, 11)
        page.text(936, y, f"{row['pairs']:,}", 11, INK, "right")
        page.text(1035, y, f"{row['points']:+.2f}", 11, GREEN, "right")
        page.text(1146, y, f"{sum(x > 0 for x in values)}/{n}", 11, INK, "right")
    page.text(245, 544, "Random sibling better", 11, VIOLET)
    page.text(839, 544, "Preferred child better", 11, GREEN, "right")
    page.text(
        30,
        610,
        "Purple dots = one per seed. Green diamond = all pairs pooled. Seeds + counts positive differences.",
        11,
        MINT,
    )
    page.text(
        30,
        645,
        "Same parent, slot and player. Each sibling faces the same 15 opponents. Shared ancestry limits inference.",
        11,
        CREAM,
    )
    page.text(
        30,
        679,
        "These are first-round scores. A higher score here does not establish stronger final teams.",
        11,
        CREAM,
    )
    return page.finish()
