"""Publish a review gallery from completed Tower races and fixed diagnostic slices."""

import argparse
import gzip
import json
import statistics
from datetime import datetime
from pathlib import Path

import matplotlib.style
from matplotlib.ticker import MaxNLocator

from pokemon import figure_book, p18_phone, scale_radar, selection_readings
from pokemon.frontier_style import CREAM, GREEN, INK, MINT, ORANGE, Screen
from pokemon.overnight import Box
from pokemon.race_snapshot import draw
from pokemon.race_snapshot import paired as history
from pokemon.scale_audit import ARMS, read_step, verify


def recent(run, step):
    """Read one matched checkpoint per pair. Never combine restart windows."""
    rows = []
    for k in range(max(step - 99, (step - 1) // 1000 * 1000 + 1), step + 1):
        p = read_step(run / "checkpoints", k)
        values = []
        for i, arm in enumerate(ARMS):
            r = p["races"][i]
            verify((r["seed"] - 1) * 1000 + r["generation"] == k and r["arm"] == arm, "wrong race")
            trios = {tuple(sorted(g[0] for g in t[:3])) for t in r["entrants"]}
            verify(len(r["entrants"]) == 64, "missing entrants")
            caps = sum(
                b[1]
                for batch in p["batches"][4 * i : 4 * i + 4]
                for row in batch["results"]
                for b in row
            )
            winner_caps = sum(
                b[1]
                for batch in p["batches"][4 * i : 4 * i + 4]
                for b in batch["results"][batch["teams"].index(r["champion"])]
            )
            survivors = len({tuple(sorted(g[0] for g in t[:3])) for t, *_ in r["traits"]})
            values.append(
                dict(
                    winner_caps=winner_caps,
                    surviving_trios=survivors,
                    wins=r["wins"],
                    trios=len(trios),
                    caps=caps,
                    team=[g[0] for g in r["champion"][:3]],
                    player=r["champion"][3],
                )
            )
        rows.append(dict(generation=r["generation"], arms=values))
    return rows


def live(rows, seed):
    page = Screen("PAIRED SELECTION", f"SEED {seed:02}   /   LAST {len(rows)} GENERATIONS", 850)
    x = [row["generation"] for row in rows]
    diff = [r["arms"][0]["wins"] - r["arms"][1]["wins"] for r in rows]
    page.text(25, 95, "ENHANCED MINUS BASELINE   /   POSITIVE FAVORS ENHANCED", 12, MINT)
    page.text(1174, 95, f"MEDIAN   {statistics.median(diff):+g} WINS", 12, CREAM, "right")
    for j, (title, desc) in enumerate(
        [
            ("WIN GAP", "out of 233 games"),
            ("DIVERSITY", "trios in 64 entries"),
            ("TURN CAPS", "out of 3,944 games"),
        ]
    ):
        y = 120 + 222 * j
        page.panel(18, y, 1164, 212)
        page.pixel(44, y + 43, title, 3, INK)
        page.text(44, y + 91, desc, 11)
        ax = page.chart(300, y + 26, 842, 144)
        if j == 0:
            ax.bar(x, diff, width=0.89, color=[GREEN if d >= 0 else ORANGE for d in diff])
            ax.axhline(0, color=INK, lw=0.9)
            page.text(44, y + 133, f"{sum(d > 0 for d in diff)} ahead", 11, GREEN)
            page.text(44, y + 162, f"{sum(d < 0 for d in diff)} behind", 11, ORANGE)
        else:
            for idx, (arm, c) in enumerate([("Enhanced", GREEN), ("Baseline", ORANGE)]):
                v = [r["arms"][idx]["trios" if j == 1 else "caps"] for r in rows]
                ax.plot(
                    x,
                    v,
                    color=c,
                    lw=1.9,
                    marker="s" if len(x) < 15 else None,
                    ls="--" if idx else "-",
                )
                other = rows[-1]["arms"][idx]["surviving_trios" if j == 1 else "winner_caps"]
                label = "kept" if j == 1 else "winner"
                page.text(42, y + 133 + idx * 29, f"{arm} {v[-1]} / {other} {label}", 9.5, c)
            ax.set_ylim(bottom=0, top=None)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
        if len(x) < 8:
            ax.set_xticks(x)
    page.text(
        600,
        816,
        "Generation   /   Latest counts at left show all entries vs survivors for trios, all games vs the winner for caps.",
        10,
        CREAM,
        "center",
    )
    return page.finish()


def funnel(data):
    page = Screen("WHO ADVANCES", "STUDY 11   /   SEEDS 1-3", 640)
    page.text(25, 96, "3,000 RACES PER SEARCH   /   TIES BROKEN BY INITIAL SHUFFLE", 12, MINT)
    page.panel(18, 125, 1164, 414)
    page.pixel(46, 153, "TIES AT THE CUT", 3, INK)
    for i, name in enumerate(["Stage", "Entries", "New games", "Total", "Enhanced", "Baseline"]):
        page.text([46, 160, 300, 466, 620, 894][i], 223, name, 12)
    total = 0
    for j, (n, g) in enumerate(zip(data["entrants_by_round"], data["rounds"], strict=True)):
        total += g
        y = 277 + 68 * j
        for x, t in zip(
            (46, 160, 300, 466), (j + 1, f"{n} to {n // 2 if j < 3 else 1}", g, total), strict=True
        ):
            page.text(x, y, t, 13)
        for i, arm in enumerate(ARMS):
            p = data["aggregate"][arm]["tied_cutoffs_by_round"][j] / data["steps"]
            x = 620 + i * 274
            page.rect(x, y - 10, 153, 20, "#d6e4dc")
            page.rect(x, y - 10, round(153 * p), 20, (GREEN, ORANGE)[i])
            page.text(x + 165, y, f"{p:.1%}", 12)
    page.text(
        600,
        573,
        "A tie means equal cumulative wins across the last included and first excluded positions.",
        11,
        CREAM,
        "center",
    )
    page.text(
        600,
        606,
        "The shuffle settles those positions. Other entrants may still be far apart.",
        11,
        MINT,
        "center",
    )
    return page.finish()


def radius(data):
    row = next(r for r in data["arms"]["Evolution"] if r["name"] == "Metagross")
    page = Screen("METAGROSS", "ENHANCED   /   SEEDS 1-3", 680)
    page.text(26, 96, "HOW MUCH CHANGED FROM THE MOST COMMON EXAMPLE?", 12, MINT)
    for j, (title, field) in enumerate(
        [("BUILD EDITS", "build_shells"), ("PARTNER SWAPS", "partner_shells")]
    ):
        x = 18 + j * 588
        page.panel(x, 124, 575, 416)
        page.pixel(x + 24, 148, title, 3, INK)
        page.text(x + 24, 209, "Distance", 10)
        page.text(x + 177, 209, "Observed / possible", 10)
        page.text(x + 542, 209, "Entries", 10, INK, "right")
        for i, cell in enumerate(row[field]):
            y = 249 + i * 75
            a, b = cell["seen"], cell["possible"]
            page.text(x + 52, y, i, 13)
            page.text(x + 177, y, f"{a:,} / {b:,}" if b else "No options", 12)
            page.text(x + 542, y, f"{cell['entries']:,}", 12, INK, "right")
            if b:
                page.rect(x + 26, y + 21, 514, 10, "#d6e4dc")
                page.rect(x + 26, y + 21, round(514 * a / b), 10, GREEN if j == 0 else ORANGE)
    page.text(
        26,
        579,
        "Build edits change item, EV spread or move option. The two anchors are chosen separately.",
        11,
        CREAM,
    )
    page.text(26, 616, "Most common partners   /   " + " + ".join(row["anchor_partners"]), 12, MINT)
    page.text(
        26, 651, "Bars show distinct coverage. Entry counts include returning parents.", 10, CREAM
    )
    return page.finish()


def alternatives(data):
    options = selection_readings.lead_options(data)
    page = Screen("LEAD SWAPS", "ENHANCED   /   SEEDS 1-3", 680)
    page.text(
        26, 96, "LATIOS VS OTHER LEADS   /   FIVE ALTERNATIVES WITH MOST SHARED PANELS", 10, MINT
    )
    page.panel(18, 124, 1164, 411)
    for x, t in [
        (45, "Other lead"),
        (235, "Panels"),
        (339, "Uncapped"),
        (488, "Latios only"),
        (713, "Other only"),
        (891, "Both"),
        (976, "Neither"),
        (1081, "Capped"),
    ]:
        page.text(x, 160, t, 10)
    for x, t in [(468, "100%"), (565, "50%"), (662, "0"), (759, "50%"), (856, "100%")]:
        page.text(x, 193, t, 9, INK, "center")
        page.rect(x, 210, 1, 310, "#c7d8d0")
    for i, r in enumerate(options):
        both, a, b, neither, caps, _ = r["counts"]
        y = 232 + i * 63
        if r["b"] == "Latios":
            a, b = b, a
        page.text(45, y, r["b"] if r["a"] == "Latios" else r["a"], 11)
        exposure = sum(r["counts"][:4])
        for x, count in [
            (267, r["panels"]),
            (385, exposure),
            (911, both),
            (1007, neither),
            (1114, caps),
        ]:
            page.text(x, y, count, 10, INK, "center")
        scale = 194 / max(1, exposure)
        page.rect(662, y - 18, 2, 36, INK)
        page.rect(662 - round(a * scale), y - 10, round(a * scale), 20, GREEN)
        page.rect(664, y - 10, round(b * scale), 20, ORANGE)
        page.text(648 - round(a * scale), y, a, 10, GREEN, "right")
        page.text(678 + round(b * scale), y, b, 10, ORANGE)
    page.text(
        26,
        580,
        "Bars divide one-sided wins by uncapped comparisons. Numbers are counts.",
        11,
        CREAM,
    )
    page.text(
        26,
        617,
        "Each panel has 15 games and can supply many contrasts. These comparisons are correlated.",
        11,
        MINT,
    )
    page.text(
        26,
        650,
        "Same bench and player within each contrast. The changed lead includes its own item, moves and EVs.",
        10,
        CREAM,
    )
    return page.finish()


def save(fig, path):
    tmp = path.with_suffix(".part")
    fig.savefig(tmp, format="png", dpi=115)
    tmp.replace(path)


def publish(out, text):
    if out.suffix == ".html":
        from pokemon.gallery_theme import theme

        text = theme(text)
    temp = out.with_suffix(".part")
    temp.write_text(text)
    temp.replace(out)


def streak_gallery(finalists, repeat, portraits):
    """Derive display statistics from complete paired streak observations."""
    teams = []
    pictures = {}
    sequences = repeat["rows"]
    identities = repeat["summary"]["teams"]
    verify(bool(finalists) and bool(sequences), "Empty streak field")
    verify(len(identities) == len(finalists), "Missing team identities")
    seen = set()
    level = None
    for i, (entry, identity) in enumerate(zip(finalists, identities, strict=True)):
        key = (entry["seed"], entry["arm"])
        verify(key not in seen, "Duplicate team identity")
        seen.add(key)
        verify(
            (identity["index"], identity["seed"], identity["arm"]) == (i, *key),
            "Streak team order",
        )
        verify(len(entry["team"]) == 3, "Expected a trio")
        for member in entry["team"]:
            current = member["level"]
            verify(type(current) is int and 1 <= current <= 100, "Invalid level")
            level = current if level is None else level
            verify(current == level, "Mixed levels")
            name = member["species"]
            verify(name in portraits, "Missing portrait")
            pictures[name] = portraits[name]
        teams.append(dict(team=entry["team"], scores=[]))
    route_ids = set()
    for sequence in sequences:
        route = sequence["i"]
        verify(type(route) is int and route >= 0 and route not in route_ids, "Invalid route ID")
        route_ids.add(route)
        scores = sequence["scores"]
        verify(len(scores) == len(teams), "Incomplete score row")
        verify(all(type(x) is int and 0 <= x <= 70 for x in scores), "Invalid streak score")
        for team, score in zip(teams, scores, strict=True):
            team["scores"].append(score)
    totals = [sum(team["scores"]) for team in teams]
    for team, total in zip(teams, totals, strict=True):
        team.update(
            rank=1 + sum(other > total for other in totals),
            mean=total / len(sequences),
            silver=sum(w >= 35 for w in team["scores"]),
        )
    return dict(teams=teams, pictures=pictures, level=level)


def order_panel(data):
    """Pair orders by lead, requiring the same three intact builds on every row."""
    from itertools import permutations

    teams, scores = data["teams"], data["scores"]
    verify(len(teams) == len(scores) == 6 and len(teams[0]) == 3, "Order field")
    names = [m["species"] for m in teams[0]]
    verify(
        len(set(names)) == 3 and teams == [list(t) for t in permutations(teams[0])],
        "Order identity",
    )
    n = len(scores[0])
    verify(
        n > 0
        and all(
            len(row) == n and all(type(x) is int and 0 <= x <= 70 for x in row) for row in scores
        ),
        "Order scores",
    )
    return dict(names=names, scores=scores, items=[m["item"] for m in teams[0]])


def ordered_finalists(data, pictures):
    from itertools import permutations

    from pokemon.p81_analysis import summarize

    scores = data["scores"]
    result = summarize(scores, data["picks"])
    entries = []
    for i, base in enumerate(data["originals"]):
        for k, party in enumerate(permutations(base)):
            entries.append(dict(team=list(party), seed=i, arm=k))
    inventory = [dict(index=i, seed=r["seed"], arm=r["arm"]) for i, r in enumerate(entries)]
    rows = [dict(i=i, scores=list(col)) for i, col in enumerate(zip(*scores, strict=True))]
    group = streak_gallery(entries, dict(rows=rows, summary=dict(teams=inventory)), pictures)
    return dict(**group, study="P81", primary=result["primary"], picks=data["picks"])


def order_examples():
    """First records of the first test group, chosen independently of score."""
    from pokemon.p83 import ORDERS, archived_blocks

    results = Path(__file__).parent / "results"
    with gzip.open(results / "p81-screen.json.gz") as stream:
        names = sorted(json.load(stream)["presets"])
    training = json.loads((results / "p84.json").read_bytes())["training_blocks"]
    ids, scores = list(archived_blocks())[training]
    return [
        [
            dict(order=[names[int(row[k])] for k in order], wins=int(wins))
            for order, wins in zip(ORDERS, values, strict=True)
        ]
        for row, values in zip(ids[:12], scores[:12], strict=True)
    ]


def advice_panel(root):
    from fractions import Fraction

    from pokemon.national_review import portraits

    results = Path(__file__).parent / "results"
    data = json.loads((results / "p87.json").read_bytes())
    fit = json.loads((results / "p84.json").read_bytes())["rules"][0]
    with gzip.open(results / "p81-screen.json.gz") as stream:
        names = sorted(json.load(stream)["presets"])
    scores = {n: Fraction(*fit.get(str(i), [0, 1])) for i, n in enumerate(names)}
    for rule in ("fastest", "learned"):
        for example in data[rule]["examples"].values():
            members = example["members"]
            learned = [scores[m["name"]] for m in members]
            speed = [m["speed"] for m in members]
            for key, values in (("learned", learned), ("fastest", speed)):
                example[key] = [i for i, v in enumerate(values) if v == max(values)]
            verify(example[rule] == example["choices"], "Advice disagrees with recorded choice")
            example["advantages"] = list(map(float, learned))
    pictures = portraits(root)
    species = {
        m["name"]
        for k in ("learned", "fastest")
        for row in data[k]["examples"].values()
        for m in row["members"]
    }
    return dict(data, portraits={n: pictures[n] for n in sorted(species)})


def gallery_teams(root):
    from pokemon.national_review import portraits

    results = Path(__file__).parent / "results"
    order_file = results / "p81-orders.json"
    demo = order_panel(json.loads(order_file.read_bytes())) if order_file.exists() else None
    verified = results / "p81-verified.json"
    if verified.exists():
        from pokemon.p55 import digest

        report = results / "p81.json"
        verify(
            json.loads(verified.read_bytes())["sha256"] == digest(report), "Ordered study receipt"
        )
        return dict(
            **ordered_finalists(json.loads(report.read_bytes()), portraits(root)), demo=demo
        )
    if (results / "p80.json").exists():
        from pokemon.p80_analysis import summarize

        data = json.loads((results / "p80.json").read_bytes())
        summary = summarize(data["teams"], data["scores"])
        entries = [dict(team=t, seed=i, arm="census") for i, t in enumerate(data["teams"])]
        inventory = [dict(index=x["seed"], seed=x["seed"], arm=x["arm"]) for x in entries]
        rows = [
            dict(i=i, scores=list(column))
            for i, column in enumerate(zip(*data["scores"], strict=True))
        ]
        group = streak_gallery(
            entries, dict(rows=rows, summary=dict(teams=inventory)), portraits(root)
        )
        return dict(**group, study="P80", primary=summary["primary"], demo=demo)
    return streak_gallery(
        json.loads((results / "p76.json").read_bytes())["finalists"],
        json.loads((results / "p78.json").read_bytes()),
        portraits(root),
    )


def build(base, root, limit=None, *, page_name="index.html", archive=None):
    run = base / "scale-run"
    out = base / "plot-review"
    pointer = json.loads((run / "checkpoints/latest.json").read_bytes())
    source = run / "races.jsonl"
    last_seed, last_gen = max(history(source))
    step = min(pointer["step"], (last_seed - 1) * 1000 + last_gen, 20000)
    step = min(step, limit) if limit else step
    rows = recent(run, step)
    seed = (step - 1) // 1000 + 1
    here = Path(__file__).parent
    report = json.loads((out / "funnel.json").read_bytes())
    with matplotlib.style.context("default"):
        paired = f"paired-{step}.png"
        save(live(rows, seed), out / paired)
        save(funnel(report), out / "funnel.png")
        box = Box(root, True)
        scale_radar.publish(base, root, step, box, save, publish)
        card = f"team-{step}.png"
        save(
            draw(box, source, base / "emerald-art", checkpoint=(seed, rows[-1]["generation"])),
            out / card,
        )
    view = (here / "neighbor_view.html").read_text()
    for name, token in [("neighbors", "__NEIGHBORS__"), ("alternates", "__SWAPS__")]:
        fixed = json.loads((out / f"{name}.json").read_bytes())
        verify(fixed["steps"] == 3000 and token in view, "wrong review data")
        with matplotlib.style.context("default"):
            save(
                (radius if name == "neighbors" else alternatives)(fixed),
                out / ("radius.png" if name == "neighbors" else "alternates.png"),
            )
        view = view.replace(token, json.dumps(fixed, separators=(",", ":")).replace("<", "\\u003c"))
    publish(out / "neighbors.html", view)
    journal = out / "reviews.jsonl"
    earlier = []
    if journal.exists():
        for line in journal.read_text().splitlines():
            past = json.loads(line)
            if past["step"] < step and (not earlier or earlier[-1]["step"] != past["step"]):
                earlier.append(
                    dict(
                        step=past["step"],
                        paired=past["paired"],
                        seed=past["seed"],
                        generation=past["generation"],
                    )
                )
    latest = rows[-1]
    state = dict(
        paired=paired,
        step=step,
        seed=seed,
        generation=latest["generation"],
        arms=latest["arms"],
        time=datetime.now().astimezone().isoformat(timespec="seconds"),
        card=card,
    )
    pressure = json.loads((here / "results/p11-pressure.json").read_bytes())
    verify(
        pressure["producer"] == json.loads((run / "manifest.json").read_bytes())["revision"],
        "review source mismatch",
    )
    publish(out / "pressure.json", json.dumps(pressure, indent=2) + "\n")
    readings = p18_phone.readings(out) if page_name == "plots.html" else {}
    guides = json.loads((here / "plot_keys.json").read_bytes())
    plates = {}
    if archive is not None:
        additional, plates = archive(rows)
        readings.update(additional)
        verify(
            set(readings) == set(guides) and all(readings.values()), "Every plot needs a reading"
        )
    page = (
        (here / "review_gallery.html")
        .read_text()
        .replace("__FIGURE_NAV__", figure_book.navigation() if plates else "")
        .replace(
            "__ORDER_TRENDS__",
            (here / "lead_advice.html").read_text() + (here / "order_trends.html").read_text()
            if page_name == "plots.html"
            else "",
        )
        .replace(
            "__STATE__",
            json.dumps(
                dict(
                    state,
                    streaks=gallery_teams(root) if page_name == "plots.html" else None,
                    advice=advice_panel(root) if page_name == "plots.html" else None,
                    examples=order_examples() if page_name == "plots.html" else [],
                    sensitivity=json.loads((here / "results/p83.json").read_bytes()),
                    policy=json.loads((here / "results/p84.json").read_bytes()),
                    budget=json.loads((here / "results/p85.json").read_bytes()),
                    runtime=json.loads((here / "results/p82.json").read_bytes()),
                    previous=earlier,
                    pressure=pressure,
                    readings=readings,
                    plates=plates,
                    guides=guides,
                    final=page_name == "plots.html",
                )
            ).replace("<", "\\u003c"),
        )
    )
    publish(out / page_name, page)
    with (out / "reviews.jsonl").open("a") as stream:
        print(json.dumps(state), file=stream)
    print(state)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    build(args.folder, args.root)
