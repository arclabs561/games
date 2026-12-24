"""Audit population accounting and surviving contributions from both parents."""

import argparse
from pathlib import Path

import numpy as np

from pokemon.overnight import atomic, dump
from pokemon.p53_report import read
from pokemon.p69_analysis import identity, lengths, verify_team
from pokemon.p69_builds import BLOCKS
from pokemon.p74_counts import summarize
from pokemon.scale_audit import verify


def contributions(child, candidates):
    parents = child["parents"]
    if len(parents) != 2:
        return []
    a, b = [candidates[i]["team"] for i in parents]
    mapping = child.get("second_slots", list(range(3)))
    order = child.get("order") or list(range(3))
    sources = set()
    for dest, slot in enumerate(order):
        if child["op"] == "species" and slot == child["slot"]:
            continue
        actual = child["team"][dest]
        left, right = a[slot], b[mapping[slot]]
        mask = child["inherited"][slot]
        if left["species"] != right["species"]:
            source = mask[0]
            chosen = (left, right)[source]
            if actual["species"] == chosen["species"]:
                sources.add(source)
            continue
        for k, fields in enumerate(BLOCKS):
            lv = tuple(left[f] for f in fields)
            rv = tuple(right[f] for f in fields)
            source = mask[k]
            if lv != rv and tuple(actual[f] for f in fields) == (lv, rv)[source]:
                sources.add(source)
    return sorted(sources)


def validate(row, *, width=64, keep=4):
    births = width - keep
    builds = row["candidates"]
    verify(
        len(builds) == len({identity(b["team"]) for b in builds}) == width + 5 * births,
        "Build budget",
    )
    for b in builds:
        verify_team(b["team"], b["stats"])
        verify(b["program"] is None, "Player changed")
    rounds = row["rounds"]
    verify(len(rounds) == 6, "Round count")
    for g, p in enumerate(rounds):
        ids = (
            list(range(width))
            if not g
            else [
                *sorted(
                    rounds[g - 1]["ids"], key=lambda i: (-sum(rounds[g - 1]["scores"][str(i)]), i)
                )[:keep],
                *range(width + births * (g - 1), width + births * g),
            ]
        )
        verify(p["ids"] == ids and set(p["scores"]) == set(map(str, ids)), "Entrants")
        for v in p["scores"].values():
            lengths(v, 2)
        verify(
            p["winner"] == min(ids, key=lambda i: (-sum(p["scores"][str(i)]), i)), "Round winner"
        )
        if not g:
            continue
        previous = rounds[g - 1]
        for j in ids[keep:]:
            b = builds[j]
            draw = b["draws"]
            verify(
                len(draw) == 2
                and all(
                    len(d) == len(set(d)) == 3 and set(d) <= set(previous["ids"]) for d in draw
                ),
                "Contests",
            )
            chosen = [min(d, key=lambda i: (-sum(previous["scores"][str(i)]), i)) for d in draw]
            verify(chosen[0] not in draw[1], "Repeated parent")
            verify(
                b["parents"] == (chosen[:1] if row["arm"] == "clone" else chosen), "Parent winners"
            )
    selected = row["selection"]
    ids = sorted({p["winner"] for p in rounds})
    verify(
        selected["ids"] == ids and set(selected["scores"]) == set(map(str, ids)),
        "Selection entrants",
    )
    for v in selected["scores"].values():
        lengths(v, 6)
    verify(
        selected["winner"] == min(ids, key=lambda i: (-sum(selected["scores"][str(i)]), i)),
        "Selection winner",
    )
    lengths(row["test"], 24)


def contrast(matrix, *, seed=76):
    a = np.asarray(matrix, dtype=float)
    verify(a.shape == (28, 24), "Paired matrix")
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, 28, (10000, 28))
    cols = rng.integers(0, 24, (10000, 24))
    boot = a[rows[:, :, None], cols[:, None, :]].mean(axis=(1, 2))
    lo, hi = np.quantile(boot, [0.025, 0.975]).tolist()
    return dict(
        mean=float(a.mean()),
        interval=[lo, hi],
        middle=float(np.sort(a.mean(axis=1))[7:21].mean()),
        advance=bool(a.mean() > 1 and lo > 0),
    )


def account(groups, counts):
    """Rebuild exact evaluation keys within each paired run and panel."""
    for stage in [*(f"round-{i}" for i in range(6)), "select", "test"]:
        starts = games = requested = 0
        for pair in groups:
            cache = {}
            for row in pair:
                if stage == "test":
                    records = [(row["selection"]["winner"], row["test"])]
                else:
                    panel = row["selection"] if stage == "select" else row["rounds"][int(stage[-1])]
                    records = [(i, panel["scores"][str(i)]) for i in panel["ids"]]
                for i, values in records:
                    b = row["candidates"][i]
                    key = dump([b["team"], b["program"]])
                    requested += len(values)
                    if key in cache:
                        verify(cache[key] == values, "Shared build outcomes")
                        continue
                    cache[key] = values
                    starts += len(values)
                    games += sum(min(70, v + 1) for v in values)
        c = counts[stage]
        verify(
            c["requested"] == requested
            and c["starts"] == starts
            and c["games"] == games
            and 0 <= c["caps"] <= starts,
            "Stage budget",
        )


def lineage(row):
    builds = row["candidates"]
    pending = [row["selection"]["winner"]]
    tree = {}
    while pending:
        i = pending.pop()
        if str(i) in tree:
            continue
        b = builds[i]
        tree[str(i)] = dict(
            generation=1 if i < 64 else 2 + (i - 64) // 60,
            names=[m["species"] for m in b["team"]],
            parents=b["parents"],
            op=b["op"],
            slot=b["slot"],
            sources=contributions(b, builds),
            team=b["team"],
            inherited=b.get("inherited"),
            order=b.get("order"),
            second_slots=b.get("second_slots"),
        )
        pending.extend(b["parents"])
    return tree


def progress(rows):
    """Measure diversity inside a population before averaging independent runs."""
    result = {}
    for arm in ("mate", "clone"):
        result[arm] = []
        for i in range(6):
            points = []
            for r in rows:
                if r["arm"] != arm:
                    continue
                panel = r["rounds"][i]
                teams = [r["candidates"][j]["team"] for j in panel["ids"]]
                trios = {tuple(sorted(m["species"] for m in team)) for team in teams}
                species = {m["species"] for team in teams for m in team}
                points.append([len(trios), len(species), np.mean(list(panel["scores"].values()))])
            trios, species, wins = np.mean(points, axis=0).tolist()
            result[arm].append(dict(trios=trios, species=species, wins=wins))
    return result


def report(folder):
    raw = read(folder / "raw.json")
    groups = raw["rows"]
    verify(len(groups) == 28, "Seed count")
    frozen = read(folder / "frozen.json")
    verify(
        [[{k: v for k, v in r.items() if k != "test"} for r in g] for g in groups] == frozen,
        "Changed after freeze",
    )
    rows = []
    values = []
    for seed, g in enumerate(groups):
        verify(
            [r["arm"] for r in g] == ["mate", "clone"] and all(r["seed"] == seed for r in g),
            "Pair order",
        )
        verify(g[0]["candidates"][:64] == g[1]["candidates"][:64], "Unpaired founders")
        for r in g:
            validate(r)
            rows.append(r)
            values.extend(v for p in r["rounds"] for v in p["scores"].values())
            values.extend(r["selection"]["scores"].values())
            values.append(r["test"])
    # Requested includes independently evaluating the shared founders in each arm.
    requested = sum(map(len, values))
    totals = raw["totals"]
    verify(requested <= 46368, "Requested budget")
    if totals.get("requested") is not None:
        verify(totals["requested"] == requested, "Requested accounting")
    verify(
        0 <= totals["caps"] <= totals["starts"] <= requested and totals["games"] <= 3245760,
        "Actual budget",
    )
    account(groups, raw["counts"])
    for k, v in totals.items():
        verify(sum(c[k] for c in raw["counts"].values()) == v, "Run budget")
    finalists = []
    for r in rows:
        j = r["selection"]["winner"]
        b = r["candidates"][j]
        finalists.append(
            dict(
                seed=r["seed"],
                arm=r["arm"],
                team=b["team"],
                stats=b["stats"],
                test=r["test"],
                mean=float(np.mean(r["test"])),
                id=j,
                lineage=lineage(r),
            )
        )
    finalists.sort(key=lambda r: -r["mean"])
    matrix = np.array([np.array(g[0]["test"]) - np.array(g[1]["test"]) for g in groups])
    mate = [r for r in rows if r["arm"] == "mate"]
    inherited = [contributions(b, r["candidates"]) for r in mate for b in r["candidates"][64:]]
    summary = dict(
        primary=contrast(matrix),
        progress=progress(rows),
        diversity=summarize(rows),
        pooled=summarize([dict(r, arm="all") for r in rows])["all"],
        inheritance=dict(
            children=len(inherited),
            both=sum(len(s) == 2 for s in inherited),
            one=sum(len(s) == 1 for s in inherited),
            neither=sum(not s for s in inherited),
        ),
    )
    return dict(
        **{k: v for k, v in raw.items() if k != "rows"}, summary=summary, finalists=finalists
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    atomic(args.out, report(args.folder))
