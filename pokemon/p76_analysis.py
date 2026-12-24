"""Audit population accounting and surviving contributions from both parents."""

import argparse
from pathlib import Path

import numpy as np

from pokemon.overnight import atomic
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


def validate(row):
    builds = row["candidates"]
    verify(len(builds) == len({identity(b["team"]) for b in builds}) == 364, "Build budget")
    for b in builds:
        verify_team(b["team"], b["stats"])
        verify(b["program"] is None, "Player changed")
    rounds = row["rounds"]
    verify(len(rounds) == 6, "Round count")
    for g, p in enumerate(rounds):
        ids = (
            list(range(64))
            if not g
            else [
                *sorted(
                    rounds[g - 1]["ids"], key=lambda i: (-sum(rounds[g - 1]["scores"][str(i)]), i)
                )[:4],
                *range(64 + 60 * (g - 1), 64 + 60 * g),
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
        for j in ids[4:]:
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
                b["parents"] == (chosen if row["arm"] == "mate" else chosen[:1]), "Parent winners"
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


def contrast(matrix):
    a = np.asarray(matrix, dtype=float)
    verify(a.shape == (28, 24), "Paired matrix")
    rng = np.random.default_rng(76)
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
            )
        )
    finalists.sort(key=lambda r: -r["mean"])
    matrix = np.array([np.array(g[0]["test"]) - np.array(g[1]["test"]) for g in groups])
    mate = [r for r in rows if r["arm"] == "mate"]
    inherited = [contributions(b, r["candidates"]) for r in mate for b in r["candidates"][64:]]
    summary = dict(
        primary=contrast(matrix),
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
