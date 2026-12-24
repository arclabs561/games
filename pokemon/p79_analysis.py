"""Audit automatic epsilon parent selection and paired confirmation outcomes."""

import argparse
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np

from pokemon.overnight import atomic, dump
from pokemon.p53_report import read
from pokemon.p69_analysis import identity, lengths, verify_team
from pokemon.p74_counts import summarize
from pokemon.p76_analysis import contrast
from pokemon.scale_audit import verify


def choose(ids, scores, order, arm):
    if arm == "mean":
        return min(ids, key=lambda i: (-sum(scores[str(i)]), i))
    remaining = list(ids)
    for case in order:
        values = np.array([scores[str(i)][case] for i in remaining], dtype=float)
        median = np.median(values)
        epsilon = np.median(abs(values - median))
        threshold = values.max() - epsilon
        remaining = [i for i in remaining if scores[str(i)][case] >= threshold]
        if len(remaining) == 1:
            break
    return min(remaining)


def validate(row, *, width=12, keep=2):
    births = width - keep
    builds = row["candidates"]
    verify(
        len(builds) == len({identity(b["team"]) for b in builds}) == width + 3 * births,
        "Build budget",
    )
    for b in builds:
        verify_team(b["team"], b["stats"])
        verify(b["program"] is None, "Player changed")
    rounds = row["rounds"]
    verify(len(rounds) == 4, "Round count")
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
            lengths(v, 4)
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
            orders = b["orders"]
            verify(
                len(orders) == 2 and all(sorted(o) == list(range(4)) for o in orders),
                "Case permutations",
            )
            chosen = [
                choose(d, previous["scores"], o, row["arm"])
                for d, o in zip(draw, orders, strict=True)
            ]
            verify(chosen[0] not in draw[1], "Repeated parent")
            verify(b["parents"] == chosen, "Parent winners")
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


def account(groups, counts):
    """Rebuild exact evaluation keys within each paired run and panel."""
    for stage in [*(f"round-{i}" for i in range(4)), "select", "test"]:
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


def diagnostics(rows):
    result = {}
    for arm in ("mean", "cases"):
        agreement = Counter()
        for row in rows:
            if row["arm"] != arm:
                continue
            for g, panel in enumerate(row["rounds"][1:], 1):
                scores = row["rounds"][g - 1]["scores"]
                for j in panel["ids"][2:]:
                    child = row["candidates"][j]
                    agreement[
                        sum(
                            choose(d, scores, order, "cases") == choose(d, scores, order, "mean")
                            for d, order in zip(child["draws"], child["orders"], strict=True)
                        )
                    ] += 1
        same = sum(k * v for k, v in agreement.items())
        total = 2 * sum(agreement.values())
        result[arm] = dict(
            contests=total,
            agreements=same,
            disagreements=total - same,
            agreement_distribution={str(i): agreement[i] for i in range(3)},
        )
    return result


def sensitivity(rows):
    """Hold contests fixed. Vary list order or restore an obsolete survivor score."""
    histogram = Counter()
    survivors = changed = rounds = changed_winner = 0
    for r in rows:
        for prev, current in zip(r["rounds"][:-1], r["rounds"][1:], strict=True):
            updated = current["scores"]
            stale = updated.copy()
            for i in current["ids"][:2]:
                j = str(i)
                survivors += 1
                stale[j] = prev["scores"][j]
                changed += int(sum(stale[j]) != sum(updated[j]))
            rounds += 1
            changed_winner += int(choose(current["ids"], stale, [], "mean") != current["winner"])
            for i in current["ids"][2:]:
                for draw in r["candidates"][i]["draws"]:
                    winners = {
                        choose(draw, prev["scores"], order, "cases")
                        for order in permutations(range(4))
                    }
                    histogram[str(len(winners))] += 1
    return dict(
        order_winners=dict(histogram),
        survivors=survivors,
        changed=changed,
        rounds=rounds,
        changed_winner=changed_winner,
    )


def report(folder):
    raw = read(folder / "raw.json")
    groups = raw["rows"]
    status = read(folder / "status.json")
    verify(
        status.get("stage") == "complete" and all(status[k] == v for k, v in raw["totals"].items()),
        "Incomplete or inconsistent totals",
    )
    verify(len(groups) == 28, "Seed count")
    verify(
        [[{k: v for k, v in r.items() if k != "test"} for r in g] for g in groups]
        == read(folder / "frozen.json"),
        "Changed after freeze",
    )
    rows = []
    for seed, g in enumerate(groups):
        verify(
            [r["arm"] for r in g] == ["mean", "cases"] and all(r["seed"] == seed for r in g),
            "Pair order",
        )
        verify(g[0]["candidates"][:12] == g[1]["candidates"][:12], "Unpaired founders")
        for r in g:
            validate(r)
            rows.append(r)
    verify(
        set(raw["counts"]) == {*(f"round-{i}" for i in range(4)), "select", "test"},
        "Stage inventory",
    )
    verify(raw["totals"]["requested"] <= 13440 and raw["totals"]["games"] <= 940800, "Budget")
    account(groups, raw["counts"])
    for k, v in raw["totals"].items():
        verify(sum(c[k] for c in raw["counts"].values()) == v, "Totals")
    matrix = np.array([np.array(g[1]["test"]) - np.array(g[0]["test"]) for g in groups])
    primary = contrast(matrix, seed=79)
    differences = matrix.mean(axis=1)
    rng = np.random.default_rng(79)
    extreme = 0
    for _ in range(100):
        extreme += int(
            (
                abs(rng.choice([-1, 1], (1000, 28)) @ differences) >= abs(differences.sum()) - 1e-10
            ).sum()
        )
    primary["p"] = (1 + extreme) / 100001
    primary["advance"] = bool(primary["advance"] and primary["p"] < 0.05)
    return dict(
        **raw,
        summary=dict(
            primary=primary,
            means={
                arm: float(np.mean([r["test"] for r in rows if r["arm"] == arm]))
                for arm in ("mean", "cases")
            },
            diversity=summarize(rows),
            diagnostics=diagnostics(rows),
            sensitivity=sensitivity(rows),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    atomic(args.out, report(args.folder))
