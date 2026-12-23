"""Verify P72 genealogy, staged selection and paired confirmation contrasts."""

from collections import Counter

import numpy as np

from pokemon.p69_analysis import identifier, identity, lengths, top, verify_team
from pokemon.p69_builds import BLOCKS
from pokemon.p71_analysis import contrast, edited

ARMS = ("evolved", "random")


def validate_row(row):
    builds = row["builds"]
    if len(builds) not in range(61, 107):
        raise ValueError("Expected 61 through 106 builds")
    names = tuple(m["species"] for m in builds[0]["team"])
    seen = set()
    for i, b in enumerate(builds):
        verify_team(b["team"], b["stats"])
        lengths(b["rank"], 2)
        if tuple(m["species"] for m in b["team"]) != names:
            raise ValueError("Lineup changed")
        for m in b["team"]:
            moves = set(map(identifier, m["moves"]))
            expected = 0 if "frustration" in moves and "return" not in moves else 255
            if m["happiness"] != expected:
                raise ValueError("Friendship mismatch")
        key = identity(b["team"])
        if key in seen:
            raise ValueError("Repeated build")
        seen.add(key)
        if i == 0:
            if (
                b["op"] != "preset"
                or b["parents"]
                or b.get("inherited") is not None
                or b.get("slot") is not None
            ):
                raise ValueError("Preset ancestry")
        elif i < 16:
            if b["parents"] != [0] or b.get("inherited") is not None:
                raise ValueError("Founder ancestry")
            edited(b, builds[0]["team"])
    if len(row["births"]) != 105:
        raise ValueError("Birth count")
    used = set(range(16))
    finalists = {}
    allids = {}
    for arm in ARMS:
        pops = row["populations"][arm]
        if len(pops) != 4 or pops[0] != list(range(16)):
            raise ValueError("Shared founders")
        own = set(range(16))
        for g in range(1, 4):
            prev, now = pops[g - 1 : g + 1]
            if (
                len(now) != 16
                or len(set(now)) != 16
                or any(type(x) is not int or not 0 <= x < len(builds) for x in now)
            ):
                raise ValueError("Population shape")
            parents = top(builds, prev)[:2]
            if now[0] != parents[0]:
                raise ValueError("Elite mismatch")
            for idx in now[1:]:
                if idx in own:
                    raise ValueError("Child reused")
                used.add(idx)
                own.add(idx)
                events = [
                    e
                    for e in row["births"]
                    if e["stage"] == g and e["arm"] == arm and e["build"] == idx
                ]
                if len(events) != 1:
                    raise ValueError("Birth event mismatch")
                b = dict(
                    builds[idx],
                    **{k: v for k, v in events[0].items() if k not in ("build", "stage", "arm")},
                )
                if arm == "random":
                    if b["parents"] != [0] or b.get("inherited") is not None:
                        raise ValueError("Random ancestry")
                    before = builds[0]["team"]
                else:
                    mask = b.get("inherited")
                    if (
                        len(b["parents"]) != 2
                        or len(set(b["parents"])) != 2
                        or not set(b["parents"]) <= set(prev)
                        or not isinstance(mask, list)
                        or len(mask) != 3
                        or any(
                            len(v) != 4 or any(type(x) is not int or x not in (0, 1) for x in v)
                            for v in mask
                        )
                    ):
                        raise ValueError("Crossover ancestry")
                    parents = b["parents"]
                    draws = b["tournaments"]
                    if len(draws) != 2:
                        raise ValueError("Tournament count")
                    for t, draw in enumerate(draws):
                        if (
                            len(draw) != 3
                            or len(set(draw)) != 3
                            or not set(draw) <= set(prev)
                            or (t == 1 and parents[0] in draw)
                            or top(builds, draw)[0] != parents[t]
                        ):
                            raise ValueError("Tournament winner")
                    differences = []
                    for j in range(3):
                        for k, fields in enumerate(BLOCKS):
                            values = [
                                tuple(builds[p]["team"][j][f] for f in fields) for p in parents
                            ]
                            if values[0] != values[1]:
                                actual = tuple(b["team"][j][f] for f in fields)
                                source = next(
                                    (
                                        p
                                        for p, v in zip(parents, values, strict=True)
                                        if actual == v
                                    ),
                                    None,
                                )
                                differences.append(dict(slot=j, block=k, source=source))
                    if b["inherited_differences"] != differences:
                        raise ValueError("Effective inheritance")
                    slot = b.get("slot")
                    if type(slot) is not int or slot not in range(3):
                        raise ValueError("Mutation slot")
                    if {v for j, p in enumerate(mask) if j != slot for v in p} != {0, 1}:
                        raise ValueError("Missing donor contribution")
                    before = [dict(m) for m in builds[parents[0]]["team"]]
                    for j in range(3):
                        for k, fields in enumerate(BLOCKS):
                            for f in fields:
                                before[j][f] = builds[parents[mask[j][k]]]["team"][j][f]
                    for m in before:
                        moves = set(map(identifier, m["moves"]))
                        m["happiness"] = (
                            0 if "frustration" in moves and "return" not in moves else 255
                        )
                edited(b, before)
        if len(own) != 61:
            raise ValueError("Arm candidate budget")
        allids[arm] = own
        finalists[arm] = [0, *top(builds, own - {0})[:2]]
    if used != set(range(len(builds))):
        raise ValueError("Unused build")
    selected = row["select"]
    expected = {str(i) for ids in finalists.values() for i in ids}
    if set(selected) != expected:
        raise ValueError("Selection panel keys")
    for scores in selected.values():
        lengths(scores, 3)
    for arm in ARMS:
        winner = min(finalists[arm], key=lambda i: (-sum(selected[str(i)]), i))
        if row["winners"][arm] != winner:
            raise ValueError("Frozen winner mismatch")
    tests = row["test"]
    expected = {"0", *(str(i) for i in row["winners"].values())}
    if set(tests) != expected:
        raise ValueError("Confirmation keys")
    for scores in tests.values():
        lengths(scores, 12)
    expected_stages = {"round-0": [b["rank"] for b in builds[:16]]}
    evaluated = set(range(16))
    for g in range(1, 4):
        ids = {i for a in ARMS for i in row["populations"][a][g][1:]} - evaluated
        expected_stages[f"round-{g}"] = [builds[i]["rank"] for i in ids]
        evaluated.update(ids)
    expected_stages.update(select=list(selected.values()), test=list(tests.values()))
    if set(row["counts"]) != set(expected_stages):
        raise ValueError("Missing stage counts")
    for stage, values in expected_stages.items():
        counts = row["counts"][stage]
        starts = sum(map(len, values))
        games = sum(min(70, x + 1) for v in values for x in v)
        if (
            counts["starts"] != starts
            or counts["games"] != games
            or type(counts["caps"]) is not int
            or not 0 <= counts["caps"] <= sum(x < 70 for v in values for x in v)
        ):
            raise ValueError("Stage accounting mismatch")
    return names


def summarize(rows):
    if len(rows) != 210 or [r["i"] for r in rows] != list(range(210)):
        raise ValueError("Expected 210 ordered lineups")
    lineups = [validate_row(r) for r in rows]
    if len(set(lineups)) != 210:
        raise ValueError("Repeated lineup")
    values = {
        a: np.array([r["test"][str(0 if a == "preset" else r["winners"][a])] for r in rows])
        for a in ("preset", *ARMS)
    }
    per = [
        dict(
            i=r["i"],
            names=list(lineups[i]),
            means={a: float(v[i].mean()) for a, v in values.items()},
            difference=float((values["evolved"][i] - values["random"][i]).mean()),
        )
        for i, r in enumerate(rows)
    ]
    return dict(
        means={a: float(v.mean()) for a, v in values.items()},
        primary=contrast((values["evolved"] - values["random"]).mean(axis=0)),
        versus_preset={a: contrast((values[a] - values["preset"]).mean(axis=0)) for a in ARMS},
        lineups=per,
        selection={
            a: dict(
                preset=sum(r["winners"][a] == 0 for r in rows),
                edited=sum(r["winners"][a] != 0 for r in rows),
                winner_operations=dict(Counter(r["builds"][r["winners"][a]]["op"] for r in rows)),
            )
            for a in ARMS
        },
        counts=dict(
            lineups=210,
            unique_builds=sum(len(r["builds"]) for r in rows),
            screen_starts=sum(2 * len(r["builds"]) for r in rows),
            select_starts=sum(3 * len(r["select"]) for r in rows),
            test_starts=sum(12 * len(r["test"]) for r in rows),
            actual_starts=sum(
                2 * len(r["builds"]) + 3 * len(r["select"]) + 12 * len(r["test"]) for r in rows
            ),
            requested_starts=210 * (244 + 18 + 36),
        ),
        inheritance=dict(
            crossovers=sum(len(e["parents"]) == 2 for r in rows for e in r["births"]),
            two_effective_parents=sum(
                len({d["source"] for d in e["inherited_differences"] if d["source"] is not None})
                == 2
                for r in rows
                for e in r["births"]
            ),
        ),
        operators=dict(Counter(b["op"] for r in rows for b in r["builds"])),
        caps=sum(c["caps"] for r in rows for c in r["counts"].values()),
        games=sum(c["games"] for r in rows for c in r["counts"].values()),
    )


def report(folder):
    from pokemon.p53_report import read

    raw = read(folder / "raw.json")
    status = read(folder / "status.json")
    if status.get("phase") != "complete":
        raise ValueError("Incomplete run")
    frozen = read(folder / "frozen.json")
    for original, row in zip(frozen, raw["rows"], strict=True):
        before = {k: v for k, v in row.items() if k != "test"}
        before["counts"] = {k: v for k, v in row["counts"].items() if k != "test"}
        if before != original:
            raise ValueError("Changed after selection")
    summary = summarize(raw["rows"])
    for key in ("games", "caps", "starts"):
        value = summary["counts"]["actual_starts"] if key == "starts" else summary[key]
        if value != raw[key] or value != status[key]:
            raise ValueError("Recorded totals differ")
    return dict(**raw, summary=summary)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from pokemon.overnight import atomic

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    atomic(args.out, report(args.folder))
