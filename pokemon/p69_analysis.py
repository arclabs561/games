"""Validate P69 ancestry and compare frozen winners on shared confirmation schedules."""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.overnight import atomic
from pokemon.p53_report import read

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
FIELDS = ("species", "gender", "ability", "nature", "item", "level", "happiness")
OPERATIONS = {"move", "moveset", "item", "training", "specimen", "member"}


def identifier(value):
    return "".join(c for c in str(value).lower() if c.isalnum())


def identity(team):
    """Battle build identity, excluding move-slot order and acquisition metadata."""
    return tuple(
        (
            *(identifier(m[k]) if isinstance(m[k], str) else m[k] for k in FIELDS),
            tuple(sorted(identifier(x) for x in m["moves"])),
            tuple(m["ivs"][s] for s in STATS),
            tuple(m["evs"][s] for s in STATS),
        )
        for m in team
    )


def verify_team(team, stats):
    if len(team) != 3 or len(stats) != 3:
        raise ValueError("Expected three members")
    species = set()
    items = set()
    for m, values in zip(team, stats, strict=True):
        if not set(FIELDS) <= m.keys() or m["level"] != 50 or type(m["level"]) is not int:
            raise ValueError("Level50 build fields")
        key = identifier(m["species"])
        item = identifier(m["item"])
        if key in species or item and item in items:
            raise ValueError("Species or item clause")
        species.add(key)
        if item:
            items.add(item)
        moves = [identifier(x) for x in m["moves"]]
        if not 1 <= len(moves) <= 4 or len(set(moves)) != len(moves):
            raise ValueError("Distinct move slots")
        for field, cap in [("ivs", 31), ("evs", 255)]:
            if set(m[field]) != set(STATS) or any(
                type(x) is not int or not 0 <= x <= cap for x in m[field].values()
            ):
                raise ValueError("Stat bounds")
        if sum(m["evs"].values()) > 510:
            raise ValueError("EV total")
        if set(values) != set(STATS) or any(type(x) is not int or x <= 0 for x in values.values()):
            raise ValueError("Realized stats")
        if m["species"] == "Shedinja" and values["hp"] != 1:
            raise ValueError("Shedinja HP")


def lengths(value, n):
    if (
        not isinstance(value, list)
        or len(value) != n
        or any(type(x) is not int or not 0 <= x <= 70 for x in value)
    ):
        raise ValueError("Invalid streak lengths")


def top(builds, pop):
    return sorted(pop, key=lambda i: (-sum(builds[i]["rank"]), i))


def validate_row(row):
    builds = row["builds"]
    if len(builds) != 22:
        raise ValueError("Expected22 distinct builds")
    keys = []
    species = tuple(identifier(m["species"]) for m in builds[0]["team"])
    for i, b in enumerate(builds):
        verify_team(b["team"], b["stats"])
        lengths(b["rank"], 3)
        if tuple(identifier(m["species"]) for m in b["team"]) != species:
            raise ValueError("Changed species lineup")
        keys.append(identity(b["team"]))
        if i < 4 and (b["op"] != "founder" or b["parents"]):
            raise ValueError("Founder ancestry")
    if len(set(keys)) != 22:
        raise ValueError("Repeated battle build")
    used = set(range(4))
    for arm in ("evolved", "random"):
        populations = row["populations"][arm]
        if len(populations) != 4 or populations[0] != list(range(4)):
            raise ValueError("Unpaired founders")
        for generation in range(1, 4):
            prev, now = populations[generation - 1 : generation + 1]
            if (
                len(now) != 4
                or len(set(now)) != 4
                or any(type(i) is not int or not 0 <= i < 22 for i in now)
            ):
                raise ValueError("Population shape")
            parents = top(builds, prev)[:2]
            if now[0] != parents[0]:
                raise ValueError("Elite not retained")
            for child in now[1:]:
                if child in used:
                    raise ValueError("Reused child index")
                used.add(child)
                b = builds[child]
                if arm == "random":
                    if b["op"] != "random" or b["parents"]:
                        raise ValueError("Random ancestry")
                elif b["op"] not in OPERATIONS or b["parents"] != parents:
                    raise ValueError("Evolution ancestry")
                else:
                    mask = b.get("inherited")
                    if (
                        not isinstance(mask, list)
                        or len(mask) != 3
                        or any(
                            len(v) != 4 or any(type(x) is not int or x not in (0, 1) for x in v)
                            for v in mask
                        )
                    ):
                        raise ValueError("Crossover mask")
                    slot = b.get("slot")
                    if type(slot) is not int or slot not in range(3):
                        raise ValueError("Mutation slot")
                    if {v for j, m in enumerate(mask) if j != slot for v in m} != {0, 1}:
                        raise ValueError("Both parents must contribute outside mutation slot")
                    if len({p for j, picks in enumerate(mask) if j != slot for p in picks}) != 2:
                        raise ValueError("Missing parent outside mutated member")
                    blocks = (
                        ("nature", "gender", "ability", "ivs"),
                        ("moves",),
                        ("item",),
                        ("evs",),
                    )
                    before = [dict(m) for m in builds[parents[0]]["team"]]
                    for j in range(3):
                        for k, fields in enumerate(blocks):
                            for field in fields:
                                before[j][field] = builds[parents[mask[j][k]]]["team"][j][field]
                    if identity(before) == identity(b["team"]):
                        raise ValueError("No effective mutation")
                    affected = {
                        "move": {1},
                        "moveset": {1},
                        "item": {2},
                        "training": {3},
                        "specimen": {0},
                        "member": {0, 1, 2, 3},
                    }[b["op"]]
                    for j in range(3):
                        for k, fields in enumerate(blocks):
                            if j == slot and k in affected:
                                continue
                            for field in fields:
                                if before[j][field] != b["team"][j][field]:
                                    raise ValueError("Unrecorded mutation")
            winner = top(builds, now)[0]
        if row["winners"][arm] != winner:
            raise ValueError("Frozen winner mismatch")
    if used != set(range(22)):
        raise ValueError("Unevaluated builds")
    test = row["test"]
    if set(test) != {"founders", "evolved", "random", "reference"} or len(test["founders"]) != 4:
        raise ValueError("Missing confirmation")
    confirmed = {i: v for i, v in enumerate(test["founders"])}
    for arm in ("evolved", "random"):
        k = row["winners"][arm]
        if k in confirmed and confirmed[k] != test[arm]:
            raise ValueError("Duplicate confirmation mismatch")
        confirmed[k] = test[arm]
    for v in [*test["founders"], test["evolved"], test["random"], test["reference"]]:
        lengths(v, 8)
    return species


def contrast(d):
    d = np.asarray(d, dtype=float)
    draws = np.random.default_rng(69).integers(8, size=(10000, 8))
    interval = np.quantile(d[draws].mean(axis=1), [0.025, 0.975]).tolist()
    signs = np.array(list(itertools.product([-1, 1], repeat=8)))
    p = float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12))
    return dict(
        mean=float(d.mean()),
        interval=interval,
        p=p,
        middle=float(np.sort(d)[2:6].mean()),
        by_schedule=d.tolist(),
        advance=bool(d.mean() >= 0.5 and interval[0] > 0 and p < 0.05),
    )


def summarize(rows):
    if len(rows) != 210 or [r["i"] for r in rows] != list(range(210)):
        raise ValueError("Expected210 ordered lineups")
    lineups = [validate_row(r) for r in rows]
    if len(set(lineups)) != 210:
        raise ValueError("Repeated ordered species lineup")
    counts = {
        k: Counter() for k in ("species", "moves", "natures", "abilities", "items", "operators")
    }
    ivs = {s: Counter() for s in STATS}
    evs = {s: Counter() for s in STATS}
    builds = set()
    movesets = set()
    stats = set()
    founders = []
    mixed = 0
    unique_specimens = set()
    slots = Counter()
    generation_coverage = []
    for a in ("evolved", "random"):
        cumulative = set()
        for g in range(4):
            members = [(r["i"], b) for r in rows for b in r["populations"][a][g]]
            before = len(cumulative)
            cumulative.update(members)
            generation_coverage.append(
                dict(
                    arm=a,
                    generation=g,
                    slots=len(members),
                    new=len(cumulative) - before,
                    cumulative=len(cumulative),
                )
            )
    for r in rows:
        for b in r["builds"]:
            if b.get("inherited"):
                ps = [r["builds"][i]["team"] for i in b["parents"]]
                cross = []
                for j, mask in enumerate(b["inherited"]):
                    cross.append(
                        {
                            **ps[mask[0]][j],
                            "moves": ps[mask[1]][j]["moves"],
                            "item": ps[mask[2]][j]["item"],
                            "evs": ps[mask[3]][j]["evs"],
                        }
                    )
                mixed += identity(cross) not in [identity(parent) for parent in ps]
                slots[b["slot"]] += 1

    for row in rows:
        for i, b in enumerate(row["builds"]):
            builds.add(identity(b["team"]))
            counts["operators"][b["op"]] += 1
            movesets.add(
                tuple(
                    (identifier(m["species"]), tuple(sorted(identifier(x) for x in m["moves"])))
                    for m in b["team"]
                )
            )
            stats.add(
                tuple(
                    (identifier(m["species"]), *(v[s] for s in STATS))
                    for m, v in zip(b["team"], b["stats"], strict=True)
                )
            )
            for m in b["team"]:
                unique_specimens.add(
                    (
                        m["species"],
                        m["nature"],
                        m["gender"],
                        m["ability"],
                        tuple(m["ivs"][s] for s in STATS),
                    )
                )
                for key, field in [
                    ("species", "species"),
                    ("natures", "nature"),
                    ("abilities", "ability"),
                    ("items", "item"),
                ]:
                    counts[key][str(m[field])] += 1
                counts["moves"].update(m["moves"])
                for s in STATS:
                    ivs[s][m["ivs"][s]] += 1
                    evs[s][m["evs"][s]] += 1
            if i < 4:
                founders.append(
                    dict(
                        lineup=row["i"],
                        build=i,
                        rank_mean=sum(b["rank"]) / 3,
                        test_mean=sum(row["test"]["founders"][i]) / 8,
                    )
                )
    ordered = sorted(founders, key=lambda x: (x["rank_mean"], x["lineup"], x["build"]))
    tiers = {}
    examples = []
    for j, name in enumerate(("low", "middle", "high")):
        group = ordered[j * 280 : (j + 1) * 280]
        tiers[name] = dict(
            n=280,
            rank_mean=float(np.mean([x["rank_mean"] for x in group])),
            test_mean=float(np.mean([x["test_mean"] for x in group])),
        )
        examples.append(dict(tier=name, **group[len(group) // 2]))
    values = {
        arm: np.asarray([r["test"][arm] for r in rows], dtype=float)
        for arm in ("evolved", "random", "reference")
    }
    primary = contrast((values["evolved"] - values["random"]).mean(axis=0))
    coverage = dict(
        ordered_species_lineups=len(set(lineups)),
        unordered_species_trios=len({tuple(sorted(x)) for x in lineups}),
        full_builds=len(builds),
        ordered_movesets=len(movesets),
        realized_stat_profiles=len(stats),
        specimens=sum(counts["species"].values()),
        distinct_specimen_profiles=len(unique_specimens),
        crossed_before_mutation=mixed,
        mutation_slots={str(k): v for k, v in sorted(slots.items())},
        generations=generation_coverage,
        **{k: dict(sorted(v.items())) for k, v in counts.items()},
        ivs={s: {str(k): v for k, v in sorted(c.items())} for s, c in ivs.items()},
        evs={s: {str(k): v for k, v in sorted(c.items())} for s, c in evs.items()},
    )
    gaps = []
    for r in rows:
        order = top(r["builds"], list(range(4)))
        if sum(r["builds"][order[0]]["rank"]) != sum(r["builds"][order[-1]]["rank"]):
            gaps.append(
                (sum(r["test"]["founders"][order[0]]) - sum(r["test"]["founders"][order[-1]])) / 8
            )
    return dict(
        within=dict(
            n=len(gaps),
            mean=float(np.mean(gaps)) if gaps else None,
            better=sum(x > 0 for x in gaps),
            tied=sum(x == 0 for x in gaps),
            worse=sum(x < 0 for x in gaps),
        ),
        primary=primary,
        means={
            **{k: float(v.mean()) for k, v in values.items()},
            "founders": float(np.mean([x["test_mean"] for x in founders])),
        },
        coverage=coverage,
        selection=dict(
            founder_tiers=tiers,
            opening_failures=sum(x["rank_mean"] == 0 for x in founders),
            all_test_failures=sum(x["test_mean"] == 0 for x in founders),
            examples=examples,
            changed_winners=sum(r["winners"]["evolved"] != r["winners"]["random"] for r in rows),
        ),
        lineups=[
            dict(
                i=r["i"],
                winners=r["winners"],
                rank_means={
                    a: sum(r["builds"][r["winners"][a]]["rank"]) / 3 for a in ("evolved", "random")
                },
                test_means={a: sum(r["test"][a]) / 8 for a in ("evolved", "random", "reference")},
            )
            for r in rows
        ],
        notes=[
            "Uncertainty resamples eight common confirmation schedules, conditioning on 210 lineups and their sampled builds.",
            "Founder thirds and examples are chosen only by ranking scores, with stable lineup/build tie breaks.",
            "Full builds exclude acquisition metadata and move-slot order. Moveset identities retain species positions. Stat profiles retain species and realized level 50 stats.",
            "Bounds and ancestry checks do not replace cartridge acquisition or simulator legality validation.",
        ],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    raw = read(args.folder / "raw.json")
    status = read(args.folder / "status.json")
    if status.get("phase") != "complete" or status["games"] != raw["games"]:
        raise ValueError("Incomplete run")
    frozen = read(args.folder / "frozen.json")
    for old, row in zip(frozen, raw["rows"], strict=True):
        if old != {k: row[k] for k in row if k not in ("test", "test_games", "test_caps")}:
            raise ValueError("Post-selection change")
    atomic(args.out, dict(**raw, summary=summarize(raw["rows"])))
