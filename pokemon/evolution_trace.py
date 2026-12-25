"""Post-hoc diagnostics for P98, including replay of selection from archived scores."""

import argparse
import json
import random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean

from pokemon.overnight import HERE, atomic
from pokemon.p55 import digest
from pokemon.p69_builds import BLOCKS
from pokemon.p98 import ARMS, ATTEMPTS, RUNS, WIDTH
from pokemon.p98_report import audit, contrast
from pokemon.scale_audit import verify


def battle_key(b):
    """Group EV aliases only for a fixed level and player that does not read EVs.

    Keep IVs (including Hidden Power), move order, the full player and all
    other fields. The original EVs must remain available for future breeding.
    """
    members = [
        {**{k: v for k, v in m.items() if k != "evs"}, "stats": s}
        for m, s in zip(b["team"], b["stats"], strict=True)
    ]
    return json.dumps([members, b["program"]], sort_keys=True, separators=(",", ":"))


def lineup(b):
    return tuple(m["species"] for m in b["team"])


class Admission:
    """An optional filter before paying to score a P98 proposal.

    Seed history with all previous setups. Count a retained winner once in the
    current round even though it was evaluated before. A rejection leaves the
    slot open for another proposal. Keep all accepted raw genomes unchanged.
    """

    def __init__(self, previous, winner, *, max_variants):
        if type(max_variants) is not int or not 1 <= max_variants <= WIDTH:
            raise ValueError("Invalid limit on lineup variants")
        self.limit = max_variants
        self.seen = {battle_key(b) for b in previous}
        self.seen.add(battle_key(winner))
        self.counts = Counter([lineup(winner)])

    def consider(self, b):
        key = battle_key(b)
        if key in self.seen:
            return "same_stats"
        team = lineup(b)
        if self.counts[team] >= self.limit:
            return "lineup_limit"
        self.seen.add(key)
        self.counts[team] += 1
        return "accepted"


def direct_edits(row):
    """Only compare a retained winner and its own child on the next two lists.

    Require every other field of all three Pokémon to match, including move order.
    Return and Frustration can change derived friendship with the move list.
    """
    groups = {
        "move": ("moves", "happiness"),
        "moveset": ("moves", "happiness"),
        "training": ("evs",),
        "ev_local": ("evs",),
        "item": ("item",),
        "specimen": BLOCKS[0],
    }
    pool = row["candidates"]
    records = []
    for g, (prev, now) in enumerate(zip(row["rounds"][:-1], row["rounds"][1:], strict=True), 2):
        w = prev["winner"]
        original = pool[w]["team"]
        for i in now["ids"][1:]:
            b = pool[i]
            k, j = b["op"], b["slot"]
            if k not in groups or w not in b["parents"]:
                continue
            start, end = original[j], b["team"][j]
            rebuilt = original.copy()
            rebuilt[j] = {**start, **{f: end[f] for f in groups[k]}}
            if rebuilt != b["team"] or original == rebuilt:
                continue
            records.append(
                dict(
                    round=g,
                    prior=w + 1,
                    child=i + 1,
                    op=k,
                    species=start["species"],
                    before={f: start[f] for f in groups[k]},
                    after={f: end[f] for f in groups[k]},
                    old=now["scores"][str(w)],
                    new=now["scores"][str(i)],
                    stat_change=pool[w]["stats"][j] != b["stats"][j],
                )
            )
    return records


def audit_run(row):
    builds = row["candidates"]
    keys = [battle_key(b) for b in builds]
    rounds = []
    duplicates = []
    repeated_draws = 0
    for g, p in enumerate(row["rounds"], 1):
        slots = defaultdict(list)
        species = Counter()
        screening = Counter()
        if g > 1:
            retained, *new = p["ids"]
            gate = Admission(builds[: new[0]], builds[retained], max_variants=3)
            screening.update(gate.consider(builds[i]) for i in new)
        for i in p["ids"]:
            slots[keys[i]].append(i)
            species[lineup(builds[i])] += 1
        for ids in slots.values():
            if len(ids) < 2:
                continue
            streaks = [p["scores"][str(i)] for i in ids]
            verify(all(v == streaks[0] for v in streaks), "EV aliases played differently")
            duplicates.append(
                dict(
                    round=g,
                    team=lineup(builds[ids[0]]),
                    setups=[i + 1 for i in ids],
                    streaks=streaks[0],
                    evs=[[m["evs"] for m in builds[i]["team"]] for i in ids],
                )
            )
        totals = sorted((sum(x) for x in p["scores"].values()), reverse=True)
        top, n = species.most_common(1)[0]
        rounds.append(
            dict(
                lineups=len(species),
                largest=n,
                team=top,
                margin=(totals[0] - totals[1]) / 2,
                repeat_slots=WIDTH - len(slots),
                screening=dict(screening),
            )
        )
    for b in builds[WIDTH:]:
        for drawn in b.get("draws", []):
            repeated_draws += len(set(keys[j] for j in drawn)) < len(drawn)
    return dict(
        run=row["run"],
        arm=row["arm"],
        rounds=rounds,
        duplicates=duplicates,
        redundant=len(keys) - len(set(keys)),
        repeated_draws=repeated_draws,
        shortlist=len(row["selection"]["scores"]),
        edits=direct_edits(row),
    )


def replay(starts, panel, run):
    """Retest the top 2 or 4 starters at eight extra attempts per run.

    Split the common test panel into four groups of four. Each group
    supplies extra screening scores once, leaving twelve for evaluation.
    The recorded two-list winner always wins any tied initial ranking.
    """
    original = starts["winner"]
    rng = random.Random(f"P100-ties-{run}")
    ranked = starts["ids"].copy()
    rng.shuffle(ranked)
    ranked.sort(key=lambda k: (-sum(starts["scores"][str(k)]), k != original))
    verify(ranked[0] == original, "First winner")
    cases = []
    for fold in range(4):
        lo = 4 * fold

        def outcome(i, lo=lo):
            return mean(panel[i][:lo] + panel[i][lo + 4 :])

        case = {"winner": original, "score": outcome(original)}
        for count in (2, 4):

            def score(i, lo=lo, count=count):
                return sum(starts["scores"][str(i)]) + sum(panel[i][lo : lo + 8 // count])

            selected = max(ranked[:count], key=score)
            case[str(count)] = dict(id=selected, score=outcome(selected))
        cases.append(case)
    return cases


def summarize(records):
    later = [r for x in records for r in x["rounds"][1:]]
    changes = defaultdict(list)
    for x in records:
        for edit in x["edits"]:
            changes[edit["op"]].append((sum(edit["new"]) - sum(edit["old"])) / 2)
    return dict(
        direct={
            key: dict(
                n=len(ds),
                higher=sum(x > 0 for x in ds),
                same=ds.count(0),
                lower=sum(x < 0 for x in ds),
                mean=mean(ds),
            )
            for key, ds in changes.items()
        },
        round_means=[mean(x["rounds"][j]["lineups"] for x in records) for j in range(4)],
        close=sum(r["margin"] <= 1 for r in later),
        later=len(later),
        ties=sum(r["margin"] == 0 for r in later),
        shortlist=mean(x["shortlist"] for x in records),
        redundant=sum(x["redundant"] for x in records),
        duplicate_slots=sum(x["repeat_slots"] for x in later),
        affected_rounds=sum(x["repeat_slots"] > 0 for x in later),
        screening=dict(sum((Counter(x["screening"]) for x in later), Counter())),
        repeated_draws=sum(x["repeated_draws"] for x in records),
    )


def analyze(folder):
    study = json.loads((HERE / "results/p98.json").read_bytes())
    verify(digest(folder / "frozen.json") == study["frozen"], "Wrong P98 checkpoint")
    groups = json.loads((folder / "frozen.json").read_bytes())
    details = json.loads((HERE / "results/width.json").read_bytes())["details"]
    verify(len(groups) == RUNS, "Run count")
    records = {a: [] for a in ARMS}
    differences = {a: [] for a in ARMS}
    initial = []
    folds = []
    for run, group in enumerate(groups, 1):
        verify([r["arm"] for r in group] == list(ARMS), "Arm order")
        test = [r for r in study["rows"] if r["run"] == run]
        verify([r["arm"] for r in test] == ["start"] * WIDTH + list(ARMS), "Test order")
        start = group[0]["rounds"][0]
        selected = start["winner"]
        values = [r["test"] for r in test[:WIDTH]]
        verify(all(len(s) == ATTEMPTS for s in values), "Holdout length")
        initial.append(mean(values[selected]))
        folds.append(replay(start, values, run))
        for row, final in zip(group, test[WIDTH:], strict=True):
            a = row["arm"]
            verify(row["run"] == run and row["rounds"][0] == start, "Unpaired start")
            audit(row, details)
            ids = list(range(WIDTH)) + [row["selection"]["winner"]]
            expected = [*test[:WIDTH], final]
            for i, r in zip(ids, expected, strict=True):
                verify(
                    r["id"] == i + 1 and r["team"] == row["candidates"][i]["team"],
                    "Roster mismatch",
                )
            records[a].append(audit_run(row))
            differences[a].append(
                [x - y for x, y in zip(final["test"], values[selected], strict=True)]
            )
    retest = {}
    for n in ("2", "4"):
        gaps = [mean(c[n]["score"] - c["score"] for c in group) for group in folds]
        retest[n] = dict(
            mean=mean(gaps),
            run_gaps=gaps,
            positive=sum(x > 0 for x in gaps),
            changed=sum(c[n]["id"] != c["winner"] for group in folds for c in group),
        )
    return dict(
        checkpoint=study["frozen"],
        arms={a: summarize(records[a]) for a in ARMS},
        records=records,
        initial_mean=mean(initial),
        gain={a: contrast(v) for a, v in differences.items()},
        narrower=sum(
            x["rounds"][-1]["lineups"] < y["rounds"][-1]["lineups"]
            for x, y in zip(records["mixed"], records["standard"], strict=True)
        ),
        retest=retest,
        folds=folds,
        draw_chance=[1 - comb(WIDTH - n, 3) / comb(WIDTH, 3) for n in (1, 2, 3)],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    data = analyze(cli.parse_args().folder)
    atomic(HERE / "results/p98-trace.json", data)
    print(json.dumps({k: v for k, v in data.items() if k not in ("records", "folds")}, indent=2))
