"""Recount complete paired P9 generations from the two append-only journals.

This reader never requests new games or reads beyond the requested selection
prefix. The two tie rules are compared only within observed risk sets.
"""

import argparse
import gzip
import json
import random
import re
from collections import Counter
from functools import cache
from pathlib import Path

from pokemon.overnight import GOALS, ITEMS, POLICIES, Box

ROUNDS = (15, 31, 62, 125)
ACTIONS = re.compile(r"(?:(?:m[1-4]|s[23]|-|d[0-9a-z]){2})(?:,(?:m[1-4]|s[23]|-|d[0-9a-z]){2})*")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def result(row, index):
    win, cap, winner, actions, weather = row
    check(winner in ("p1", "p2", "") and type(cap) is bool and not (cap and winner), "winner")
    check(win == int(winner == ("p2" if index % 2 else "p1")), "side or win")
    check(actions and ACTIONS.fullmatch(actions) is not None and isinstance(weather, list), "trace")
    return win


def rank(active, totals):
    # Reconstruct the actual rule with an explicit secondary key.
    previous = {v: i for i, v in enumerate(active)}
    actual = sorted(active, key=lambda i: (-totals[i], previous[i]))
    planned = sorted(active, key=lambda i: (-totals[i], i))
    return actual, planned


def fixture_trios(paths):
    seen = set()
    exact = set()
    for p in paths:
        with gzip.open(p / "games.jsonl.gz") as f:
            for line in f:
                for t in json.loads(line)[3]:
                    seen.add(frozenset(t))
                    exact.add(tuple(t))
    return seen, exact


def fixtures(paths, test):
    seen, exact = fixture_trios(paths)
    return dict(
        fixture_trios=len(seen),
        unordered_overlap=len(seen & {frozenset(t) for t in test}),
        same_order=len(exact & {tuple(t) for t in test}),
    )


def audit(run, root, pairs, prior=()):
    check(0 < pairs <= 1000, "selection prefix")
    box = Box(root)
    manifest = json.loads((run / "manifest.json").read_text())
    check(manifest["revision"] == "5d573ae8760fe5e00cd5cbb8310c06d691ad8246", "unexpected producer")
    check(manifest["engine"] == "5b88c476113d51a939bddbcd00b5cd182a5d8058", "unexpected simulator")
    test = manifest["test"]
    check(manifest["goals"] == json.loads(json.dumps(GOALS)), "training table")
    check(
        len(test) == 4900 and test == list(box.sample(random.Random("P9-test"), 4900)), "test draw"
    )
    reserved = {frozenset(t) for t in test}
    check(len(reserved) == 4900 and not reserved.intersection(box.blocked), "reserved trio")
    box.blocked.update(reserved)
    counts = Counter()
    flips = []
    first_changes = []
    policies = Counter()
    leads = Counter()
    selected = Counter()
    banks = {}
    prefix_match = 0
    repeat_trios = set()
    opening = Counter()
    wasted = Counter()
    capped_by_species = Counter()
    duplicate_by_arm = Counter()
    counters = Counter()
    champion_exposure = {a: Counter() for a in ("evolution", "random")}
    opponents = {}
    for n in box.opps:
        base = box.info[n]["base"]
        gene = (n, int(base["spa"] > base["atk"]), "", next(iter(box.available[n][1:]), ""))
        opponents[n] = box.materialize(gene)[0]["moves"]

    # Only score turn-one commands. A later switch, disabling or a KO can
    # make a requested move fail to execute.
    def commands(i, foe, moves, target, side):
        if not i.startswith("m"):
            return
        pos = int(i[1]) - 1
        check(0 <= pos < len(moves), "opening slot")
        name = moves[pos]
        opening[side + "_" + str(pos + 1)] += 1
        ability = box.stock[target]["ability"]
        if (name in ("Earthquake", "Mud-Slap", "Mud Shot") and ability == "Levitate") or (
            name == "Spore" and ability in ("Insomnia", "Vital Spirit")
        ):
            wasted[(side, foe, name, target)] += 1
            return True
        return False

    @cache
    def inspect(gene):
        name, goal, item, move = gene
        check(
            name in box.stock and 0 <= goal < 8 and item in ITEMS and move in box.available[name],
            "gene",
        )
        m, stats = box.materialize(gene)
        check(m["ivs"] == box.stock[name]["ivs"] and m["level"] == 50, "specimen")
        check(sum(m["evs"].values()) <= 508 and all(0 <= x <= 252 for x in m["evs"].values()), "EV")
        check(len(set(m["moves"])) == len(m["moves"]) and 1 <= len(m["moves"]) <= 4, "moves")
        return (name, item, tuple(m["moves"]), tuple(m["evs"].values())), stats["spe"]

    with gzip.open(run / "games.jsonl.gz") as trace, (run / "races.jsonl").open() as journal:
        for k in range(pairs):
            s, g = k // 100 + 1, k % 100 + 1
            expected = list(box.sample(random.Random(f"P9-{s}-{g}"), 233))
            check(not reserved.intersection(map(frozenset, expected)), "test leak")
            check(len(set(map(frozenset, expected))) == 233, "duplicate opponents")
            repeat_trios.update(map(frozenset, expected))
            shared = {}
            founders = []
            for arm in ("evolution", "random"):
                ops = json.loads(next(journal))
                race = json.loads(next(journal))
                for entry in (ops, race):
                    check(
                        (entry["seed"], entry["generation"], entry["arm"]) == (s, g, arm),
                        "journal order",
                    )
                check(len(ops["operators"]) == 32, "operator count")
                teams = race["entrants"]
                check(len(teams) == 64 and len(set(map(str, teams))) == 64, "duplicate entrants")
                if g > 1:
                    check(teams[:32] == banks[arm], "survivors")
                elif arm == "evolution":
                    founders = teams[:32]
                else:
                    check(founders == teams[:32], "different founders")
                builds = []
                for t in teams:
                    check(
                        len(t) == 4 and t[-1] in POLICIES and len({z[0] for z in t[:3]}) == 3,
                        "roster",
                    )
                    items = [z[2] for z in t[:3] if z[2]]
                    check(len(set(items)) == len(items), "item clause")
                    builds.append((tuple(inspect(tuple(z))[0] for z in t[:3]), t[3]))
                counts["redundant_builds"] += 64 - len(set(builds))
                duplicate_by_arm[arm] += 64 - len(set(builds))
                totals = [0] * 64
                start = 0
                active = list(range(64))
                reserve = []
                changed = False
                for r, n in enumerate(ROUNDS):
                    label, block, players, opps, values = json.loads(next(trace))
                    check(label == f"{s}-{g}-{r}" and block == -1, "batch seed label")
                    check(
                        opps == expected[start : start + n]
                        and players == [teams[i] for i in active],
                        "batch draw",
                    )
                    for j, foe in enumerate(opps):
                        leads[
                            f"p{j % 2 + 1}_" + ("500+" if foe[0] in box.leads else "420-499")
                        ] += 1
                    for i, row in zip(active, values, strict=True):
                        check(len(row) == n, "incomplete game row")
                        lead = builds[i][0][0]
                        for j, b in enumerate(row):
                            totals[i] += result(b, j)
                            cmd = b[3].split(",", 1)[0]
                            check(len(cmd) == 4, "opening command")
                            a, c = cmd[:2], cmd[2:]
                            if j % 2:
                                a, c = c, a
                            name = opps[j][0]
                            commands(a, lead[0], lead[2], name, "candidate")
                            flagged = commands(c, name, opponents[name], lead[0], "opponent")
                            if teams[i] == race["champion"]:
                                summary = champion_exposure[arm]
                                summary["games"] += 1
                                summary["latios_lead"] += lead[0] == "Latios"
                                if flagged:
                                    summary["flagged"] += 1
                                    summary["wins_on_flagged"] += b[0]
                                    summary["no_opening_switch"] += a.startswith("m")
                                    summary["ground_vs_latios"] += lead[0] == "Latios"
                                    summary["earthquake_vs_latios"] += (
                                        lead[0] == "Latios"
                                        and opponents[name][int(c[1]) - 1] == "Earthquake"
                                    )
                            if b[1]:
                                capped_by_species.update(x[0] for x in teams[i][:3])
                        counts["games"] += n
                        counts["caps"] += sum(b[1] for b in row)
                        counts["draws"] += sum(not b[2] and not b[1] for b in row)
                        identity = r, builds[i]
                        if identity in shared:
                            check(shared[identity] == row, "non-reproducible duplicate")
                            prefix_match += n
                        else:
                            shared[identity] = row
                    active, planned = rank(active, totals)
                    start += n
                    if r < 3:
                        half = len(active) // 2
                        if set(active[:half]) != set(planned[:half]):
                            counters[f"round_{r + 1}"] += 1
                            counts["different_cutoffs"] += 1
                            changed = True
                        if r:
                            reserve = active[half:] + reserve
                        active = active[:half]
                counts["races_with_changed_cutoff"] += changed
                check(
                    race["totals"] == totals
                    and race["champion"] == teams[active[0]]
                    and race["wins"] == totals[active[0]],
                    "scores",
                )
                banks[arm] = [teams[i] for i in active + reserve]
                if planned[0] != active[0]:
                    flips.append([s, g, arm, planned[0], active[0], race["wins"]])
                    if not changed:
                        first_changes.append(flips[-1])
                winner = teams[active[0]]
                policies[arm + "_" + winner[-1]] += 1
                for z in winner[:3]:
                    selected[z[0]] += 1
                    if z[1] in (4, 5):
                        counts["speed_goals"] += 1
                        counts["missed_speed"] += inspect(tuple(z))[1] < 121
    check(counts["games"] == pairs * 7888, "total budget")
    return dict(
        commit=manifest["revision"],
        pairs=pairs,
        races=pairs * 2,
        **counts,
        matching_repeats=prefix_match,
        champion_exposure=champion_exposure,
        selection_unique_opponents=len(repeat_trios),
        changed_cutoffs_by_round=dict(counters),
        duplicate_by_arm=dict(duplicate_by_arm),
        opening_slots=dict(opening),
        immune_openers=sum(wasted.values()),
        immune_by_side={
            side: sum(v for k, v in wasted.items() if k[0] == side)
            for side in ("candidate", "opponent")
        },
        examples_immune=wasted.most_common(6),
        most_common_on_capped_teams=capped_by_species.most_common(3),
        fresh_leads_by_candidate_side=dict(
            Counter(
                f"p{i % 2 + 1}_" + ("500+" if t[0] in box.leads else "420-499")
                for i, t in enumerate(test)
            )
        ),
        panel_leads_by_candidate_side={k: v // 2 for k, v in leads.items()},
        observed_final_tie_flips=len(flips),
        flips_without_prior_cut_change=len(first_changes),
        examples=flips[:6],
        champion_players=dict(policies),
        most_frequent=selected.most_common(8),
        fixture_check=fixtures(prior, test),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pairs", type=int, required=True)
    p.add_argument("--fixture", type=Path, action="append", default=[])
    args = p.parse_args()
    print(json.dumps(audit(args.run, args.root, args.pairs, args.fixture), indent=2))
