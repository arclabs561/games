"""Compare the recorded P80 finalists and decompose the P48 matchup tables."""

import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def disjoint(teams, count):
    """Return a witness or exhaust all increasing index tuples."""

    def visit(start, used, left):
        if left == 0:
            return []
        for i in range(start, len(teams) - left + 1):
            if used.isdisjoint(teams[i]):
                rest = visit(i + 1, used.union(teams[i]), left - 1)
                if rest is not None:
                    return [i, *rest]
        return None

    return visit(0, set(), count)


def best_group(teams):
    """A feasible ranked prefix stays feasible when another team is appended."""
    for count in range(min(5, len(teams)), 0, -1):
        witness = disjoint(teams, count)
        if witness is None:
            continue
        low, high = count - 1, len(teams)
        while high - low > 1:
            mid = (low + high) // 2
            found = disjoint(teams[:mid], count)
            if found is None:
                low = mid
            else:
                high, witness = mid, found
        return witness
    return []


def field(data):
    scores = np.asarray(data["scores"])
    builds = data["teams"]
    if (
        scores.ndim != 2
        or not scores.size
        or len(scores) != len(builds)
        or scores.dtype.kind not in "iu"
        or scores.min() < 0
        or scores.max() > 70
    ):
        raise ValueError("Invalid streak table")
    ranking = np.argsort(-scores.astype(np.int64).sum(axis=1), kind="stable")
    scores = scores[ranking]
    totals = scores.sum(axis=1).tolist()
    teams = [[m["species"] for m in builds[i]] for i in ranking]
    if any(len(t) != 3 or len(set(t)) != 3 for t in teams):
        raise ValueError("Expected three distinct species")
    bands = []
    for percent in (1, 5, 10, 100):
        boundary = totals[math.ceil(len(teams) * percent / 100) - 1]
        selected = teams[: sum(x >= boundary for x in totals)]
        species = Counter(name for team in selected for name in team)
        pairs = Counter(pair for team in selected for pair in combinations(sorted(team), 2))
        bands.append(
            dict(
                percent=percent,
                entries=len(selected),
                species=len(species),
                frequent=sorted(k for k, v in species.items() if v == max(species.values())),
                appearances=max(species.values()),
                pairs=[list(k) for k in sorted(pairs) if pairs[k] == max(pairs.values())],
                shared=max(pairs.values()),
            )
        )
    frequency = Counter(name for team in teams for name in team)
    banned = sorted(frequency, key=lambda name: (-frequency[name], name))[:10]
    allowed = [i for i, t in enumerate(teams) if set(t).isdisjoint(banned)]
    best = {}
    for name in sorted(frequency):
        rows = [i for i, t in enumerate(teams) if name in t]
        best[name] = [i for i in rows if totals[i] == totals[rows[0]]]
    return dict(
        attempts=scores.shape[1],
        teams=teams,
        totals=totals,
        bands=bands,
        group=best_group(teams),
        banned=banned,
        allowed=allowed,
        best=best,
        species_sets=len({tuple(sorted(t)) for t in teams}),
        original_indices=ranking.tolist(),
        silver=(scores >= 35).sum(axis=1).tolist(),
        gold=(scores >= 70).sum(axis=1).tolist(),
    )


def matchup(matrix):
    m = np.asarray(matrix, dtype=float) - 0.5
    if (
        m.ndim != 2
        or not m.size
        or m.shape[0] != m.shape[1]
        or np.max(np.abs(m)) > 0.5
        or not np.allclose(m, -m.T, atol=1e-10, rtol=0)
    ):
        raise ValueError("Expected complementary point shares")
    strength = m.mean(axis=1)
    fitted = strength[:, None] - strength[None, :]
    r = m - fitted
    if np.abs(r.sum(axis=1)).max() > 1e-8 or abs((r * fitted).sum()) > 1e-8:
        raise ValueError("Nonorthogonal decomposition")
    total = float((m * m).sum())
    return dict(entries=len(m), residual=round(float((r * r).sum()) / total, 10) if total else None)


def analyze():
    tower = field(json.loads((RESULTS / "p80.json").read_bytes()))
    games = json.loads((RESULTS / "p48.json").read_bytes())["generations"]
    return dict(
        tower=tower,
        matchups=[
            dict(
                generation=g["generation"],
                cycles=len(g["cycles"]),
                duplicates=len(g["duplicate_pairs"]),
                repeats=len(g["replicated_cycles"]),
                **matchup(g["matrix"]),
            )
            for g in games
        ],
    )


def guide():
    groups = []
    for name in ("variety", "species", "battles", "streaks", "prep"):
        groups.extend(json.loads((HERE / f"expert_{name}.json").read_bytes()))
    for group in groups:
        for q in group["questions"]:
            if (
                q["status"] not in {"measured", "partial", "open"}
                or not (HERE.parent / q["source"]).is_file()
            ):
                raise ValueError(q["q"])
    results = analyze()
    tower = results["tower"]
    data = json.loads((RESULTS / "p80.json").read_bytes())
    tower["builds"] = [data["teams"][i] for i in tower["original_indices"]]
    questions = {q["metric"]: q for group in groups for q in group["questions"] if "metric" in q}
    bands = tower["bands"][:3]
    questions["bands"]["a"] = (
        "Among the P80 finalists ranked by average streak, "
        + ", ".join(
            f"the top {b['percent']}% included {b['species']} species in {b['entries']} entries"
            for b in bands
        )
        + ". We round each cutoff up and keep all ties. The early rounds gave each trio just one attempt, so elimination could reflect a bad matchup."
    )
    b = bands[-1]
    pair = " and ".join(b["pairs"][0])
    pair_count = sum(set(b["pairs"][0]).issubset(team) for team in tower["teams"])
    questions["pair"]["a"] = (
        f"{pair} appeared together in {b['shared']} of the {b['entries']} highest scoring entries, compared with {pair_count} of {len(tower['teams'])} in the full final test."
    )
    questions["pair"]["a"] += (
        " To tell whether they help each other, we would also need comparable partners for each one separately."
    )
    questions["ban"]["a"] = (
        f"Removing the ten most frequent species leaves {len(tower['allowed'])} entries in this final test. A ban could change which teams qualify. Measuring its cost would require repeating selection under the ban and testing the winners against new trainers."
    )
    questions["group"]["a"] = (
        f"The largest collection we found, searching for up to five, has {len(tower['group'])} teams. We checked the entire finalist list and maximized the average streak of the weakest member of that collection. Other teams may exist outside this list."
    )

    def study(n):
        return json.loads((RESULTS / f"p{n}-summary.json").read_bytes())

    return dict(groups=groups, **results, **study(90), planning=study(92), copying=study(93))


if __name__ == "__main__":
    (RESULTS / "p86.json").write_text(json.dumps(analyze(), indent=2, allow_nan=False) + "\n")
