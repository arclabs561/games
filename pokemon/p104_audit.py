"""Check P104's recorded choices against frozen common practice outcomes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pokemon.p104_ops import RULES


def audit(rows):
    counts = Counter()
    assert len(rows) == 24
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        assert left["arm"] == "shuffled" and right["arm"] == "inherited"
        assert left["candidates"][:8] == right["candidates"][:8]
        assert left["preference_rounds"][0]["before"] == right["preference_rounds"][0]["before"]
    for row in rows:
        assert len(row["rounds"]) == 4
        for stage in row["preference_rounds"]:
            assert Counter(stage["before"]) == Counter(stage["after"])
            if row["arm"] == "inherited":
                assert stage["before"] == stage["after"]
        for event in row["choices"]:
            prior = row["rounds"][event["generation"] - 1]
            stage = row["preference_rounds"][event["generation"] - 1]
            labels = dict(zip(stage["ids"], stage["after"], strict=True))
            chooser, pool = event["chooser"], event["pool"]
            assert set(pool) == set(prior["ids"]) - {chooser}
            assert event["preference"] == labels[chooser]
            scores = prior["scores"]
            own = scores[str(chooser)]
            sums = {i: sum(scores[str(i)]) for i in pool}
            distance = {
                i: sum(abs(a - b) for a, b in zip(own, scores[str(i)], strict=True)) for i in pool
            }
            coverage = {
                i: sum(max(0, b - a) for a, b in zip(own, scores[str(i)], strict=True))
                for i in pool
            }
            values = {
                "fitness": sums,
                "near": {i: -v for i, v in distance.items()},
                "far": distance,
                "cover": coverage,
            }[event["preference"]]
            best = {i for i in pool if values[i] == max(values.values())}
            fit = {i for i in pool if sums[i] == max(sums.values())}
            assert best == set(event["preference_ties"])
            assert fit == set(event["fitness_ties"])
            assert event["selected"] in best and event["fitness"] in fit
            if best == fit:
                assert event["selected"] == event["fitness"]
            counts["choices"] += 1
            if event["accepted"]:
                child = row["candidates"][event["child"]]
                assert child["parents"] == [chooser, event["selected"]]
                gene = event["inheritance"]
                assert gene["donor"] in child["parents"]
                assert gene["before"] == labels[gene["donor"]]
                assert gene["after"] in RULES
                assert (gene["after"] != gene["before"]) == gene["mutated"]
                assert stage["survivors"][str(event["child"])] == gene["after"]
                counts["accepted"] += 1
                counts["mutated"] += gene["mutated"]
    return dict(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("frozen", type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(json.loads(args.frozen.read_text())), sort_keys=True))
