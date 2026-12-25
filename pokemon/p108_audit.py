"""Audit recorded P108 source masks and population slots without resimulation."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pokemon.p105 import mappings
from pokemon.team_genome import contributions, identity


def audit(rows):
    assert len(rows) == 24
    totals = Counter()
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        assert left["candidates"][:8] == right["candidates"][:8]
    for row in rows:
        builds = row["candidates"]
        assert len(row["rounds"]) == 4
        for previous, current in zip(row["rounds"][:-1], row["rounds"][1:], strict=True):
            ids = current["ids"]
            assert len(ids) == len(set(ids)) == 8
            assert len({identity(builds[i]["team"]) for i in ids}) == 8
            assert ids.count(previous["winner"]) == 1
        for event in row["choices"]:
            if not event["accepted"]:
                continue
            child = builds[event["child"]]
            assert child["parents"] == event["parents"]
            assert child["p108_origin"] == event["kind"]
            assert child["contributions"] == contributions(child, builds)
            for donor, draw in zip(event["parents"], event["draws"], strict=True):
                assert donor in draw and len(set(draw)) == 3
            a, b = [builds[i] for i in child["parents"]]
            if event["kind"] == "whole":
                assert child["contributions"] == [0, 1]
                assert child["second_slots"] in mappings(a, b, expanded=row["arm"] == "expanded")
                assert child["order"] is None and child["shuffled_moves"] is None
                for slot, mask in enumerate(child["inherited"]):
                    assert len(set(mask)) == 1
                    donor = (a, b)[mask[0]]
                    source_slot = child["second_slots"][slot] if mask[0] else slot
                    assert child["team"][slot] == donor["team"][source_slot]
            if event["kind"] == "single":
                assert child["copied_first"]
            totals[row["arm"] + "_" + event["kind"]] += 1
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("frozen", type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(json.loads(args.frozen.read_text())), sort_keys=True))
