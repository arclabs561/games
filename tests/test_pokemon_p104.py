"""Mechanism controls and seeded real-operator audit for P104."""

import random
from collections import Counter
from copy import deepcopy

from pokemon import p104_ops
from pokemon.p69_analysis import identity
from pokemon.p104 import interval
from tests.test_pokemon_p101_ops import configured, starting


def test_actual_choices_and_common_ties():
    scores = {"0": [3, 0], "1": [3, 0], "2": [0, 3], "3": [4, 4]}
    expected = {"near": 1, "far": 2, "cover": 3, "fitness": 3}
    for rule, winner in expected.items():
        row = p104_ops.mate(0, [1, 2, 3], scores, rule, random.Random(1))
        assert row["selected"] == winner
    equal = {str(i): [2, 2] for i in range(4)}
    for rule in p104_ops.RULES:
        row = p104_ops.mate(0, [1, 2, 3], equal, rule, random.Random(1))
        assert row["selected"] == row["fitness"]
        assert row["preference_ties"] == row["fitness_ties"]


def test_shuffle_preserves_counts_and_inheritance_obeys_donor():
    labels = p104_ops.initial("audit")
    for arm in ("shuffled", "inherited"):
        row: dict = dict(
            run="audit", arm=arm, rounds=[dict(ids=list(range(8)))], preferences=labels.copy()
        )
        p104_ops.assign(row, 1)
        assert Counter(row["preferences"].values()) == Counter(labels.values())
        if arm == "inherited":
            assert row["preferences"] == labels
        else:
            assert row["preferences"] != labels
    outcomes = [p104_ops.inherit(labels, [0, 1], random.Random(i)) for i in range(200)]
    assert {x["donor"] for x in outcomes} == {0, 1}
    assert any(x["mutated"] for x in outcomes)
    for x in outcomes:
        assert x["before"] == labels[x["donor"]]
        assert (x["before"] != x["after"]) == x["mutated"]


def test_seeded_real_operator_records_inheritance_and_identity():
    sampler = configured()
    row = starting(sampler)
    row["candidates"] = row["candidates"][:8]
    row["rounds"][0]["ids"] = list(range(8))
    row["rounds"][0]["winner"] = 0
    row["rounds"][0]["scores"] = {str(i): [i, 7 - i] for i in range(8)}
    row.update(arm="inherited", preferences=p104_ops.initial("audit"))
    original = deepcopy(row["candidates"])
    ids = p104_ops.advance(sampler, row, 1)
    assert len(set(ids)) == 8
    assert row["candidates"][:8] == original
    accepted = [x for x in row["choices"] if x["accepted"]]
    assert accepted
    for event in accepted:
        child = row["candidates"][event["child"]]
        assert child["parents"] == [event["chooser"], event["selected"]]
        assert row["preferences"][event["child"]] == event["inheritance"]["after"]
    assert len({identity(row["candidates"][i]["team"]) for i in ids}) == 8
    assert all("preference" not in x for x in row["candidates"])


def test_run_level_interval():
    assert interval([[2] * 8] * 12)["interval"] == [2, 2]
    assert interval([[i - 6] * 8 for i in range(12)])["mean"] == -0.5
