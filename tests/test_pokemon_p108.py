"""Actual mixed-population operator, mapping and paired-run uncertainty checks."""

from copy import deepcopy

from pokemon import p108_ops
from pokemon.p108 import interval
from pokemon.team_genome import contributions, identity
from tests.test_pokemon_p101_ops import configured, starting


def test_population_has_real_sources_dedicated_edits_and_no_clone_padding():
    for arm in ("positional", "expanded"):
        sampler = configured()
        row = starting(sampler)
        row["candidates"] = row["candidates"][:8]
        row["rounds"][0].update(
            ids=list(range(8)), winner=0, scores={str(i): [1, 1] for i in range(8)}
        )
        row["arm"] = arm
        before = deepcopy(row["candidates"])
        ids = p108_ops.advance(sampler, row, 1)
        assert ids.count(0) == 1 and len(set(ids)) == 8
        assert row["candidates"][:8] == before
        children = row["candidates"][8:]
        assert children[0]["p108_origin"] == "immigrant"
        assert all(c["p108_origin"] == "whole" for c in children[1:3])
        assert children[-1]["p108_origin"] == "single" and children[-1]["copied_first"]
        assert len({identity(row["candidates"][i]["team"]) for i in ids}) == 8
        for c in children[1:3]:
            assert contributions(c, row["candidates"]) == [0, 1]
            assert c["shuffled_moves"] is None and len(c["second_slots"]) == 3
        assert all(c["child"] in ids for c in row["choices"] if c["accepted"])


def test_mapping_expansion_contains_positional_children():
    sampler = configured()
    row = starting(sampler)
    witnessed = False
    for a in row["candidates"][:4]:
        for b in row["candidates"][4:8]:
            base = p108_ops.whole(a, b, sampler.accepted, False)
            expanded = p108_ops.whole(a, b, sampler.accepted, True)
            witnessed |= bool(base)
            assert {identity(c["team"]) for c in base} <= {identity(c["team"]) for c in expanded}
            assert all(contributions(c, [a, b]) == [0, 1] for c in expanded)
    assert witnessed


def test_bootstrap_resamples_runs_only():
    rows = [[1, 3] * 4] * 12
    assert interval(rows)["interval"] == [2, 2]
