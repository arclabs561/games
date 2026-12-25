"""Proposal diversity, source fidelity, repeatability and actual legality."""

import random
import subprocess
from copy import deepcopy

import pytest

from pokemon import p98_ops
from pokemon.overnight import HERE, ask
from pokemon.p69_analysis import identity, verify_team
from pokemon.p74_builds import NoCrossError, OpenRefinement
from pokemon.p76_analysis import contributions
from pokemon.stat_goals import STATS
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT
from tests.test_pokemon_p74_builds import sampler as stub_sampler


def configured_stub():
    s, a, b = stub_sampler()
    s.info = {n: {"base": dict.fromkeys(STATS, 100)} for n in s.presets}
    s.p98_types = dict.fromkeys(s.presets, ("Psychic",))
    s.p98_moves = {
        move: dict(category="Status", power_kind="none", power=0, accuracy=100, type="Normal")
        for pool in s.pool.moves.values()
        for move in pool
    }
    return s, a, b


def test_children_have_real_changes_and_replay_without_mutating_sources():
    s, a, b = configured_stub()
    before = deepcopy((a, b, s.presets))

    def produce():
        rng = random.Random(98)
        seen = {identity(a["team"]), identity(b["team"])}
        rows = [p98_ops.child(s, rng, a, b, seen) for _ in range(140)]
        assert len(seen) == 142
        return rows

    first = produce()
    assert first == produce()
    assert (a, b, s.presets) == before
    assert {r["op"] for r in first} >= {
        "crossover",
        "species",
        "move",
        "moveset",
        "ev_local",
        "training",
        "item",
        "lead",
    }
    assert any(r["copied_first"] for r in first)
    assert any(r["shuffled_moves"] is not None for r in first)
    for row in first:
        if row["op"] == "crossover":
            assert contributions(row, [a, b]) == [0, 1]
        if row["copied_first"]:
            assert all(mask == [0] * 4 for mask in row["inherited"])
        if row["op"] == "species":
            member = row["team"][row["slot"]]
            assert (
                member["species"] not in {m["species"] for m in a["team"] + b["team"]}
                or member != s.presets[member["species"]]
            )
        assert row["proposal_attempts"] <= 400
        assert all(len(m["moves"]) == len(set(m["moves"])) <= 4 for m in row["team"])


def test_local_training_can_fill_unused_budget_and_change_residues():
    rng = random.Random(982)
    initial = dict(zip(STATS, [2, 53, 200, 28, 7, 220], strict=True))
    partial = dict.fromkeys(STATS, 0)
    draws = [p98_ops.local_training(rng, initial) for _ in range(200)]
    fills = [p98_ops.local_training(rng, partial) for _ in range(100)]
    assert initial == dict(zip(STATS, [2, 53, 200, 28, 7, 220], strict=True))
    assert all(
        sum(v.values()) == 510 and max(v.values()) <= 255 and min(v.values()) >= 0 for v in draws
    )
    assert any(any(v[k] % 4 != initial[k] % 4 for k in STATS) for v in draws)
    assert all(1 <= sum(v.values()) <= 32 for v in fills)
    assert {k for v in fills for k in STATS if v[k]} == set(STATS)


def test_guidance_uses_gen_three_category_and_keeps_status_and_weak_moves():
    s, a, _ = configured_stub()
    mon = a["team"][0]
    mon["ivs"].update(atk=150, spa=50)
    s.p98_types[mon["species"]] = ("Ghost",)
    s.p98_moves = {
        "Shadow Ball": dict(
            category="Physical", power_kind="fixed_base", power=80, accuracy=100, type="Ghost"
        ),
        "Bite": dict(
            category="Special", power_kind="fixed_base", power=60, accuracy=100, type="Dark"
        ),
        "Splash": dict(category="Status", power_kind="none", power=0, accuracy=0, type="Normal"),
        "Peck": dict(
            category="Physical", power_kind="fixed_base", power=35, accuracy=100, type="Flying"
        ),
    }
    w = p98_ops.move_weights(s, mon, list(s.p98_moves))
    assert w == pytest.approx([181, 31, 40, 53.5])
    s.pool.moves[mon["species"]] = list(s.p98_moves)
    rng = random.Random(983)
    assert {p98_ops.moves(s, rng, mon, 1)[0] for _ in range(500)} == set(s.p98_moves)
    assert len(set(p98_ops.moves(s, rng, mon, 4))) == 4


def test_rejected_proposals_never_enter_seen():
    s, a, b = configured_stub()
    s.accepted = lambda _: False
    seen = {identity(a["team"]), identity(b["team"])}
    before = seen.copy()
    with pytest.raises(NoCrossError, match="proposal limit"):
        p98_ops.child(s, random.Random(984), a, b, seen)
    assert seen == before


def test_offspring_pass_real_resource_and_showdown_checks():
    if not EMERALD_ROOT.exists() or not SHOWDOWN_ROOT.exists():
        pytest.skip("Requires pinned Emerald and Showdown checkouts")
    _, a, b = stub_sampler()
    names = {m["species"] for row in (a, b) for m in row["team"]}
    all_presets, _, _ = stub_sampler()
    names.update(sorted(set(all_presets.presets) - names)[:5])
    with subprocess.Popen(
        ["node", str(HERE / "p18_validate.js"), str(SHOWDOWN_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        s = OpenRefinement(EMERALD_ROOT, proc, sorted(names))
        s.presets = {n: all_presets.presets[n] for n in names}
        p98_ops.configure(s, EMERALD_ROOT)
        rng = random.Random(985)
        seen = {identity(a["team"]), identity(b["team"])}
        children = [p98_ops.child(s, rng, a, b, seen) for _ in range(24)]
        replacements = [row for row in children if row["op"] == "species"]
        assert replacements
        for row in replacements:
            mon = row["team"][row["slot"]]
            assert isinstance(row["states"][row["slot"]], int)
            assert mon["ivs"] != s.presets[mon["species"]]["ivs"]
        for row in children:
            verify_team(row["team"], row["stats"])
            assert s.pool.valid(row["team"])
        assert all(ask(proc, dict(teams=[c["team"] for c in children], level=50)))


def test_move_order_can_survive_an_inner_proposal_gate(monkeypatch):
    from pokemon import team_genome

    sampler, a, _ = configured_stub()
    monkeypatch.setattr(p98_ops, "OPERATIONS", (("moveset", 1),))
    monkeypatch.setattr(
        p98_ops, "moves", lambda sampler, rng, mon, count: list(reversed(mon["moves"]))
    )
    # No move membership, EV, item or species can change with these parents.
    with pytest.raises(NoCrossError):
        p98_ops.child(sampler, random.Random(108), a, a, set())
    new = p98_ops.child(
        sampler,
        random.Random(108),
        a,
        a,
        set(),
        key_for=team_genome.identity,
        donors=team_genome.contributions,
    )
    assert identity(new["team"]) == identity(a["team"])
    assert team_genome.identity(new["team"]) != team_genome.identity(a["team"])
