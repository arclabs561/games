"""P101 preserves useful traits and limits equivalent teams before evaluation."""

import json
import random
import subprocess
from collections import Counter
from copy import deepcopy

import pytest

from pokemon import p98_ops, p101_ops
from pokemon.evolution_trace import battle_key, lineup
from pokemon.overnight import HERE, ask
from pokemon.p69_analysis import verify_team
from pokemon.p74_builds import NoCrossError, OpenRefinement
from pokemon.p98 import restrict_routes
from pokemon.stat_goals import STATS, stat_value
from tests.frontier_paths import EMERALD_ROOT, SHOWDOWN_ROOT
from tests.test_pokemon_p74_builds import sampler as stub_sampler


def configured():
    sampler, _, _ = stub_sampler()
    details = json.loads((HERE / "results/width.json").read_bytes())["details"]
    archive = json.loads((HERE / "results/p98.json").read_bytes())
    for row in archive["rows"]:
        for m in row["team"]:
            sampler.presets.setdefault(m["species"], deepcopy(m))
            sampler.pool.moves.setdefault(m["species"], list(m["moves"]))
    sampler.info = {n: {"base": details[n]["base"]} for n in sampler.presets}
    sampler.p98_types = {n: details[n]["types"] for n in sampler.presets}

    def accepted(team):
        held = [m["item"] for m in team if m["item"]]
        return len({m["species"] for m in team}) == 3 and len(set(held)) == len(held)

    sampler.accepted = accepted

    def stats(team):
        return [
            {
                s: stat_value(
                    s, details[m["species"]]["base"][s], m["ivs"][s], m["evs"][s], 50, m["nature"]
                )
                for s in STATS
            }
            for m in team
        ]

    sampler.stats = stats
    sampler.p98_moves = {
        m: dict(category="Physical", power=50, accuracy=100, type="Normal", power_kind="fixed_base")
        for moves in sampler.pool.moves.values()
        for m in moves
    }
    for m in ("Protect", "Rest", "Splash"):
        sampler.p98_moves[m] = dict(
            category="Status", power=0, accuracy=0, type="Normal", power_kind="none"
        )
    return sampler


def starting(sampler):
    # All entries are recorded P98 starting specimens; the fixture keeps actual stats.
    data = json.loads((HERE / "results/p98.json").read_bytes())
    candidates: list[dict] = [
        dict(deepcopy(r), states=[None] * 3, program=None)
        for r in data["rows"]
        if r["arm"] == "start" and r["run"] == 1
    ]
    for b in candidates:
        b["stats"] = sampler.stats(b["team"])
        for mon in b["team"]:
            existing = sampler.pool.moves.setdefault(mon["species"], [])
            existing.extend(m for m in mon["moves"] if m not in existing)
            for m in mon["moves"]:
                sampler.p98_moves.setdefault(
                    m,
                    dict(
                        category="Physical",
                        power=50,
                        accuracy=100,
                        type="Normal",
                        power_kind="fixed_base",
                    ),
                )
    return dict(
        run=1,
        candidates=candidates,
        rounds=[
            dict(
                ids=list(range(16)), winner=0, scores={str(i): [16 - i, 16 - i] for i in range(16)}
            )
        ],
    )


def pair(sampler):
    team = json.loads((HERE / "results/p76.json").read_bytes())["finalists"][0]["team"]
    a: dict = dict(team=deepcopy(team), states=[None] * 3, program=None)
    b = deepcopy(a)
    mon = a["team"][0]
    mon["moves"] = ["Earthquake", "Tackle", "Protect", "Rest"]
    b["team"][0]["moves"] = ["Surf", "Protect", "Rest"]
    for move, power, category in (
        ("Earthquake", 100, "Physical"),
        ("Tackle", 35, "Physical"),
        ("Surf", 95, "Special"),
    ):
        sampler.p98_moves[move] = dict(
            category=category, power=power, accuracy=100, type="Normal", power_kind="fixed_base"
        )
    return a, b


def proposed(a, b, op, source=0):
    return dict(
        team=deepcopy(a["team"]),
        states=[None] * 3,
        op=op,
        slot=0,
        inherited=[[0, source, 0, 0], [0] * 4, [0] * 4],
        second_slots=[0, 1, 2],
    )


def test_move_preservation_uses_the_actual_crossed_member_and_allows_support_only():
    sampler = configured()
    a, b = pair(sampler)
    original = deepcopy((a, b))
    candidate = proposed(a, b, "moveset", 1)
    candidate["team"][0]["moves"] = ["Protect", "Rest", "Splash", "Tackle"]
    assert p101_ops.protect_edit(sampler, random.Random(2), candidate, a, b)
    assert candidate["preserved_attack"] == "Surf"
    assert "Surf" in candidate["team"][0]["moves"]
    assert candidate["repair"] == dict(kind="preserve_attack", move="Surf")
    assert (a, b) == original
    b["team"][0]["moves"] = ["Protect", "Rest"]
    candidate = proposed(a, b, "moveset", 1)
    candidate["team"][0]["moves"] = ["Protect", "Rest", "Splash"]
    assert p101_ops.protect_edit(sampler, random.Random(2), candidate, a, b)
    assert p101_ops.attacks(sampler, candidate["team"][0]) == []


def test_last_attack_rejection_and_real_stat_threshold():
    sampler = configured()
    a, b = pair(sampler)
    a["team"][0]["moves"] = ["Earthquake", "Protect", "Rest"]
    candidate = proposed(a, b, "move")
    candidate["team"][0]["moves"] = ["Splash", "Protect", "Rest"]
    assert not p101_ops.protect_edit(sampler, random.Random(3), candidate, a, b)
    assert sampler.rejected["p101_last_attack"] == 1
    for mon in (a["team"][0], b["team"][0]):
        mon["evs"] = dict.fromkeys(STATS, 0)
    candidate = proposed(a, b, "ev_local")
    candidate["team"][0]["evs"]["hp"] = 1
    before = sampler.stats([a["team"][0]])[0]
    assert p101_ops.protect_edit(sampler, random.Random(3), candidate, a, b)
    after = sampler.stats([candidate["team"][0]])[0]
    assert sum(v > before[k] for k, v in after.items()) == 1
    assert all(v >= before[k] for k, v in after.items())
    assert candidate["repair"]["kind"] == "ev_threshold"
    assert sum(candidate["team"][0]["evs"].values()) <= 510


def test_population_keeps_four_fresh_lineups_and_caps_all_variants():
    def play():
        sampler = configured()
        row = starting(sampler)
        original = deepcopy(row["candidates"])
        for g in range(1, 4):
            history = deepcopy(row["candidates"])
            known = {lineup(b) for b in history}
            ids = p101_ops.advance(sampler, row, g)
            assert len(ids) == len(set(ids)) == 16
            new = [row["candidates"][i] for i in ids]
            assert row["candidates"][: len(history)] == history
            assert [b["p101_origin"] for b in new[1:5]] == ["immigrant"] * 4
            assert all(lineup(b) not in known for b in new[1:5])
            assert max(Counter(map(lineup, new)).values()) <= 3
            assert len({battle_key(b) for b in row["candidates"]}) == len(row["candidates"])
            assert all(
                b.get("fallback", False) or b.get("p101_origin") == "offspring" for b in new[5:]
            )
            for b in new:
                verify_team(b["team"], b["stats"])
            if g < 3:
                row["rounds"].append(
                    dict(
                        ids=ids, winner=ids[-1], scores={str(i): [k, k] for k, i in enumerate(ids)}
                    )
                )
        assert row["candidates"][:16] == original
        assert len(row["candidates"]) == 61
        return row

    assert play() == play()


def test_pair_exhaustion_falls_back_without_reusing_a_lineup(monkeypatch):
    sampler = configured()
    row = starting(sampler)
    known = {lineup(b) for b in row["candidates"]}

    def reject(*args):
        raise NoCrossError("fixture exhaustion")

    monkeypatch.setattr(p98_ops, "child", reject)
    ids = p101_ops.advance(sampler, row, 1)
    children = [row["candidates"][i] for i in ids[5:]]
    assert len(children) == 11 and all(b["fallback"] for b in children)
    assert all(lineup(b) not in known for b in children)
    assert sampler.rejected["p101_pair_exhausted"] == 32 * 11
    assert sampler.rejected["p101_fallback"] == 11


def test_round_validation_prevents_ranking_incomparable_scores():
    sampler = configured()
    row = starting(sampler)
    row["rounds"][0]["scores"]["0"].append(7)
    before = deepcopy(row)
    with pytest.raises(ValueError, match="scored"):
        p101_ops.advance(sampler, row, 1)
    assert row == before


def test_unfillable_population_does_not_append_partial_candidates(monkeypatch):
    sampler = configured()
    row = starting(sampler)
    before = deepcopy(row)

    def reject(*args, **kwargs):
        raise NoCrossError("fixture has no fresh team")

    monkeypatch.setattr(p101_ops, "_fresh", reject)
    with pytest.raises(NoCrossError, match="no fresh"):
        p101_ops.advance(sampler, row, 1)
    assert row == before


@pytest.mark.skipif(
    not EMERALD_ROOT.exists() or not SHOWDOWN_ROOT.exists(), reason="Pinned engine required"
)
def test_new_population_passes_real_teaching_and_battle_validation():
    from pokemon.overnight import Box
    from pokemon.p76_pool import prepare

    with subprocess.Popen(
        ["node", str(HERE / "p18_validate.js"), str(SHOWDOWN_ROOT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        sampler = OpenRefinement(EMERALD_ROOT, proc, Box(EMERALD_ROOT).names)
        sampler.presets = prepare(sampler, EMERALD_ROOT)
        restrict_routes(sampler.pool)
        p98_ops.configure(sampler, EMERALD_ROOT)
        row = starting(sampler)
        ids = p101_ops.advance(sampler, row, 1)
        teams = [row["candidates"][i]["team"] for i in ids]
        assert all(sampler.pool.valid(t) for t in teams)
        assert all(ask(proc, dict(teams=teams, level=50)))
