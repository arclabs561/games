"""Conditional opponent draws match the Tower's own sampler."""

import random
from collections import Counter
from types import SimpleNamespace

import pytest

from pokemon.p12_panel import TowerPanel
from pokemon.p92 import ARMS, LISTS, SKIP, given_lead, parties
from pokemon.p92_analysis import report


def tower():
    """Four sets, where the two sharing an item can never appear together."""
    sets = {
        i: dict(species=s, item=item, nature="HARDY", moves=["TACKLE", "NONE"], evs={"hp": 0})
        for i, (s, item) in enumerate(
            [("MUK", "NONE"), ("MUK", "BERRY"), ("GOLEM", "BERRY"), ("JYNX", "A"), ("XATU", "B")]
        )
    }
    return SimpleNamespace(
        sets=sets,
        trainers={0: list(sets)},
        natures={"NATURE_HARDY": 0},
        species={s: (["X", "NONE"], 127) for s in ("MUK", "GOLEM", "JYNX", "XATU")},
        open_level=None,
    )


def label(party):
    return tuple((m["species"], m["item"]) for m in party)


def test_given_lead_matches_rejection_from_the_original_sampler():
    t, rng = tower(), random.Random(0)
    want: Counter = Counter()
    while sum(want.values()) < 6000:
        party = TowerPanel.party(t, rng, 0, 3)[1]
        if party[0]["species"] == "Muk":
            want[label(party)] += 1
    got = Counter(label(given_lead(t, rng, 0, "Muk")) for _ in range(6000))
    assert set(got) == set(want)
    assert max(abs(got[k] - want[k]) for k in want) < 250


def test_parties_skip_early_battles_and_reveal_only_when_asked():
    rival = [dict(species="Muk", secret=1), dict(species="Golem"), dict(species="Jynx")]
    games = [dict(trainer=0, rival=rival)] * (SKIP + 1)
    assert parties(tower(), games, "usual", "x") == ({}, [None] * (SKIP + 1))
    mons, rows = parties(tower(), games, "revealed", "x")
    assert rows[:SKIP] == [None] * SKIP
    assert [mons[k] for k in rows[SKIP][0]] == rival
    mons, rows = parties(tower(), games, "public", "x")
    assert all(mons[r[0]]["species"] == "Muk" for r in rows[SKIP])
    assert not any("secret" in m for m in mons.values())


def records(gain):
    """Public first turns add `gain` wins on every list and reveal adds one more."""
    add = dict(usual=0, public=gain, revealed=gain + 1)
    change = [dict(usual="move 1", chosen="switch 2")]
    return dict(
        revision="x",
        seconds=1,
        rows=[
            dict(
                arm=a, team=k, list=i, length=20 + i % 5 + add[a], changes=change if add[a] else []
            )
            for a in ARMS
            for k in (0, 1)
            for i in range(LISTS)
        ],
    )


def test_report_recovers_planted_gains():
    out = report(records(3))
    assert out["public_minus_usual"] == dict(
        mean=3.0, interval=[3.0, 3.0], sd=0.0, by_team=[3.0, 3.0]
    )
    assert out["revealed_minus_public"]["mean"] == 1
    assert out["kinds"]["public"] == {"move to switch": 128}


def test_a_missing_streak_is_an_error():
    raw = records(1)
    raw["rows"].pop()
    with pytest.raises(ValueError, match="Missing"):
        report(raw)


def test_late_losses_exclude_streaks_ending_before_planning():
    raw = records(0)
    for r in raw["rows"]:
        r["length"] = {0: SKIP - 1, 1: SKIP}.get(r["list"], 70)
    assert report(raw)["loss"]["usual"] == round(1 / (1 + (LISTS - 2) * (70 - SKIP)), 4)
    raw["rows"].append(raw["rows"][0])
    with pytest.raises(ValueError, match="Repeated"):
        report(raw)
