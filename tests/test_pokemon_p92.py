"""Conditional opponent draws match the Tower's own sampler."""

import random
from collections import Counter
from types import SimpleNamespace

from pokemon.p12_panel import TowerPanel
from pokemon.p92 import SKIP, given_lead, parties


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
