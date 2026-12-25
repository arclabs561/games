"""Edit a fixed roster's player using P74's language of up to three rules."""

import json
from copy import deepcopy

from pokemon.p42 import ACTION, WHEN, mutate


class NoPlayerEditError(ValueError):
    """The proposal budget ended without an unseen player edit."""


def program(value):
    """Copy a valid P74 program, identifying an empty program with the baseline."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) > 3:
        raise ValueError("Expected at most three P74 rules")
    if any(
        not isinstance(rule, (list, tuple))
        or len(rule) != 2
        or rule[0] not in WHEN
        or rule[1] not in ACTION
        for rule in value
    ):
        raise ValueError("Unknown P74 condition or action")
    return [list(rule) for rule in value] or None


def battle_identity(candidate):
    """Serialize all supplied team fields, member/move order, and player rules.

    Ancestry and scores are excluded. An empty program and None invoke the same
    baseline player. This key makes no claim that different keys play differently.
    """
    return json.dumps(
        [candidate["team"], program(candidate["program"])],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _entry(parent, rules):
    # A new candidate must not inherit the previous candidate's evaluation or ancestry.
    return dict(
        **{k: deepcopy(parent[k]) for k in ("team", "stats", "states") if k in parent},
        program=program(rules),
    )


def paired_players(parent, rules):
    """Return two copied entries for p74.evaluate on the same supplied panels.

    The first uses the parent's player and the second uses rules. The caller
    supplies shared opponent schedules. No battle runs here and scores are not
    copied. Both entries keep every roster field, including move order.
    """
    baseline = _entry(parent, parent["program"])
    changed = _entry(parent, rules)
    if battle_identity(baseline) == battle_identity(changed):
        raise ValueError("A player comparison requires two different programs")
    return baseline, changed


def mutate_player(parent, rng, seen, *, max_attempts=256):
    """Add one unseen player variant to seen while preserving the whole roster.

    seen contains battle_identity keys. Sampling uses P74's insertion, replacement
    and deletion operator. A changed program can still make identical battle
    decisions. The caller records the parent ID and evaluates the new candidate.
    """
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("Expected a positive integer proposal budget")
    original = battle_identity(parent)
    before = program(parent["program"])
    for attempt in range(1, max_attempts + 1):
        child = _entry(parent, mutate(before or [], rng))
        key = battle_identity(child)
        if key == original or key in seen:
            continue
        child.update(op="player", slot=None, program_before=deepcopy(before), attempts=attempt)
        seen.add(key)
        return child
    raise NoPlayerEditError("No unseen player edit within the proposal budget")
