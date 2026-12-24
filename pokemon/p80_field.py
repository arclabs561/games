"""Prepare fixed specimens whose moves share no finite teaching resources."""

from copy import deepcopy
from itertools import combinations

from pokemon.overnight import Box
from pokemon.p71_builds import Refinement, friendship
from pokemon.p75 import ITEMS
from pokemon.p76_pool import ANCHORS, prepare
from pokemon.scale_audit import verify


def repeatable(options):
    """Retain routes that cannot consume a single-use TM or tutor."""
    return {
        name: [
            route
            for route in routes
            if route is None or route["resource"] is None or route["resource"]["repeatable"]
        ]
        for name, routes in options.items()
    }


def prepare_field(root, validator, *, changes=None):
    """Return 209 specimens with empty items, checking joint move compatibility.

    The optional changes list receives original and replacement moves.
    Existing move-source assumptions, including egg donors, still apply.
    """
    sampler = Refinement(root, validator, Box(root).names)
    original = prepare(sampler, root)
    for name, options in sampler.pool.options.items():
        sampler.pool.options[name] = {m: r for m, r in repeatable(options).items() if r}
    sampler.pool._cached_valid.cache_clear()
    anchors = {
        n: dict(deepcopy(original[n]), moves=list(moves), item="") for n, moves in ANCHORS.items()
    }
    result = {}
    for name, initial in original.items():
        partners = [deepcopy(m) for n, m in anchors.items() if n != name][:2]

        def accepted(moves, initial=initial, partners=partners):
            candidate = dict(deepcopy(initial), moves=list(moves), happiness=friendship(moves))
            return all(sampler.accepted([dict(candidate, item=item), *partners]) for item in ITEMS)

        choices = [m for m in initial["moves"] if m in sampler.pool.options[name]]
        selected = None
        for size in range(len(choices), 0, -1):
            selected = next((list(c) for c in combinations(choices, size) if accepted(c)), None)
            if selected:
                break
        if not selected:
            selected = next(
                ([m] for m in sorted(sampler.pool.options[name]) if accepted([m])), None
            )
        verify(bool(selected), f"No repeatable legal moves for {name}")
        result[name] = dict(
            deepcopy(initial), moves=selected, happiness=friendship(selected), item=""
        )
        if changes is not None and selected != initial["moves"]:
            changes.append(dict(species=name, before=initial["moves"], after=selected))
    verify(len(result) == 209, "Solo catalog size")
    return result
