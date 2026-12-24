"""Prepare every species in the recorded solo-save catalog at level 50."""

from copy import deepcopy

from pokemon.emerald_builds import options
from pokemon.overnight import Box
from pokemon.scale_audit import verify

# These repeatable level-up sets consume no shared TMs or held items.
ANCHORS = {"Magikarp": ["Splash", "Tackle"], "Ditto": ["Transform"], "Wurmple": ["Tackle"]}


def prepare(sampler, root):
    """Return normalized presets after checking each with two resource-free partners."""
    box = Box(root)
    verify(len(box.names) == 209, "Unexpected solo catalog")
    source = {}
    for name in box.names:
        base = box.info[name]["base"]
        mon = box.materialize((name, int(base["spa"] > base["atk"]), "", ""))[0]
        if name in ("Salamence", "Metagross"):
            mon["moves"] = options(root, name)[0]["moves"]
        source[name] = mon
    partners = {n: dict(deepcopy(source[n]), moves=moves, item="") for n, moves in ANCHORS.items()}
    result = {}
    for name, mon in source.items():
        team = [deepcopy(mon), *(deepcopy(v) for n, v in partners.items() if n != name)][:3]
        try:
            result[name] = sampler.preset(team)["team"][0]
        except (ValueError, AssertionError) as error:
            raise ValueError(f"Invalid solo preset {name}: {error}") from error
    verify(set(result) == set(box.names), "Missing solo species")
    return result
