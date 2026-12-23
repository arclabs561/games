"""Conservative joint Emerald inheritance witnesses (pret src/daycare.c).

A witness proves move compatibility, not cartridge availability. Level, machine
and tutor moves may be taught after hatching. Breeding transmits one father's
joint move set; unrelated single-move donors are never merged. Evolution-only
acquisition, baby/incense offspring, split offspring and event/trade provenance
are deliberately unresolved. No witness therefore means unknown, not impossible.
"""


def _groups(row):
    return set(row.get("egg_groups", ())) - {"NONE", "DITTO", "NO_EGGS_DISCOVERED"}


def _male(row):
    gender = row.get("gender", "")
    return gender == "MON_MALE" or gender.startswith("PERCENT_FEMALE(")


def _female(row):
    gender = row.get("gender", "")
    return gender == "MON_FEMALE" or gender.startswith("PERCENT_FEMALE(")


def donors(sources, species, moves):
    """Return joint donor witnesses and explicit unresolved feasibility.

    Inputs use uppercase pret identifiers without MOVE_/SPECIES_ prefixes.
    At most four distinct requested moves can coexist. Shared level-up moves
    require the mother to know them too; this is reported as a condition rather
    than silently treated as father-only inheritance. Smeargle witnesses require
    arranging legal Sketch encounters, and exclude Sketch and Struggle.
    """
    requested = sorted(set(moves))
    result = {
        "species": species,
        "moves": requested,
        "status": "unknown",
        "donors": [],
        "limits": [
            "Compatibility only; acquisition, trades, tutor cost and availability unchecked.",
            "No evolution move retention, baby/incense or split-offspring breeding proof.",
            "Mother must know shared level-up moves; remove unwanted inherited moves.",
            "No witness is unknown, not proof of an illegal combination.",
        ],
    }
    if len(requested) > 4:
        result["status"] = "impossible"
        result["reason"] = "More than four distinct moves cannot coexist."
        return result
    if not requested or species not in sources:
        return result
    target = sources[species]
    egg = set(target.get("eggs", ()))
    machines = set(target.get("machines", ()))
    levels = {move for _, move in target.get("levels", ())}
    if not set(requested) <= egg | machines | levels:
        result["reason"] = "Requested moves include moves outside the offspring inheritance lists."
        return result
    predecessors = {entry[2] for row in sources.values() for entry in row.get("evolves", ())}
    # These species need offspring rules beyond the ordinary mother's species.
    special = {"NIDORAN_F", "NIDORAN_M", "ILLUMISE", "VOLBEAT", "MARILL", "WOBBUFFET"}
    if species in predecessors or species in special or not _groups(target) or not _female(target):
        result["reason"] = "Offspring or mother compatibility requires an unmodeled breeding rule."
        return result
    wanted = set(requested)
    known = {}
    for name, row in sources.items():
        taught = {move for _, move in row.get("levels", ())}
        taught.update(row.get("machines", ()))
        taught.update(row.get("tutors", ()))
        subset = frozenset(wanted & taught)
        known[name] = {subset: {"method": "learn", "species": name, "moves": sorted(subset)}}
        if name == "SMEARGLE" and not wanted & {"SKETCH", "STRUGGLE"}:
            known[name][frozenset(wanted)] = {
                "method": "sketch",
                "species": name,
                "moves": requested,
                "condition": "Arrange legal Sketch encounters for every requested move.",
            }
    changed = True
    while changed:
        changed = False
        for child, row in sources.items():
            if child in predecessors or child in special or not _female(row) or not _groups(row):
                continue
            inheritable = set(row.get("eggs", ())) | set(row.get("machines", ()))
            taught = (
                {move for _, move in row.get("levels", ())}
                | set(row.get("machines", ()))
                | set(row.get("tutors", ()))
            )
            for father, dad in sources.items():
                if not _male(dad) or not (_groups(row) & _groups(dad)):
                    continue
                for held, witness in list(known[father].items()):
                    acquired = frozenset((set(held) & inheritable) | (wanted & taught))
                    if acquired not in known[child]:
                        known[child][acquired] = {
                            "method": "breed_then_train",
                            "species": child,
                            "father": witness,
                            "moves": sorted(acquired),
                        }
                        changed = True
    for father, row in sources.items():
        witness = known[father].get(frozenset(wanted))
        if witness and _male(row) and _groups(target) & _groups(row):
            result["donors"].append(
                {
                    "species": father,
                    "witness": witness,
                    "mother_must_know": sorted(wanted - egg - machines),
                }
            )
    if result["donors"]:
        result["status"] = "conditional"
    return result
