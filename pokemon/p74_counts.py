"""Count sampled identities at each level, pooling repeated records within each arm."""

import json
from collections import defaultdict

from pokemon.p69_analysis import identifier, identity


def summarize(rows):
    """Return per-arm counts across seeds, with move order excluded from build identity.

    Null denotes the fixed baseline player. Program list order is significant.
    Counts describe supplied candidates and imply no coverage of unseen possibilities.
    """
    grouped = defaultdict(list)
    seeds = defaultdict(set)
    for row in rows:
        grouped[row["arm"]].extend(row["candidates"])
        seeds[row["arm"]].add(row["seed"])
    result = {}
    for arm, candidates in sorted(grouped.items()):
        unordered, ordered, teams, members, programs, pairs = (set() for _ in range(6))
        species = defaultdict(set)
        lineups = defaultdict(set)
        for candidate in candidates:
            team = candidate["team"]
            if len(team) != 3:
                raise ValueError("Expected three Pokémon")
            names = tuple(identifier(m["species"]) for m in team)
            key = identity(team)
            program = json.dumps(
                candidate["program"], sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            unordered.add(tuple(sorted(names)))
            ordered.add(names)
            teams.add(key)
            members.update(key)
            programs.add(program)
            pairs.add((key, program))
            lineups[names].add(key)
            for name, member in zip(names, key, strict=True):
                species[name].add(member)
        result[arm] = dict(
            candidate_occurrences=len(candidates),
            seeds=len(seeds[arm]),
            unordered_species_trios=len(unordered),
            ordered_species_trios=len(ordered),
            team_builds=len(teams),
            pokemon_builds=len(members),
            player_genomes=len(programs),
            team_player_pairs=len(pairs),
            builds_by_species={name: len(values) for name, values in sorted(species.items())},
            builds_by_ordered_lineup=[
                dict(species=list(names), builds=len(values))
                for names, values in sorted(lineups.items())
            ],
        )
    return result
