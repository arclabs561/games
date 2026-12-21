"""Select disjoint opponent banks from P10 selection records alone."""

import json
from pathlib import Path


def build(path: Path, box) -> dict:
    """Return 64 builds per split, with source seeds 1–7 and 8–10.

    Candidates scored at least 109 cumulative wins, proving participation in
    the final 233-game round. First collapse identical realized ordered builds.
    Allocate shared species triples alternately in lexical order. Greedily
    maximize newly represented species, then selection wins, with lexical ties.
    """
    banks = {"train": {}, "test": {}}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if not 1 <= row["seed"] <= 10:
            raise ValueError("Unexpected source seed")
        split = "train" if row["seed"] <= 7 else "test"
        for raw, wins in zip(row["entrants"], row["totals"], strict=True):
            if not 109 <= wins <= 233:
                continue
            team = (*map(tuple, raw[:3]), raw[3])
            if len({g[0] for g in team[:3]}) != 3:
                raise ValueError("Repeated species")
            mons = [box.materialize(g)[0] for g in team[:3]]
            key = (
                *(
                    tuple(
                        (
                            m["species"],
                            m["nature"],
                            m["ability"],
                            m["item"],
                            tuple(m["moves"]),
                            tuple(sorted(m["ivs"].items())),
                            tuple(sorted(m["evs"].items())),
                        )
                    )
                    for m in mons
                ),
                team[3],
            )
            source = (row["seed"], row["generation"], row["arm"])
            previous = banks[split].get(key)
            candidate = (team, wins, source)
            if previous is None or (-wins, source, team) < (-previous[1], previous[2], previous[0]):
                banks[split][key] = candidate
    triples = {
        split: {tuple(sorted(g[0] for g in t[:3])) for t, _, _ in values.values()}
        for split, values in banks.items()
    }
    shared = sorted(triples["train"] & triples["test"])
    ownership = {trio: ("train" if i % 2 == 0 else "test") for i, trio in enumerate(shared)}
    output = {}
    metadata = {}
    for split, bank in banks.items():
        eligible = [
            value
            for value in bank.values()
            if ownership.get(tuple(sorted(g[0] for g in value[0][:3])), split) == split
        ]
        if len(eligible) < 64:
            raise ValueError(f"Only {len(eligible)} eligible {split} builds")
        selected = []
        represented = set()
        for _ in range(64):
            choice = min(
                eligible,
                key=lambda c: (-len({g[0] for g in c[0][:3]} - represented), -c[1], c[0], c[2]),
            )
            eligible.remove(choice)
            selected.append(choice)
            represented.update(g[0] for g in choice[0][:3])
        output[split] = [t for t, _, _ in selected]
        metadata[split] = dict(
            species=sorted(represented),
            eligible_builds=len(eligible) + 64,
            selection_wins=[w for _, w, _ in selected],
            sources=[source for _, _, source in selected],
        )
    output["metadata"] = metadata
    return output
