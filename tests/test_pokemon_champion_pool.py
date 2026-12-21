import json

from pokemon.champion_pool import build


class Box:
    def materialize(self, gene):
        name, goal, item, move = gene
        return dict(
            species=name,
            nature="Hardy",
            ability="None",
            item=item,
            moves=[move],
            ivs={"hp": 15},
            evs={"hp": goal * 4},
        ), {}


def test_seed_separation_diversity_and_reproducibility(tmp_path):
    records = []
    for seed in (1, 8):
        teams = [
            [
                [f"S{i}", 0, "", "Tackle"],
                ["Shared", 0, "", "Tackle"],
                [f"Unique{seed}", 0, "", "Tackle"],
                "damage",
            ]
            for i in range(70)
        ]
        records.append(
            dict(seed=seed, generation=1, arm="evolution", entrants=teams, totals=[200] * 70)
        )
        # Add weaker repeated observations and unsupported early eliminations.
        records.append(
            dict(seed=seed, generation=2, arm="control", entrants=teams, totals=[108] * 70)
        )
    path = tmp_path / "races.jsonl"
    path.write_text("\n".join(map(json.dumps, records)))
    answer = build(path, Box())
    assert answer == build(path, Box())
    assert all(len(answer[k]) == 64 for k in ("train", "test"))

    def trios(k):
        return {frozenset(g[0] for g in t[:3]) for t in answer[k]}

    assert trios("train").isdisjoint(trios("test"))
    assert all(s[0] == 1 for s in answer["metadata"]["train"]["sources"])
    assert all(s[0] == 8 for s in answer["metadata"]["test"]["sources"])
    assert len(answer["metadata"]["train"]["species"]) == 66


def test_shared_triples_have_one_owner(tmp_path):
    records = []
    for seed in (1, 8):
        teams = [
            [
                [f"S{i}", 0, "", "Tackle"],
                ["Shared", 0, "", "Tackle"],
                ["Third", 0, "", "Tackle"],
                "damage",
            ]
            for i in range(140)
        ]
        records.append(
            dict(seed=seed, generation=1, arm="evolution", entrants=teams, totals=[200] * 140)
        )
    path = tmp_path / "races.jsonl"
    path.write_text("\n".join(map(json.dumps, records)))
    answer = build(path, Box())
    train = {frozenset(g[0] for g in t[:3]) for t in answer["train"]}
    test = {frozenset(g[0] for g in t[:3]) for t in answer["test"]}
    assert len(train) == len(test) == 64
    assert train.isdisjoint(test)
