"""Count race scheduler loads and representative serialized request duplication."""

import gzip
import json
from pathlib import Path

import pytest

from pokemon.race_schedule import assignments


def old_assignments(teams, opponents, workers):
    jobs = [[] for _ in range(workers)]
    chunk = max(1, min(64, (teams * opponents + workers - 1) // workers))
    offset = 0
    for team in range(teams):
        for start in range(0, opponents, chunk):
            jobs[offset % workers].append((team, list(range(start, min(start + chunk, opponents)))))
            offset += 1
    return jobs


def requests(jobs, games, custom):
    return [
        {
            "games": games,
            "race": [
                {"custom": custom, "policy": "damage", "indices": indices} for _, indices in entries
            ],
        }
        for entries in jobs
        if entries
    ]


def byte_counts(messages):
    raw = [json.dumps(m, separators=(",", ":")).encode() for m in messages]
    return sum(map(len, raw)), sum(len(gzip.compress(blob, mtime=0)) for blob in raw)


@pytest.mark.parametrize(
    "teams,opponents,old_max,new_max",
    [
        (64, 15, 90, 80),
        (32, 31, 93, 83),
        (16, 62, 124, 83),
        (8, 125, 128, 84),
        (1, 4900, 448, 409),
    ],
)
def test_round_loads_and_wire_counts(teams, opponents, old_max, new_max):
    # Committed experiment sets supply realistic JSON fields, without new battles.
    source = Path(__file__).resolve().parents[1] / "pokemon/results/dome.json"
    data = json.loads(source.read_text())
    names = sorted(data["sets"])[:3]
    custom = [data["sets"][name] for name in names]
    games = [{"foe": names, "flip": i % 2, "seed": f"representative-{i}"} for i in range(opponents)]
    old = old_assignments(teams, opponents, 12)
    new = assignments(teams, opponents, 12)

    def loads(jobs):
        return [sum(len(indices) for _, indices in row) for row in jobs]

    assert max(loads(old)) == old_max
    assert max(loads(new)) == new_max
    assert sum(loads(old)) == sum(loads(new)) == teams * opponents
    before, after = requests(old, games, custom), requests(new, games, custom)
    # Scheduling alone still sends the full opponent panel to every worker.
    assert sum(len(m["games"]) for m in before) == 12 * opponents
    assert sum(len(m["games"]) for m in after) == 12 * opponents
    assert (
        len({(team, i) for row in new for team, indices in row for i in indices})
        == teams * opponents
    )
    raw_old, gzip_old = byte_counts(before)
    raw_new, gzip_new = byte_counts(after)
    assert raw_old > gzip_old > 0 and raw_new > gzip_new > 0
    if teams == 1:
        assert raw_new < raw_old  # 12 materialized set copies replace 77.
    print(
        json.dumps(
            {
                "teams": teams,
                "opponents": opponents,
                "old_load": loads(old),
                "new_load": loads(new),
                "old_fragments": sum(map(len, old)),
                "new_fragments": sum(map(len, new)),
                "json_bytes": [raw_old, raw_new],
                "gzip_bytes": [gzip_old, gzip_new],
                "panel_copies": 12,
            }
        )
    )


@pytest.mark.parametrize("workers", [1, 2, 7, 12, 24])
def test_full_race_critical_load(workers):
    old_total = new_total = 0
    for teams, opponents in [(64, 15), (32, 31), (16, 62), (8, 125)]:
        old = old_assignments(teams, opponents, workers)
        new = assignments(teams, opponents, workers)

        def maximum(jobs):
            return max(sum(len(indices) for _, indices in row) for row in jobs)

        old_total += maximum(old)
        new_total += maximum(new)
    assert new_total <= old_total
    if workers == 12:
        assert (old_total, new_total) == (435, 330)
