"""Exercise corruption boundaries in the independent P101 archive reader."""

import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from pokemon.p101_audit import Ledger, audit, hashed, nominees, outcomes, replay_round
from pokemon.p101_selection import race


def result(winner="p1", *, capped=False, turns=2, fallbacks=None):
    return dict(winner=winner, capped=capped, turns=turns, fallbacks=fallbacks or [0, 0])


def test_failed_match_stops_exactly_and_caps_are_failures():
    assert outcomes([result(), result("p2")], 70) == 1
    assert outcomes([result(capped=True, turns=1001)], 70) == 0
    assert outcomes([result("p1")], 1) == 1
    with pytest.raises(ValueError, match="after failure"):
        outcomes([result("p2"), result()], 70)
    with pytest.raises(ValueError, match="winning attempt"):
        outcomes([result()], 70)
    with pytest.raises(ValueError, match="turn cap"):
        outcomes([result(turns=1001)], 70)
    with pytest.raises(ValueError, match="Incomplete"):
        outcomes([], 70)


def test_ledger_matches_exact_input_counts_once_and_detects_corruption(tmp_path):
    code, team, panel = "code", [{"species": "Metagross"}], [{"seed": "fixture"}] * 70
    records = [result(fallbacks=[1, 0]), result("p2")]
    key = hashed([code, team, panel, "search"])
    path = tmp_path / (key + ".json")
    record = dict(job=key, records=records, sha256=hashed(records))
    path.write_text(json.dumps(record))
    ledger = Ledger(tmp_path, code)
    assert ledger.read(team, panel, "search") == records
    assert ledger.read(team, panel, "search") == records
    assert ledger.requested == 2 and len(ledger.jobs) == 1
    assert ledger.totals == dict(games=2, caps=0, fallbacks=1)
    record["records"][0]["winner"] = "p2"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="digest"):
        Ledger(tmp_path, code).read(team, panel, "search")
    record["sha256"] = hashed(record["records"])
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="after failure"):
        Ledger(tmp_path, code).read(team, panel, "search")
    with pytest.raises(FileNotFoundError):
        Ledger(tmp_path, code).read(team, panel, "p70")


def test_replayed_record_must_agree_even_when_both_digests_are_valid(tmp_path):
    team, panel = ["a"], ["battle"]
    for code, records in [("before", [result()]), ("after", [result("p2")])]:
        key = hashed([code, team, panel, "search"])
        (tmp_path / (key + ".json")).write_text(
            json.dumps(dict(job=key, records=records, sha256=hashed(records)))
        )
    before = Ledger(tmp_path, "before")
    with pytest.raises(ValueError, match="Replayed outcomes changed"):
        Ledger(tmp_path, "after", before).read(team, panel, "search")


class Scores:
    def __init__(self, values):
        self.values = values
        self.requested = 0

    def score(self, team, panels):
        self.requested += len(panels)
        return [self.values[team][i] for i in panels]


@pytest.mark.parametrize("adaptive", [False, True])
def test_reconstructs_adaptive_selection_and_equal_budget(adaptive):
    # Initial favorite loses the retest. The independent audit must recover it.
    values = {i: [16 - i, 16 - i, 0, 0, 0] for i in range(16)}
    values[3] = [13, 13, 70, 70, 70]
    ids = list(range(16))
    initial = {str(i): values[i][:2] for i in ids}
    tag = "P101-1-round-0"
    recorded = race(
        ids,
        initial,
        tag,
        adaptive,
        lambda ids, offset, count: {
            str(i): values[i][2 + offset : 2 + offset + count] for i in ids
        },
    )
    row: dict = dict(
        run=1,
        arm="refined" if adaptive else "standard",
        candidates=[dict(team=i) for i in ids],
        rounds=[recorded],
    )
    ledger = Scores(values)
    replay_round(row, 0, list(range(5)), ledger)
    assert ledger.requested == 40
    assert recorded["winner"] == 3
    corrupt = deepcopy(row)
    corrupt["rounds"][0]["winner"] = 0
    with pytest.raises(ValueError, match="round winner"):
        replay_round(corrupt, 0, list(range(5)), Scores(values))
    corrupt = deepcopy(row)
    corrupt["rounds"][0]["stages"][0]["scores"]["3"][0] -= 1
    with pytest.raises(ValueError, match="Retest"):
        replay_round(corrupt, 0, list(range(5)), Scores(values))


def test_unique_nominees_keep_winners_before_filling_by_rank_and_recency():
    rounds = [dict(winner=i, ranked=[10 + i, *range(10)]) for i in (0, 1, 2, 3)]
    assert nominees(rounds) == [0, 1, 2, 3]
    rounds = [dict(winner=0, ranked=[i, *range(16)]) for i in (1, 2, 3, 4)]
    assert nominees(rounds) == [0, 4, 3, 2]


def test_missing_archive_is_an_explicit_failure(tmp_path):
    with pytest.raises(ValueError, match="Incomplete"):
        audit(tmp_path, tmp_path)


@pytest.mark.skipif(not os.getenv("P101_ARCHIVE"), reason="Local complete P101 run")
def test_complete_local_archive():
    root = Path(os.environ["POKEEMERALD_SOURCE"])
    totals = audit(Path(os.environ["P101_ARCHIVE"]), root)
    assert totals["requested"] == 4608
    assert 0 < totals["unique"] <= totals["requested"]
    assert totals["games"] <= 315936
