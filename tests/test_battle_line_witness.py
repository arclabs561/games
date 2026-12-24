import json
from collections import Counter
from pathlib import Path
from random import Random

from battle_line.probes import check, positions
from battle_line.puzzles import double_claim
from battle_line.rules import TROOPS, best
from battle_line.sweep import first_win
from battle_line.witness import deal, prepare, recover, summarize, witness

ROOT = Path(__file__).resolve().parents[1] / "battle_line" / "results"


def test_recovery():
    rng = Random(606)
    categories = set()
    for size in (3, 4):
        for fog in (True, False):
            for n in range(size):
                for _ in range(200):
                    cards = tuple(rng.sample(TROOPS, rng.randrange(size, 45)))
                    other, pool = cards[:n], cards[n:]
                    rank = best(other, pool, size, fog)
                    categories.add(rank[0])
                    extra = recover(other, pool, size, rank)
                    assert len(set(extra)) == len(extra) == size - n and set(extra) <= set(pool)
                    assert best(other + extra, (), size, fog) == rank
    assert categories == set(range(5))


def test_deal_and_summary():
    d = json.loads((ROOT / "witness.json").read_text())
    assert len(d["rows"]) == 96 and d["start"] == 52000
    assert d["rows"][0] == deal(d["start"])
    assert summarize(d["rows"]) == d["summary"]
    assert all(r.get("remote", 0) <= r.get("original", 0) for r in d["rows"])


def test_both_flanks():
    g = double_claim()
    stats = Counter()
    m = first_win(g.view(), g.legal(), stats, prepare=prepare)
    assert m and m.card == "R3" and m == witness(g.view(), g.legal())
    assert stats["kept"] == 2


def test_all_questions():
    items = json.loads((ROOT / "probes.json").read_text())
    assert len(set(i["seed"] for i in items)) == 28
    assert sorted(Counter((len(i["other"]), i["yes"]) for i in items).values()) == [7] * 4
    for item in items:
        check(item)
        assert item in json.loads(json.dumps(list(positions(item["seed"]))))
