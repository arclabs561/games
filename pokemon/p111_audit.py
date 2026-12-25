"""Independently check P111 local neighborhoods and paired acceptance records."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pokemon.team_genome import identity


def audit(rows):
    assert len(rows) == 24
    totals = Counter()
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["arm"] == "ordinary" and b["arm"] == "memetic"
        assert a["candidates"][:6] == b["candidates"][:6]
    for row in rows:
        builds = row["candidates"]
        assert len(row["rounds"]) == 4
        for generation, r in enumerate(row["rounds"]):
            assert len(r["ids"]) == len(set(r["ids"])) == 6
            assert len({identity(builds[i]["team"]) for i in r["ids"]}) == 6
            assert len(r["survivors"]) == len(set(r["survivors"])) == 3
            for duel in r["duels"]:
                p, c = duel["parent"], duel["probe"]
                delta = sum(r["scores"][str(c)]) - sum(r["scores"][str(p)])
                assert duel["difference"] == delta
                assert duel["winner"] == (c if delta > 0 else p)
                loser = p if delta > 0 else c
                assert loser not in r["survivors"]
                totals[row["arm"] + "_duels"] += 1
                totals[row["arm"] + "_improved"] += delta > 0
            if generation:
                assert r["ids"][:3] == row["rounds"][generation - 1]["survivors"]
        for c in builds[6:]:
            if c["p111_origin"] != "local":
                continue
            parent = builds[c["anchor"]]
            assert c["parents"] == [c["anchor"]]
            if c["op"] == "lead":
                assert c["team"] == [parent["team"][i] for i in c["order"]]
            else:
                assert c["op"] == "ev_threshold"
                slot = c["slot"]
                for i in range(3):
                    if i != slot:
                        assert c["team"][i] == parent["team"][i]
                    else:
                        assert {k: v for k, v in c["team"][i].items() if k != "evs"} == {
                            k: v for k, v in parent["team"][i].items() if k != "evs"
                        }
                old, new = parent["stats"][slot], c["stats"][slot]
                assert all(new[k] >= old[k] for k in old)
                assert any(new[k] > old[k] for k in old)
            totals[c["op"]] += 1
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("frozen", type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(json.loads(args.frozen.read_text())), sort_keys=True))
