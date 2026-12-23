"""Recount every P35 and P36 attempt and check preselection against frozen files."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p18 import spread
from pokemon.p20 import ladder, streak
from pokemon.p20_tower import Tower
from pokemon.p33 import load
from pokemon.p35 import choose
from pokemon.p36 import family
from pokemon.scale_audit import verify


def audit(root, folder, first, second):
    used = {r["family"] for r in load(folder)}
    tower = Tower(root, 100)
    results = []
    for study, path, starts in [(35, first, 24), (36, second, 32)]:
        d = json.loads((path / "results.json").read_bytes())
        frozen = json.loads((path / "frozen.json").read_bytes())
        rows = d["rows"]
        lengths = np.array([r["lengths"] for r in rows])
        with gzip.open(path / "test/panels.json.gz") as stream:
            verify(
                json.load(stream)
                == [ladder(tower, j, prefix=f"P{study}-test") for j in range(starts)],
                "schedule mismatch",
            )
        if study == 35:
            teams = frozen["teams"]
            verify(frozen["frozen"] == d["frozen"], "changed picks")
            for r in d["frozen"].values():
                verify(choose(np.array(r["predictions"])) == r["chosen"], "pick mismatch")
            delta = (
                lengths[d["frozen"]["both"]["chosen"]] - lengths[d["frozen"]["additive"]["chosen"]]
            )
            for t in teams:
                verify(family(t) not in used, "old trio")
                used.add(family(t))
        else:
            verify(all(d[k] == v for k, v in frozen.items()), "changed screening")
            teams = []
            for pick in d["picks"]:
                for t in pick["teams"]:
                    verify(family(t) not in used, "old trio")
                    used.add(family(t))
                for name in ("additive", "both"):
                    j = pick["chosen"][name]
                    verify(np.argmax(pick["scores"][name]) == j, "wrong choice")
                    teams.append(pick["teams"][j])
                verify(teams[-2] != teams[-1], "not a disagreement")
            delta = lengths[1::2] - lengths[::2]
        verify(teams == [r["team"] for r in rows], "roster mismatch")
        verify(all(d["primary"][k] == v for k, v in spread(delta).items()), "summary mismatch")
        seen = set()
        games = caps = 0
        for log in (path / "test").glob("worker-*.jsonl.gz"):
            with gzip.open(log) as stream:
                for line in stream:
                    i, j, played = json.loads(line)
                    verify(
                        (i, j) not in seen and lengths[i, j] == streak(played), "attempt mismatch"
                    )
                    games += len(played)
                    caps += int(played[-1]["capped"])
                    seen.add((i, j))
        verify(
            len(seen) == len(rows) * starts and games == d["games"] and caps == d["caps"],
            "incomplete",
        )
        print(study, len(seen), games, caps)
        results.append(d)
    for tag, data in zip((35, 36), results, strict=True):
        atomic(HERE / f"results/p{tag}.json", data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "first", "second"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    audit(args.root, args.folder, args.first, args.second)
