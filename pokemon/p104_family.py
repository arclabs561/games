"""Join published P104 mate choices to the exact battle sets from the frozen generation."""

import argparse
import json
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p55 import digest
from pokemon.p69_analysis import verify_team
from pokemon.p76_analysis import contributions
from pokemon.p104_audit import audit
from pokemon.scale_audit import verify


def paired_runs(study, seed):
    """Recompute one-stage intervals for independent pairs of searches."""
    records = study["rows"]
    arms = ("baseline", "dual") if seed == 103 else ("shuffled", "inherited")
    diffs = []
    for i in range(1, study["runs"] + 1):
        pair = [r for r in records if r["run"] == i]
        verify(tuple(r["arm"] for r in pair) == arms, "Unpaired search")
        a, b = (np.asarray(r["streaks"]) for r in pair)
        verify(a.shape == b.shape == (study["tests"],), "Attempt count")
        diffs.append(float(np.mean(b - a)))
    verify(diffs == study["primary"]["runs"], "Published contrast differs")
    draws = np.random.default_rng(seed).choice(diffs, size=(10000, len(diffs)))
    return np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()


def families(folder):
    def read(path):
        return json.loads(path.read_bytes())

    verify(read(folder / "status.json")["stage"] == "complete", "Incomplete P104 archive")
    frozen = read(folder / "frozen.json")
    published = read(HERE / "results/p104.json")
    verify(read(folder / "manifest.json")["revision"] == published["revision"], "Different trial")
    counts = audit(frozen)
    rows = []
    for r, ref in zip(frozen, published["rows"], strict=True):
        verify(
            r["choices"] == ref["choices"] and r["index"] == ref["run"] and r["arm"] == ref["arm"],
            "Changed choices",
        )
        verify(r["preference_rounds"] == ref["preference_rounds"], "Changed traits")
        builds = r["candidates"]
        entries = []
        for b in builds:
            verify_team(b["team"], b["stats"])
            entries.append(
                dict(
                    team=b["team"],
                    stats=b["stats"],
                    parents=b["parents"],
                    edit=b["op"],
                    local=b.get("copied_first", False),
                    sources=contributions(b, builds),
                )
            )
        rows.append(
            dict(
                arm=r["arm"],
                run=r["index"],
                entries=entries,
                scores=[s["scores"] for s in r["rounds"]],
            )
        )
    intervals = {str(i): paired_runs(read(HERE / f"results/p{i}.json"), i) for i in [103, 104]}
    return dict(
        archive=digest(folder / "frozen.json"), counts=counts, rows=rows, intervals=intervals
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    data = families(cli.parse_args().folder)
    atomic(HERE / "results/p104-family.json", data)
    print(data["counts"])
