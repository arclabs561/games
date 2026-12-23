"""Matched per-member sensitivity around the twenty P46 finalists."""

import argparse
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.p46 import trio
from pokemon.teams_showdown import seed as battle_seed


def rank(wins, others):
    return 1 + sum(w > wins for w in others)


def summarize(rows):
    for r in rows:
        others = [
            x["base_wins"]
            for x in rows
            if x["generation"] == r["generation"] and x["seed"] != r["seed"]
        ]
        r["base_rank"] = rank(r["base_wins"], others)
        for v in r["variants"]:
            v.update(
                delta=v["wins"] - r["base_wins"],
                rank=rank(v["wins"], others),
                base_rank=r["base_rank"],
            )
        r["summary"] = []
        for slot in range(3):
            for kind in ("ivs", "move", "species"):
                a = [v for v in r["variants"] if v["slot"] == slot and v["kind"] == kind]
                r["summary"].append(
                    dict(
                        slot=slot,
                        kind=kind,
                        n=len(a),
                        minimum=min((v["delta"] for v in a), default=None),
                        maximum=max((v["delta"] for v in a), default=None),
                        within_two=sum(abs(v["delta"]) <= 2 for v in a),
                        rank_changes=sum(v["rank"] != r["base_rank"] for v in a),
                    )
                )
    return rows


def run(deps, out):
    out.mkdir()
    _, sim, compiled = verified_inputs(deps)
    deadline = time.monotonic() + 1200
    source = dict(revision=revision(HERE), compiled=compiled)
    atomic(out / "manifest.json", source)
    prior = json.loads((HERE / "results/p46.json").read_bytes())["rows"]

    def ask(q):
        if (out / "STOP").exists() or time.monotonic() >= deadline:
            raise TimeoutError("Stopped")
        return json.loads(
            subprocess.check_output(
                ["node", str(HERE / "p51.js"), str(sim)],
                input=json.dumps(q) + "\n",
                text=True,
                timeout=max(0.1, deadline - time.monotonic()),
            )
        )

    prepared = []
    for gen in range(1, 5):
        teams = [r["teams"]["evolved"] for r in prior if r["generation"] == gen]
        prepared.append(ask(dict(prepare=True, gen=gen, teams=teams)))
    atomic(out / "frozen.json", prepared)
    jobs: list[tuple[dict, dict, list]] = []
    for gen, data in enumerate(prepared, 1):
        opponents = [trio(random.Random(f"P51-{gen}-{i}"), data["pool"]) for i in range(32)]
        for r in data["rows"]:
            for v in [dict(team=r["team"], base=True), *r["variants"]]:
                jobs.append(
                    (
                        r,
                        v,
                        [
                            dict(
                                gen=gen,
                                team=v["team"],
                                rival=[data["pool"][k] for k in o],
                                seed=battle_seed(f"P51-{gen}-{i}"),
                            )
                            for i, o in enumerate(opponents)
                        ],
                    )
                )
    if len(jobs) * 32 > 90000:
        raise ValueError("Budget")

    def play(job):
        r, v, games = job
        result = ask(dict(games=games))
        if len(result) != 32:
            raise ValueError("Incomplete games")
        v["outcomes"] = result
        v["wins"] = sum(x["win"] for x in result)
        if v.get("base"):
            r["base_wins"] = v["wins"]
            r["base_outcomes"] = result
        return v

    with ThreadPoolExecutor(6) as workers:
        list(workers.map(play, jobs))
    rows = summarize([r for d in prepared for r in d["rows"]])
    report = dict(
        **source,
        rows=rows,
        games=len(jobs) * 32,
        caps=sum(x["cap"] for _, v, _ in jobs for x in v["outcomes"]),
    )
    atomic(out / "results.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deps", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.deps, a.out)
