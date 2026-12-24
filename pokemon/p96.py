"""P96. Does a trained critic help the look-ahead player? See experiments/plans/P96.md."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon import tournament
from pokemon.frontier_setup import verified_inputs
from pokemon.p94 import holm, paired, plain
from pokemon.tournament_run import Worker, entry, request

HERE = Path(__file__).parent
TEAMS = ("emerald-iridescence", "emerald-core", "emerald-found")
SAMPLES = {"critic": 8, "search": 8, "short": 8, "search-12": 12}
CLIMBS, LIMIT = 16, 300


def jobs():
    """Climb by climb, so stopping early leaves whole climbs."""
    for r in range(CLIMBS):
        for t in TEAMS:
            for p in SAMPLES:
                yield r, t, p, "estimate"
        for p in ("critic", "search"):
            yield r, "emerald-core", p, "gen3"


def play(deps, out, workers):
    spec = tournament.load("emerald-climb")
    done = {tuple(x["job"]) for x in map(json.loads, out.open())} if out.exists() else set()
    todo = [j for j in jobs() if j not in done][::-1]
    pool = [Worker(deps) for _ in range(workers)]

    def drive(worker):
        while todo:
            try:
                r, t, p, foe = todo.pop()
            except IndexError:
                return
            q = request(spec, None, f"p95-final-{r}", LIMIT)
            q |= dict(choices="entrant", rivalPlayer=foe)
            rows = worker.ask(
                job="run",
                team=entry(t, spec),
                player=p.split("-")[0],
                samples=SAMPLES[p],
                **q,
            )
            row = dict(
                job=[r, t, p, foe],
                wins=tournament.streak(rows),
                turns=sum(b["turns"] for b in rows),
                capped=rows[-1]["capped"],
            )
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")

    try:
        with ThreadPoolExecutor(workers) as threads:
            list(threads.map(drive, pool))
    finally:
        for worker in pool:
            worker.close()


def analyze(rows):
    wins = {tuple(x["job"]): x["wins"] for x in rows}
    whole = [r for r in range(CLIMBS) if all(j in wins for j in jobs() if j[0] == r)]

    def gap(a, b, teams, foe):
        return paired(
            [np.mean([wins[r, t, a, foe] - wins[r, t, b, foe] for t in teams]) for r in whole]
        )

    tests = {
        "critic - search": gap("critic", "search", TEAMS, "estimate"),
        "critic - short": gap("critic", "short", TEAMS, "estimate"),
        "critic - search-12": gap("critic", "search-12", TEAMS, "estimate"),
        "critic - search against gen3": gap("critic", "search", TEAMS[1:2], "gen3"),
    }
    rest = list(tests)[1:]
    for k, p in zip(rest, holm([tests[k]["p"] for k in rest]), strict=True):
        tests[k]["holm"] = p
    entries = {k[1:] for k in wins}
    means = {" ".join(k): float(np.mean([wins[r, *k] for r in whole])) for k in sorted(entries)}
    by_team = {t: gap("critic", "search", [t], "estimate") for t in TEAMS}
    return dict(climbs=len(whole), means=means, tests=tests, by_team=by_team)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    deps = args.deps.expanduser().resolve()
    _, _, engine = verified_inputs(deps)
    play(deps, args.out, args.workers)
    rows = [json.loads(x) for x in args.out.open()]
    result = plain(dict(engine=engine, analysis=analyze(rows), rows=rows))
    (HERE / "results/p96.json").write_text(json.dumps(result) + "\n")
    print(json.dumps(result["analysis"], indent=1))
