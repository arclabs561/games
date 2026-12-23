"""Paired full-information opening intervention with fixed revised continuation."""

import argparse
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.p46 import trio
from pokemon.teams_showdown import seed


def summarize(rows):
    if len(rows) != 256 or len({(r["panel"], r["index"]) for r in rows}) != 256:
        raise ValueError("Expected 256 unique matches")
    differences = np.array([r["oracle"]["win"] - r["baseline"]["win"] for r in rows])
    rng = np.random.default_rng(59)
    draws = np.zeros(10000)
    for panel in range(8):
        d = np.array([differences[i] for i, r in enumerate(rows) if r["panel"] == panel])
        if len(d) != 32:
            raise ValueError("Incomplete panel")
        draws += d[rng.integers(32, size=(10000, 32))].sum(axis=1) / 256
    depths = {str(k): sum(r["search"]["completedDepth"] == k for r in rows) for k in range(3)}
    return dict(
        baseline_wins=sum(r["baseline"]["win"] for r in rows),
        oracle_wins=sum(r["oracle"]["win"] for r in rows),
        gain=float(differences.mean()),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        helped=int((differences > 0).sum()),
        hurt=int((differences < 0).sum()),
        unchanged=int((differences == 0).sum()),
        changed_openings=sum(r["search"]["choice"] != r["baseline_choice"] for r in rows),
        nodes=sum(r["search"]["nodes"] for r in rows),
        depth_counts=depths,
        caps=sum(r[arm]["cap"] for r in rows for arm in ["baseline", "oracle"]),
        mde=float(2.8 * differences.std(ddof=1) / 16),
    )


def render(result):
    s = result["summary"]
    lo, hi = s["interval"]
    return f"""# Full-information opening lookahead with a fixed continuation

The revised damage-based player won {s["baseline_wins"]} of 256 fresh matchups.
Replacing only its first decision with budgeted full-information search won
{s["oracle_wins"]}. The paired change was {100 * s["gain"]:+.2f} percentage points
(95% interval {100 * lo:+.2f} to {100 * hi:+.2f}, conditional on eight sampled pools).

Search changed {s["changed_openings"]} openings, helped {s["helped"]} matchups,
harmed {s["hurt"]}, and left {s["unchanged"]} win outcomes unchanged. Completed
depths were {s["depth_counts"]}; search used {s["nodes"]:,} transitions.
There were {s["caps"]} capped games across 512 completed simulations.
Elapsed time was {result["seconds"]:.1f} seconds. Observed detectable change
was {100 * s["mde"]:.2f} percentage points; small effects remain unresolved.

Both arms used identical trios, initial battle randomness and opponent policy.
Only player one's opening changed. Later choices used the same revised player.
Search saw hidden sets, sampled independent future randomness, and maximized a
worst-case survivor/HP heuristic. Its worst-case opponent differs from the
fixed player actually faced. This is neither a player ceiling nor a complete
search-controlled battle. No seat swaps were evaluated.

The 256 matches used eight fresh pools of imperfect-IV level-100 Gen III sets.
Generation ran separately from simulation. These are hypothetical legal trios,
not acquisition-certified specimens or an authentic Tower progression. No
training occurred. Results do not establish a generally stronger player.

Plan: experiments/plans/P59.md. Runner: pokemon/p59.py. Complete sets, seeds,
paired outcomes and opening matrices: pokemon/results/p59.json.
"""


def run(deps, out):
    started = time.monotonic()
    deadline = started + 240
    out.mkdir()
    _, sim, compiled = verified_inputs(deps)
    source = dict(revision=revision(HERE), compiled=compiled)
    atomic(out / "manifest.json", source)

    def invoke(script, request):
        if (out / "STOP").exists():
            raise TimeoutError("STOP")
        return json.loads(
            subprocess.check_output(
                ["node", str(HERE / script), str(sim)],
                input=json.dumps(request) + "\n",
                text=True,
                timeout=max(0.01, deadline - time.monotonic()),
            )
        )

    def panel(k):
        pool = invoke("p46.js", dict(pool=True, gen=3, seed=59000 + k, phase=1))
        rng = random.Random(f"P59-panel-{k}")
        jobs = [
            dict(
                gen=3,
                team=[pool[j] for j in trio(rng, pool)],
                rival=[pool[j] for j in trio(rng, pool)],
                seed=seed(f"P59-battle-{k}-{i}"),
                searchSeed=f"P59-search-{k}-{i}",
            )
            for i in range(32)
        ]
        records = invoke("p59_worker.js", dict(games=jobs))
        if len(records) != 32:
            raise ValueError("Incomplete worker output")
        rows = [
            dict(panel=k, index=i, **job, **record)
            for i, (job, record) in enumerate(zip(jobs, records, strict=True))
        ]
        atomic(out / f"panel-{k}.json", rows)
        return rows

    try:
        with ThreadPoolExecutor(4) as executor:
            rows = [r for group in executor.map(panel, range(8)) for r in group]
        result = dict(
            study=59,
            status="completed",
            source=source,
            matches=256,
            games=512,
            config=dict(nodes=512, depth=2, samples=2, workers=4, cost=0),
            summary=summarize(rows),
            rows=rows,
            seconds=time.monotonic() - started,
        )
        atomic(out / "results.json", result)
        atomic(HERE / "results/p59.json", result)
        (HERE / "results/p59.md").write_text(render(result))
        return result
    except BaseException as exc:
        atomic(out / "failure.json", dict(source=source, error=type(exc).__name__, detail=str(exc)))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.deps, args.out)
