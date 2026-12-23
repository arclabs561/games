"""Paired full-information opening intervention with fixed revised continuation."""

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
from pokemon.teams_showdown import seed


def summarize(rows):
    from pokemon.p59 import summarize as paired_summary

    result = paired_summary(rows)
    if any(
        r["search"]["completedDepth"] != 2 or r["shallow_search"]["completedDepth"] != 1
        for r in rows
    ):
        raise ValueError("Both depth comparisons must complete")
    result["nodes"] += sum(r["shallow_search"]["nodes"] for r in rows)
    return result


def render(result):
    s = result["summary"]
    lo, hi = s["interval"]
    return f"""# One versus two completed search layers

Depth-one opening search won {s["baseline_wins"]} of 256 fresh matchups.
Replacing its selected opening with completed depth-two search won
{s["oracle_wins"]}. The paired change was {100 * s["gain"]:+.2f} percentage points
(95% interval {100 * lo:+.2f} to {100 * hi:+.2f}, conditional on eight sampled pools).

Search changed {s["changed_openings"]} openings, helped {s["helped"]} matchups,
harmed {s["hurt"]}, and left {s["unchanged"]} win outcomes unchanged. Completed
depths were {s["depth_counts"]}; search used {s["nodes"]:,} transitions.
There were {s["caps"]} capped games across 512 completed simulations.
Elapsed time was {result["seconds"]:.1f} seconds. Observed detectable change
was {100 * s["mde"]:.2f} percentage points; small effects remain unresolved.

Both arms used identical trios, initial battle randomness and opponent policy.
Only player one's opening changed between the two search depths. Later choices used the same revised player.
Search saw hidden sets, sampled independent future randomness, and maximized a
worst-case survivor/HP heuristic. Its worst-case opponent differs from the
fixed player actually faced. This is neither a player ceiling nor a complete
search-controlled battle. No seat swaps were evaluated.

The 256 matches used eight fresh pools of imperfect-IV level-100 Gen III sets.
Generation ran separately from simulation. These are hypothetical legal trios,
not acquisition-certified specimens or an authentic Tower progression. No
training occurred. Results do not establish a generally stronger player.

Plan: experiments/plans/P63.md. Runner: pokemon/p63.py. Complete sets, seeds,
paired outcomes and opening matrices: pokemon/results/p63.json.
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
        pool = invoke("p46.js", dict(pool=True, gen=3, seed=63000 + k, phase=1))
        rng = random.Random(f"P63-panel-{k}")
        jobs = [
            dict(
                gen=3,
                team=[pool[j] for j in trio(rng, pool)],
                rival=[pool[j] for j in trio(rng, pool)],
                seed=seed(f"P63-battle-{k}-{i}"),
                searchSeed=f"P63-search-{k}-{i}",
            )
            for i in range(32)
        ]
        records = invoke("p63_worker.js", dict(games=jobs))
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
            study=63,
            status="completed",
            source=source,
            matches=256,
            games=512,
            config=dict(
                nodes=2048,
                depth=2,
                samples=1,
                workers=4,
                cost=0,
                arm_labels=dict(baseline="Depth one", oracle="Depth two"),
            ),
            summary=summarize(rows),
            rows=rows,
            seconds=time.monotonic() - started,
        )
        atomic(out / "results.json", result)
        atomic(HERE / "results/p63.json", result)
        (HERE / "results/p63.md").write_text(render(result))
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
