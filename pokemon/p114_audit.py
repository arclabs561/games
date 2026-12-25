"""Verify completed P114 sources and report an offline surrogate-ranking diagnostic."""

import argparse
import json
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic
from pokemon.p55 import digest
from pokemon.p114 import markdown, report


def verify_sources(manifest, root=HERE):
    changed = [f for f, expected in manifest["files"].items() if digest(root / f) != expected]
    if changed:
        raise ValueError(f"P114 captured sources changed: {changed}")
    return dict(captured_files=len(manifest["files"]), all_match=True)


def diagnostic(pools, rows):
    by_group = {p["group"]: p for p in pools}
    result = {}
    for arm in ("uniform", "relaxed"):
        ranks, included, utility = [], [], []
        for row in rows:
            pool = by_group[row["group"]]
            ranking = pool["direct_ranking"]
            picks = row["arms"][arm]["picks"]
            ranks.extend(ranking.index(i) + 1 for i in picks)
            included.append(ranking[0] in picks)
            utility.extend(pool["utilities"][i] for i in picks)
        result[arm] = dict(
            mean_proposed_rank=float(np.mean(ranks)),
            direct_max_included=sum(included),
            draws=len(included),
            mean_predicted_utility=float(np.mean(utility)),
        )
    return dict(
        arms=result,
        direct_top_four_mean_predicted_utility=float(
            np.mean([p["utilities"][i] for p in pools for i in p["direct_ranking"][:4]])
        ),
        caveat="Offline surrogate ranks only; direct ranking received no extra simulator evaluation.",
    )


def audit(run):
    raw = json.loads((run / "raw.json").read_bytes())
    verification = verify_sources(raw)
    pools = json.loads((run / "options.json").read_bytes())
    result = report(raw)
    result["source_verification"] = verification
    result["offline_ranking"] = diagnostic(pools, raw["rows"])
    atomic(
        run / "audit.json",
        dict(source_verification=verification, offline_ranking=result["offline_ranking"]),
    )
    atomic(HERE / "results/p114.json", result)
    rows = result["offline_ranking"]["arms"]
    text = markdown(result)
    text += f"""\nOffline diagnostic: the four proposed options had mean surrogate rank
{rows["uniform"]["mean_proposed_rank"]:.2f} under uniform sampling and
{rows["relaxed"]["mean_proposed_rank"]:.2f} under relaxation (rank 1 is best of 24).
The direct surrogate maximum appeared in {rows["uniform"]["direct_max_included"]}/60
uniform batches and {rows["relaxed"]["direct_max_included"]}/60 relaxed batches.
Direct ranking received no additional simulator evaluation. All
{verification["captured_files"]} captured runtime files matched their pre-run hashes
at this post-run audit. Rebuild this audit with `python -m pokemon.p114_audit --run
<run-directory>`; it runs no battles.\n"""
    (HERE / "results/p114.md").write_text(text)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    audit(args.run)
