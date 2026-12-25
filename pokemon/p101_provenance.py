"""Recover accepted operator paths from the hash-verified P101 frozen archive."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from pokemon.p76_analysis import contributions as legacy_contributions
from pokemon.team_genome import contributions

FIELDS = (
    "parents",
    "op",
    "slot",
    "inherited",
    "second_slots",
    "order",
    "copied_first",
    "shuffled_moves",
    "proposal_attempts",
    "repair",
    "draws",
    "retries",
    "origin",
    "p101_origin",
    "fallback",
    "fresh_attempts",
    "states",
)


def report(frozen, published):
    """Require the published freeze hash and match every archived entry."""
    payload = Path(frozen).read_bytes()
    source = json.loads(Path(published).read_bytes())
    digest = hashlib.sha256(payload).hexdigest()
    if digest != source["frozen"]:
        raise ValueError("Frozen archive hash differs from published P101")
    archive = json.loads(payload)
    rows = []
    if len(archive) != len(source["rows"]):
        raise ValueError("Different row counts")
    for raw, public in zip(archive, source["rows"], strict=True):
        if (raw["run"], raw["arm"]) != (public["run"], public["arm"]):
            raise ValueError("Different row identity")
        builds = raw["candidates"]
        entries = []
        for i, (build, entry) in enumerate(zip(builds, public["entries"], strict=True)):
            if any(build[k] != entry[k] for k in ("team", "stats", "parents")):
                raise ValueError("Published candidate differs from frozen archive")
            if legacy_contributions(build, builds) != entry["sources"]:
                raise ValueError("Published ancestry differs from frozen archive")
            entries.append(
                dict(
                    entry=i,
                    provenance={k: build[k] for k in FIELDS if k in build},
                    legacy_sources=entry["sources"],
                    sources=contributions(build, builds),
                )
            )
        paths = Counter()
        for b in builds:
            if "copied_first" in b:
                paths["copy_then_edit" if b["copied_first"] else "recombine_then_" + b["op"]] += 1
        rows.append(
            dict(
                run=raw["run"],
                arm=raw["arm"],
                entries=entries,
                accepted_paths=dict(paths),
                changed_sources=sum(e["sources"] != e["legacy_sources"] for e in entries),
            )
        )
    return dict(
        schema_version=1,
        frozen_sha256=digest,
        published_sha256=hashlib.sha256(Path(published).read_bytes()).hexdigest(),
        scope="Accepted candidates only; rejected proposal paths were not archived.",
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--published", type=Path, default=Path("pokemon/results/p101.json"))
    parser.add_argument("--output", type=Path, default=Path("pokemon/results/p101-provenance.json"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(report(args.frozen, args.published), indent=2) + "\n")
