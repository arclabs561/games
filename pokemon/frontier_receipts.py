"""Generate portable provenance receipts from local Frontier run artifacts."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root):
    runs = []
    for study, folder in ((9, "tower-night"), (10, "tower-ecology"), (11, "scale-run")):
        directory = root / folder
        manifest = json.loads((directory / "manifest.json").read_bytes())
        config = manifest.get("config", manifest)
        record = dict(
            study=study,
            folder=folder,
            revision=manifest["revision"],
            simulator=config["engine"],
            workers=config["workers"],
            manifest_sha256=digest(directory / "manifest.json"),
            plan=f"experiments/plans/P{study}.md",
            seeds=list(range(1, 21 if study == 11 else 11)),
            generations_per_seed=1000 if study == 11 else 100,
            battle_seed_rule="SHA-256 of the recorded batch label and game index",
            cost_usd=0,
        )
        if study == 11:
            record.update(
                status="in_progress_at_receipt",
                opponent_banks={
                    key: dict(
                        builds=len(pool),
                        latios=sum(any(g[0] == "Latios" for g in t[:3]) for t in pool),
                        trios=len({tuple(sorted(g[0] for g in t[:3])) for t in pool}),
                    )
                    for key, pool in config["pool"].items()
                    if key in ("train", "test")
                },
                emerald=config["emerald"],
                source=config["source"],
                archive_sha256=config["archive"],
                python=config["python"],
                schedule=config["schedule"],
                deadline_unix=config["deadline"],
                command='python -m pokemon.scale_run --root "$PRET" --sim "$SIM" --portraits "$ART" --p10 "$RUNS/tower-ecology/races.jsonl" --out "$NEW_RUN" --workers 14 --schedule 16 --deadline "$DEADLINE"',
                proposal_rng="One continuous Random stream per seed and arm. Plan wording about per-purpose streams differs.",
                input_pool_sha256=hashlib.sha256(
                    json.dumps(config["pool"], sort_keys=True).encode()
                ).hexdigest(),
            )
        else:
            results = json.loads((directory / "results.json").read_bytes())
            record.update(
                status="completed",
                results_sha256=digest(directory / "results.json"),
                races_sha256=digest(directory / "races.jsonl"),
                games=results["games"],
                selected_rates=results["stats"]["selected"]["rates"],
                selected_difference_interval=results["interval"],
                conditions={
                    k: dict(rates=v["rates"], perfect=v["perfect"])
                    for k, v in results["stats"].items()
                },
                arm_order=["evolution", "control" if study == 10 else "random"],
                command='python -m pokemon.overnight --root "$PRET" --sim "$SIM" --portraits "$ART" --out "$NEW_RUN" --deadline "$DEADLINE"'
                + (' --ecology --after "$RUNS/tower-night"' if study == 10 else ""),
            )
        runs.append(record)
    return dict(
        version=1,
        scope="Local historical runs; receipt contains no raw traces or host paths.",
        runs=runs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args.root), indent=2) + "\n")
