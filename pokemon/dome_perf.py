"""Measure deterministic Dome figure rendering with one warmup and five samples."""

import argparse
import hashlib
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

from pokemon.dome_figures import render


def measure(source: Path, portraits: Path) -> dict:
    """Time two plots and one roster, checking every output byte against the warmup."""
    data = json.loads(source.read_text())
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "713ef2028445175d9ab8f65a0bec35e728690affef9e67f83947d1259137c68c"
    ):
        raise ValueError("Archived end-to-end timings apply only to the P3 record")
    samples = []
    with tempfile.TemporaryDirectory(prefix="dome-render-perf-") as temporary:
        out = Path(temporary)
        render(data, out, portraits)
        reference = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
        if len([name for name in reference if name.endswith(".png")]) != 3:
            raise ValueError("Expected two plots and one roster")
        for _ in range(5):
            start = time.perf_counter()
            render(data, out, portraits)
            samples.append(time.perf_counter() - start)
            actual = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
            if actual != reference:
                raise ValueError("Rendered bytes changed between identical runs")
    return {
        "scope": "Two plots, one roster and diagnostics through dome_figures.render",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "warmups": 1,
        "samples_seconds": samples,
        "median_seconds": statistics.median(samples),
        "range_seconds": [min(samples), max(samples)],
        "byte_identical": True,
        "output_bytes": {name: len(blob) for name, blob in sorted(reference.items())},
        "battle_throughput": {
            "provenance": "Recorded P3 local end-to-end times including live HTML at 30c1d8b",
            "battles_per_run": 2784,
            "original_seconds": 3.830,
            "replay_seconds": 3.779,
            "original_battles_per_second": 2784 / 3.830,
            "replay_battles_per_second": 2784 / 3.779,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--portraits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.input, args.portraits)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
