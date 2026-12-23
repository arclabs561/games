"""List optional evidence checks or require selected checks to finish without skips."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TypedDict


class Evidence(TypedDict):
    env: list[str]
    inputs: str
    test: str


ROOT = Path(__file__).resolve().parents[1]
CHECKS: dict[str, Evidence] = {
    "freecell": {
        "env": ["FREECELL_SURVEY_REPO"],
        "inputs": "Clone containing the three commits named in freecell.coverage.SOURCES",
        "test": "tests/test_freecell.py::test_recover_coverage_from_local_compute_commits",
    },
    "hanabi": {
        "env": ["AH2AC2"],
        "inputs": "Four original AH2AC2 files listed in hanabi.humans_data.FILES",
        "test": "tests/test_hanabi_deductions.py::test_all_recorded_turns",
    },
    "chess": {
        "env": [],
        "inputs": "This checkout must contain the compute commit in chess_ratings.puzzle_thresholds.SOURCE",
        "test": "tests/test_chess_ratings_puzzle_thresholds.py::test_recompute_with_archived_validation_curves",
    },
    "c13": {
        "env": ["C13_ARCHIVE_REPO", "C13_LOGS"],
        "inputs": "Archived Git objects, original private model logs and cached WordNet morphology archive",
        "test": "tests/test_codenames_c13_replay.py::test_original_replay_and_corrupted_log",
    },
    "p11": {
        "env": ["P11_ARCHIVE", "POKEEMERALD_SOURCE"],
        "inputs": "Verified Frontier archive p11 folder and pinned Emerald source checkout",
        "test": "tests/test_pokemon_tower_results.py::test_all_validation_points_and_panel_weights",
    },
    "p14": {
        "env": ["P14_ARCHIVE"],
        "inputs": "Verified Frontier archive p14 folder with original battle records",
        "test": "tests/test_pokemon_tower_probe_report.py::test_recount",
    },
}


def inventory(environ=None):
    environ = os.environ if environ is None else environ
    return {
        key: dict(row, missing=[v for v in row["env"] if not environ.get(v)])
        for key, row in CHECKS.items()
    }


def complete(report, expected):
    """Reject collection failures, absent tests, skips, errors and failed assertions."""
    cases = list(ET.parse(report).getroot().iter("testcase"))
    if len(cases) != expected or any(
        c.find(tag) is not None for c in cases for tag in ("skipped", "failure", "error")
    ):
        raise ValueError("Evidence checks did not all execute successfully")


def check(names):
    if not names or len(set(names)) != len(names) or any(n not in CHECKS for n in names):
        raise ValueError("Choose distinct evidence checks")
    rows = inventory()
    missing = {n: rows[n]["missing"] for n in names if rows[n]["missing"]}
    if missing:
        raise ValueError(f"Required input variables are unset: {missing}")
    with tempfile.TemporaryDirectory(prefix="games-evidence-") as folder:
        report = Path(folder) / "tests.xml"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rs",
                f"--junitxml={report}",
                *[CHECKS[n]["test"] for n in names],
            ],
            cwd=ROOT,
        )
        if result.returncode:
            raise ValueError(f"Evidence tests exited with {result.returncode}")
        complete(report, len(names))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("names", nargs="*", help="Names from the inventory, or all")
    args = cli.parse_args()
    if not args.names:
        print(json.dumps(inventory(), indent=2))
    else:
        try:
            check(list(CHECKS) if args.names == ["all"] else args.names)
        except (ValueError, OSError, ET.ParseError) as exc:
            cli.exit(1, f"{exc}\n")
