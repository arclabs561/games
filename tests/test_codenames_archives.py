"""Consistency checks on recovered aggregates, not a replay of private guesses."""

import hashlib
import json
from pathlib import Path

import pytest

SOURCE = Path(__file__).parents[1] / "codenames/results/c15.json"


def test_c15_is_the_exact_archived_blob():
    data = SOURCE.read_bytes()
    header = f"blob {len(data)}\0".encode()
    assert hashlib.sha1(header + data).hexdigest() == "6c944851a1b514df6b50e8ed1fcd9ba7865edcb7"


def test_c15_agreement_and_contrasts_match_saved_counts():
    result = json.loads(SOURCE.read_text())
    for model in result["models"].values():
        for arm, counts in model["replies"].items():
            answered = sum(counts.get(c, 0) for c in ("0", "1", "H", "M"))
            hits = counts.get("1", 0) + counts.get("H", 0)
            agreement = model["agreement"][arm]
            assert agreement["n"] == answered
            assert agreement["mean"] == pytest.approx(hits / answered, abs=0.000051)
        for contrast in model["did"].values():
            assert contrast["mean"] == pytest.approx(
                contrast["model_drop"] - contrast["control_drop"], abs=0.00011
            )
            assert contrast["inside_margin"] == (
                -result["margin"] < contrast["ci"][0] and contrast["ci"][1] < result["margin"]
            )
    primary = result["primary"]["h_memory"]
    assert primary == result["models"]["gpt-oss-120b"]["did"]["W vs google/embeddinggemma-2"]
    assert primary["n"] + primary["turns_dropped"] == result["turns"]
