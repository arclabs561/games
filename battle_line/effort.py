"""Summarize one person's balanced missing-card sessions without pooling people."""

import argparse
import json
from collections import Counter
from itertools import product
from math import isfinite
from pathlib import Path
from random import Random
from statistics import fmean


def validate(session):
    rows = session["record"]
    design = Counter(product((1, 2, 4), (True, False), (True, False)))
    if (
        session["version"] != 1
        or Counter((r["n"], r["show"], r["hint"]) for r in rows) != design + design
    ):
        raise ValueError("Expected two complete factorial blocks per session")
    for r in rows:
        if r["correct"] is not (r["answer"] == r["choice"]):
            raise ValueError("Inconsistent response")
        if any(not isfinite(r[k]) or r[k] < 0 for k in ("studyMs", "responseMs")):
            raise ValueError("Invalid time")
    return rows


def contrast(rows, field, left, right):
    """Positive time means slower on the left. Positive error means more errors."""
    result = {}
    for key, metric in [
        ("study_ms", lambda r: r["studyMs"]),
        ("reply_ms", lambda r: r["responseMs"]),
        ("total_ms", lambda r: r["responseMs"] + r["studyMs"]),
        ("error_pp", lambda r: 100 * int(not r["correct"])),
    ]:

        def mean(value, metric=metric):
            return fmean(metric(r) for r in rows if r[field] == value)

        result[key] = mean(left) - mean(right)
    return result


def analyze(sessions):
    if not sessions:
        raise ValueError("No sessions")
    rows = [validate(s) for s in sessions]
    report = {
        "sessions": len(rows),
        "replaced": sum(s["discarded"] for s in sessions),
        "contrasts": {},
    }
    for label, field, left, right in [
        ("covered_minus_visible", "show", False, True),
        ("infer_minus_given", "hint", False, True),
        ("four_minus_one", "n", 4, 1),
    ]:
        estimates = [contrast(r, field, left, right) for r in rows]
        summary = {}
        for key in estimates[0]:
            values = [r[key] for r in estimates]
            item = {"mean": round(fmean(values), 3)}
            if len(values) >= 10:
                rng = Random(521)
                boot = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(10000))
                item["session_bootstrap_95"] = [round(boot[i], 3) for i in (249, 9749)]
            summary[key] = item
        report["contrasts"][label] = summary
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    files = parser.parse_args().files
    sessions = [json.loads(f.read_text()) for f in files]
    if len({json.dumps(s, sort_keys=True) for s in sessions}) != len(files):
        parser.error("Duplicate session")
    print(json.dumps(analyze(sessions), indent=2))
