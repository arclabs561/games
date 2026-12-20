"""Score blinded review trials by document digest, category and location."""

import argparse
import json
import os
import tempfile
from pathlib import Path

DEFECTS = {"missing", "reversed", "reuse", "caption", "tiny", "spoiler"}


def score(manifest: dict, report: dict) -> dict:
    cases = manifest["cases"]
    documents = report.get("documents", [])
    batches = report.get("batches", [])
    if not report.get("complete") or len(cases) != 7:
        raise ValueError("Complete seven-case trial required")
    if {c["defect"] for c in cases} != DEFECTS | {"control"}:
        raise ValueError("Expected one control and each of six defects")
    hashes = {c["sha256"] for c in cases}
    if len(hashes) != 7 or len({c["id"] for c in cases}) != 7:
        raise ValueError("Duplicate case identity")
    if len(documents) != 7 or {d["pdf_sha256"] for d in documents} != hashes:
        raise ValueError("Document hashes do not match the complete trial")
    paths = {d["pdf"] for d in documents}
    if len(paths) != 7 or any(d["selected_pages"] != [1] for d in documents):
        raise ValueError("Duplicate documents or unexpected page selection")
    if len(batches) != 7 or {b["pdf"] for b in batches} != paths:
        raise ValueError("Missing, duplicate or unmatched batches")
    if any(not b.get("complete") or b["pages"] != [1] for b in batches):
        raise ValueError("Incomplete batch or unexpected page selection")
    by_hash = {d["pdf_sha256"]: d["pdf"] for d in documents}
    by_path = {b["pdf"]: b for b in batches}
    rows = []
    for case in cases:
        hits, localized, false_alarms, mismatched, unrelated = 0, 0, 0, 0, 0
        for issue in by_path[by_hash[case["sha256"]]]["issues"]:
            prediction = issue["prediction"]
            if prediction not in DEFECTS | {"other"}:
                raise ValueError("Unknown prediction")
            x, y = issue["x"], issue["y"]
            if any(type(v) is not int or not 0 <= v <= 100 for v in (x, y)):
                raise ValueError("Point must use integer percentages")
            if issue["verdict"] not in {"supported", "uncertain", "refuted"}:
                raise ValueError("Unknown verdict")
            if issue["kind"] not in {"fix", "cut", "explore"}:
                raise ValueError("Unknown issue kind")
            if issue["verdict"] != "supported" or issue["kind"] == "explore":
                continue
            if prediction == "other":
                unrelated += 1
            elif case["defect"] == "control":
                false_alarms += 1
            elif prediction == case["defect"]:
                hits += 1
                x0, y0, x1, y1 = case["region"]
                localized += x0 <= x / 100 <= x1 and y0 <= y / 100 <= y1
            else:
                mismatched += 1
        rows.append(
            {
                "id": case["id"],
                "defect": case["defect"],
                "detected": bool(hits),
                "localized": bool(localized),
                "false_targeted_alarms": false_alarms,
                "mismatched_alerts": mismatched,
                "unrelated_alerts": unrelated,
            }
        )
    detected = sum(r["detected"] for r in rows)
    work = report.get("work") or {}
    measured = {}
    for key in ("calls", "input_tokens", "output_tokens", "cache_read_tokens"):
        value = work.get(key)
        if value is not None:
            if type(value) is not int or value < 0:
                raise ValueError("Work measurements must be nonnegative integers")
            measured[key] = value
    return {
        "detected": detected,
        "defect_denominator": 6,
        "localized": sum(r["localized"] for r in rows),
        "localization_denominator": detected,
        "control_denominator": 1,
        "false_targeted_alarms": sum(r["false_targeted_alarms"] for r in rows),
        "mismatched_alerts": sum(r["mismatched_alerts"] for r in rows),
        "unrelated_alerts": sum(r["unrelated_alerts"] for r in rows),
        "cases": rows,
        "work": measured,
        "work_per_detected_case": {k: v / detected for k, v in measured.items()}
        if detected
        else None,
    }


def markdown(result: dict) -> str:
    lines = [
        "# Blind review scores",
        "",
        f"Detected {result['detected']}/6 planted defects; localized {result['localized']}/{result['localization_denominator']} detected cases.",
        f"Control targeted alarms: {result['false_targeted_alarms']} (one control). Mismatched alerts: {result['mismatched_alerts']}; unrelated alerts: {result['unrelated_alerts']}.",
        "",
        "| Case | Defect | Detected | Localized |",
        "|---|---|---|---|",
    ]
    lines.extend(
        f"| {r['id']} | {r['defect']} | {r['detected']} | {r['localized']} |"
        for r in result["cases"]
    )
    lines.extend(
        [
            "",
            "Work: " + (json.dumps(result["work"]) if result["work"] else "unmetered"),
            "Work per detected case: " + json.dumps(result["work_per_detected_case"]),
            "These are reported counters, not payment estimates; cached reads are separate.",
            "",
        ]
    )
    return "\n".join(lines)


def atomic_write(path: Path, content: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(content)
        temporary = stream.name
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.cases.read_text()), json.loads(args.diagnostics.read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write(args.out / "scores.json", json.dumps(result, indent=2) + "\n")
    atomic_write(args.out / "scores.md", markdown(result))


if __name__ == "__main__":
    main()
