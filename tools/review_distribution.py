"""Descriptive counts for each physical document and sampling batch."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def _frequency(issues):
    bins = {}
    for issue in issues:
        bins.setdefault((issue["k"], issue["n"]), []).append(issue["id"])
    return [dict(k=k, n=n, count=len(ids), issue_ids=ids) for (k, n), ids in sorted(bins.items())]


def _counts(rows, field):
    return dict(sorted(Counter(str(r.get(field, "unknown")) for r in rows).items()))


def distribution(report) -> dict:
    """Count observed clusters, preserving batch boundaries and raw identifiers."""
    output: dict[str, Any] = dict(
        focus=report.get("focus", report.get("goal", "")),
        goal=report.get("goal", ""),
        hint=report.get("hint"),
        hints=report.get("hints", [report["hint"]] if report.get("hint") else []),
        focuses=report.get("focuses", [report.get("focus", report.get("goal", ""))]),
        batches=[],
        note="Descriptive counts of these readings; recurrence is not correctness. "
        "Denominators count successful readings covering the issue page. "
        "Discovery uses final clusters in recorded reading order; "
        "batches and document variants are not pooled.",
    )
    for index, batch in enumerate(report.get("batches", []), 1):
        readings: list[dict[str, Any]] = []
        for row in batch.get("samples", []):
            valid = isinstance(row.get("result"), dict) and row.get("status") not in {
                "failed",
                "invalid",
                "planned",
            }
            readings.append(
                {
                    "pages": batch.get("pages", []),
                    "perspective": "unknown",
                    "view": "unknown",
                    **row,
                    "successful": valid,
                    "hits": None,
                    "issue_ids": [],
                }
            )
        issues: list[dict[str, Any]] = []
        for pos, raw in enumerate(batch.get("issues", []), 1):
            eligible = [r for r in readings if r["successful"] and raw["page"] in r["pages"]]
            ids = set(raw.get("samples", []))
            k, n = sum(r["sample"] in ids for r in eligible), len(eligible)
            recurrence = (
                "unobserved"
                if k == 0
                else "single_read"
                if n == 1
                else "singleton"
                if k == 1
                else "recurring"
            )
            issues.append(
                {
                    "kind": "unknown",
                    "disposition": "new",
                    **raw,
                    "id": raw.get("id", f"issue-{pos}"),
                    "k": k,
                    "n": n,
                    "recurrence": recurrence,
                    "active": raw.get("disposition") != "rejected",
                }
            )
        seen, discovery = set(), []
        for row in readings:
            if not row["successful"]:
                continue
            hits = [
                i["id"]
                for i in issues
                if row["sample"] in i.get("samples", []) and i["page"] in row["pages"]
            ]
            row["issue_ids"], row["hits"] = hits, len(hits)
            new = [i for i in hits if i not in seen]
            seen.update(hits)
            discovery.append(
                dict(sample=row["sample"], new=len(new), cumulative=len(seen), issue_ids=new)
            )
        result: dict[str, Any] = dict(
            batch=index,
            focus=batch.get("focus", report.get("focus", report.get("goal", ""))),
            pdf=batch.get("pdf"),
            pages=batch.get("pages", []),
            complete=batch.get("complete", False),
            stop=batch.get("stop"),
            readings=readings,
            issues=issues,
            frequency=_frequency(issues),
            recurrence=_counts(issues, "recurrence"),
            discovery=discovery,
        )
        for field in ("severity", "kind", "verdict", "disposition"):
            result[f"by_{field}"] = _counts(issues, field)
        result["by_activity"] = {
            "active": sum(i["active"] for i in issues),
            "rejected": sum(not i["active"] for i in issues),
        }
        result["coverage"] = [
            dict(
                page=p,
                successful=sum(r["successful"] and p in r["pages"] for r in readings),
                samples=[r["sample"] for r in readings if r["successful"] and p in r["pages"]],
                issue_ids=[i["id"] for i in issues if i["page"] == p],
            )
            for p in batch.get("pages", [])
        ]
        for field in ("perspective", "view"):
            groups = []
            for name in sorted({str(r.get(field, "unknown")) for r in readings}):
                rows = [r for r in readings if str(r.get(field, "unknown")) == name]
                scoped = []
                for issue in issues:
                    eligible = [r for r in rows if r["successful"] and issue["page"] in r["pages"]]
                    if eligible:
                        scoped.append(
                            {
                                **issue,
                                "n": len(eligible),
                                "k": sum(r["sample"] in issue.get("samples", []) for r in eligible),
                            }
                        )
                groups.append(
                    dict(
                        name=name,
                        readings=len(rows),
                        successful=sum(r["successful"] for r in rows),
                        frequency=_frequency(scoped),
                    )
                )
            result[f"by_{field}"] = groups
        result["comparisons"] = []
        for issue in issues:
            issue["comparisons"] = []
        for hint in output["hints"]:
            scoped = [
                r
                for r in readings
                if r.get("arm") == "baseline"
                or (r.get("arm") == "hinted" and r.get("hint", report.get("hint")) == hint)
            ]
            comparison = _comparison(scoped, issues)
            result["comparisons"].append({"hint": hint, **comparison})
            for issue in issues:
                issue["comparisons"].append({"hint": hint, **issue.pop("paired")})
        if len(result["comparisons"]) == 1:
            result["comparison"] = result["comparisons"][0]
            for issue in issues:
                issue["paired"] = {k: v for k, v in issue["comparisons"][0].items() if k != "hint"}
        output["batches"].append(result)
    return output


def _comparison(readings, issues):
    candidates = {}
    for row in readings:
        if isinstance(row.get("pair"), int):
            candidates.setdefault(row["pair"], []).append(row)
    pairs = []
    for rows in candidates.values():
        if len(rows) != 2 or {r.get("arm") for r in rows} != {"baseline", "hinted"}:
            continue
        baseline, hinted = sorted(rows, key=lambda r: r["arm"])
        if all(r["successful"] for r in rows) and all(
            baseline.get(f) == hinted.get(f) for f in ("pages", "perspective", "view")
        ):
            pairs.append((baseline, hinted))
    verdicts = {}
    for issue in issues:
        counts = dict(pairs=0, baseline_only=0, hinted_only=0, both=0, neither=0)
        for baseline, hinted in pairs:
            if issue["page"] not in baseline["pages"]:
                continue
            counts["pairs"] += 1
            b = issue["id"] in baseline["issue_ids"]
            h = issue["id"] in hinted["issue_ids"]
            counts[
                "both" if b and h else "baseline_only" if b else "hinted_only" if h else "neither"
            ] += 1
        issue["paired"] = {
            **counts,
            "delta_pp": (
                100 * (counts["hinted_only"] - counts["baseline_only"]) / counts["pairs"]
                if counts["pairs"]
                else None
            ),
        }
        tally = verdicts.setdefault(
            issue.get("verdict", "unknown"),
            dict(newly_surfaced=0, lost=0, newly_surfaced_ids=[], lost_ids=[]),
        )
        gain = counts["hinted_only"] > 0 and counts["both"] + counts["baseline_only"] == 0
        loss = counts["baseline_only"] > 0 and counts["both"] + counts["hinted_only"] == 0
        for label, present in (("newly_surfaced", gain), ("lost", loss)):
            if present:
                tally[label] += 1
                tally[label + "_ids"].append(issue["id"])
    return dict(
        pairs=len(pairs),
        paired_readings=2 * len(pairs),
        unpaired_readings=len(readings) - 2 * len(pairs),
        by_verdict=verdicts,
    )


def _inert(value):
    # Numeric entities prevent both HTML and Markdown interpretation.
    return re.sub(r"[^\w ,.:/—-]", lambda m: f"&#{ord(m[0])};", str(value))


def markdown(data) -> str:
    """Render counts without confidence scores or pooled denominators."""
    data = _escape_tree(data)
    lines = ["# Diagnostic distribution", "", f"Focus: {data['focus']}", "", data["note"]]
    if data.get("hint"):
        lines += ["", f"Hint: {data['hint']}"]
    for batch in data["batches"]:
        lines += [
            "",
            f"## {batch['pdf']} — batch {batch['batch']}",
            "",
            f"Focus: {batch['focus']}",
            f"Pages: {', '.join(map(str, batch['pages']))}. Complete: {batch['complete']}. Stop: {batch['stop']}.",
            "",
            "| Mentions / eligible reads | Clusters |",
            "| --- | ---: |",
        ]
        lines += [f"| {b['k']}/{b['n']} | {b['count']} |" for b in batch["frequency"]]
        if not batch["frequency"]:
            lines.append("| No observed clusters | 0 |")
        lines += [
            "",
            "Recurrence: " + _labels(batch["recurrence"]),
            "Single_read means only one eligible reading, not repeated agreement.",
        ]
        for comparison in batch.get("comparisons", []):
            lines += [
                "",
                f"Hint: {comparison['hint']}",
                f"Complete matched pairs: {comparison['pairs']}; unpaired readings: {comparison['unpaired_readings']}.",
                "Newly surfaced / lost clusters by verdict (refuted clusters are false positives):",
            ]
            lines += [
                f"- {_inert(verdict)}: {counts['newly_surfaced']} / {counts['lost']}"
                for verdict, counts in comparison["by_verdict"].items()
            ]
            lines += [
                "",
                "| Issue | Page | Pairs | Baseline only | Hinted only | Both | Neither |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for issue in batch["issues"]:
                paired = next(c for c in issue["comparisons"] if c["hint"] == comparison["hint"])
                lines.append(
                    f"| {issue['id']}: {issue.get('problem', 'Unnamed cluster')} | {issue['page']} | {paired['pairs']} | {paired['baseline_only']} | {paired['hinted_only']} | {paired['both']} | {paired['neither']} |"
                )
            if not batch["issues"]:
                lines += [
                    "No observed clusters; this does not establish that the document has no problems."
                ]
        for field in ("severity", "kind", "verdict", "disposition", "activity"):
            lines += [f"{field.title()}: {_labels(batch['by_' + field])}"]
        lines += ["", "| Reading | Perspective / view | Cluster hits |", "| --- | --- | ---: |"]
        lines += [
            f"| {r['sample']} | {r.get('perspective', '?')} / {r.get('view', '?')} | "
            f"{r['hits'] if r['successful'] else r.get('status', 'unavailable')} |"
            for r in batch["readings"]
        ]
        lines += [
            "",
            "Page coverage (successful reads): "
            + ", ".join(f"{r['page']}: {r['successful']}" for r in batch["coverage"]),
            "Discovery (reading: cumulative clusters): "
            + ", ".join(f"{r['sample']}: {r['cumulative']}" for r in batch["discovery"]),
        ]
    return "\n".join(lines) + "\n"


def _labels(counts):
    return ", ".join(f"{_inert(k)}: {v}" for k, v in counts.items()) or "none"


def _escape_tree(value):
    if isinstance(value, dict):
        return {k: _escape_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_escape_tree(v) for v in value]
    return _inert(value) if isinstance(value, str) else value


def main():
    parser = argparse.ArgumentParser(description="Render stored diagnostic readings offline.")
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if (
        not isinstance(report, dict)
        or not isinstance(report.get("batches"), list)
        or not any(isinstance(b, dict) and "issues" in b for b in report["batches"])
    ):
        parser.error("Expected a diagnostics report with batch issues, not a plan")
    from tools.review_samples import write_distribution

    args.out.mkdir(parents=True, exist_ok=True)
    write_distribution(report, args.out)


if __name__ == "__main__":
    main()
