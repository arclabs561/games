"""Remember manual review rejections without removing diagnostic evidence."""

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def normalized(value):
    return " ".join(str(value).split())


def load_ledger(path):
    if not Path(path).exists():
        return {"version": 1, "rejections": []}
    data = json.loads(Path(path).read_text())
    if data.get("version") != 1 or not isinstance(data.get("rejections"), list):
        raise ValueError("unsupported dispositions ledger")
    return data


def annotate_batch(batch, doc, goal, reference, ledger_path):
    """Annotate findings in place; unchanged complete evidence can retain rejection."""
    records = load_ledger(ledger_path)["rejections"]
    pages = sorted(set(batch["pages"]))
    hashes = []
    for page in pages:
        image = doc.get("images", {}).get(str(page), {}).get("sha256")
        text = doc.get("text", {}).get(page, doc.get("text", {}).get(str(page), {}))
        hashes.append([page, image, text.get("sha256")])
    used_ids = set()
    for issue in batch["issues"]:
        identity = {
            "document": str(Path(batch["pdf"]).resolve()),
            "viewer": doc["viewer"]["mode"],
            **{
                k: normalized(issue.get(k, ""))
                for k in ("page", "kind", "problem", "location", "action")
            },
        }
        context = {
            "pages": hashes,
            "viewer": doc["viewer"],
            "goal": goal,
            "reference": (reference or {}).get("sha256"),
            "evidence": issue.get("evidence"),
            "reason": issue.get("reason"),
            "verdict": issue.get("verdict"),
        }
        key = digest(identity)
        complete = all(image and text for _, image, text in hashes) and bool(hashes)
        match = {
            "key": key,
            "context": digest(context),
            "complete": bool(complete),
            "identity": identity,
        }
        issue["id"] = digest([key, match["context"]])[:16]
        base_id = issue["id"]
        suffix = 2
        while issue["id"] in used_ids:
            issue["id"] = f"{base_id}-{suffix}"
            suffix += 1
        used_ids.add(issue["id"])
        issue["disposition_match"] = match
        issue["disposition"] = "new"
        issue.pop("disposition_reason", None)
        previous = [r for r in records if r["match"]["key"] == key]
        if previous:
            latest = previous[-1]
            same = (
                complete
                and latest["match"]["complete"]
                and latest["match"]["context"] == match["context"]
            )
            issue["disposition"] = "rejected" if same else "reopened"
            issue["disposition_reason"] = latest["reason"]


def reject(report, issue_id, reason, ledger_path):
    """Append a manual decision under a stable lock and atomically replace JSON."""
    if not reason.strip():
        raise ValueError("a nonempty rejection reason is required")
    findings = [i for b in report["batches"] for i in b["issues"] if i.get("id") == issue_id]
    if len(findings) != 1:
        raise ValueError("issue ID must identify exactly one displayed finding")
    issue = findings[0]
    match = issue["disposition_match"]
    record = {"match": deepcopy(match), "reason": reason.strip(), "issue": deepcopy(issue)}
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = load_ledger(path)
        if record in ledger["rejections"]:
            return
        ledger["rejections"].append(record)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            json.dump(ledger, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary = stream.name
        os.replace(temporary, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--reject", required=True, metavar="ISSUE_ID")
    parser.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    reject(json.loads(args.diagnostics.read_text()), args.reject, args.reason, args.ledger)
    print(f"Recorded rejection {args.reject} in {args.ledger}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
