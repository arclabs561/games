"""Export and verify local P11/P14 evidence in the test suite's directory layout.

Export writes a new directory. Set P11_ARCHIVE to its p11 child and P14_ARCHIVE
 to its p14 child. The manifest detects changed bytes; it does not authenticate
 an untrusted sender or prove a study correct. No network operations are used.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def selected(p11, p14):
    files = {}
    if p11 is not None:
        names = [
            f"scale-run/{n}"
            for n in (
                "manifest.json",
                "progress.json",
                "results.json",
                "finalists.json",
                "races.jsonl",
            )
        ]
        names.append("plot-review/radar.json")
        key = digest(p11 / "scale-run/manifest.json")
        names.append(f"coverage/builds-v1-{key}.bin")
        names.append(f"coverage/retention-v1-{key}.bin")
        width = json.loads((Path(__file__).parent / "results/width.json").read_bytes())
        names.extend(f"emerald-art/{width['details'][n]['num']}.png" for n in sorted(width["sets"]))
        names.extend(
            f"scale-run/checkpoints/{step:012}/{name}"
            for step in range(20001, 20141)
            for name in ("receipt.json", "state.json.gz", "payload.json.gz")
        )
        files.update({f"p11/{name}": p11 / name for name in names})
    if p14 is not None:
        files.update(
            {
                f"p14/{name}": p14 / name
                for name in ("manifest.json", "frozen.json", "results.json", "battles.jsonl.gz")
            }
        )
    if not files:
        raise ValueError("Select at least one study")
    for path in files.values():
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing regular evidence file {path}")
    return files


def export(destination, p11=None, p14=None):
    files = selected(p11, p14)
    destination.mkdir(parents=True, exist_ok=False)
    records = {}
    for name, source in sorted(files.items()):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        before = digest(source)
        shutil.copyfile(source, target)
        if before != digest(target) or before != digest(source):
            raise ValueError(f"Source changed during export {name}")
        records[name] = {"bytes": target.stat().st_size, "sha256": before}
    manifest = {
        "version": 1,
        "studies": (["p11"] if p11 else []) + (["p14"] if p14 else []),
        "files": records,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    )
    return verify(destination)


def verify(root):
    if root.is_symlink():
        raise ValueError("Archive root must be a real directory")
    data = json.loads((root / "manifest.json").read_bytes())
    if data.get("version") != 1 or data.get("studies") not in (["p11"], ["p14"], ["p11", "p14"]):
        raise ValueError("Unsupported archive manifest")
    expected = selected(
        root / "p11" if "p11" in data["studies"] else None,
        root / "p14" if "p14" in data["studies"] else None,
    )
    if set(data["files"]) != set(expected):
        raise ValueError("Unexpected or missing manifest entries")
    for name, path in expected.items():
        if any(p.is_symlink() for p in [path, *path.parents] if p != root.parent):
            raise ValueError("Symlink in archive")
        if data["files"][name] != {"bytes": path.stat().st_size, "sha256": digest(path)}:
            raise ValueError(f"Evidence mismatch {name}")
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if actual != set(expected) | {"manifest.json"}:
        raise ValueError("Unexpected archive files")
    return {
        "verified_files": len(expected),
        "bytes": sum(p.stat().st_size for p in expected.values()),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["export", "verify"])
    cli.add_argument("directory", type=Path)
    cli.add_argument("--p11", type=Path)
    cli.add_argument("--p14", type=Path)
    args = cli.parse_args()
    if args.action == "verify" and (args.p11 or args.p14):
        cli.error("Source flags apply only to export")
    print(
        json.dumps(
            export(args.directory, args.p11, args.p14)
            if args.action == "export"
            else verify(args.directory)
        )
    )


if __name__ == "__main__":
    main()
