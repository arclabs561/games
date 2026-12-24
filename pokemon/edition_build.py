"""Build paper editions and the recorded Frontier gallery in one pipeline."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from book.catalog import ROOT, catalog, rebuild
from book.paper_site import SITE, package
from pokemon import scale_publish
from pokemon.gallery_login import STORE
from pokemon.gallery_server import snapshot


def build(deps: Path, base: Path | None = None, *, rebuild_audits: bool = False) -> None:
    root = deps.resolve() / "pokeemerald"
    if not root.is_dir():
        raise ValueError(f"Missing pokeemerald source: {root}")
    if base is not None:
        base = base.resolve()
        registration = STORE / "source-path"
        if not registration.is_file() or registration.read_text() != str(base):
            raise ValueError("Not the registered gallery")
        run = base / "scale-run"
        progress = json.loads((run / "progress.json").read_bytes())
        pointer = json.loads((run / "checkpoints/latest.json").read_bytes())
        if (
            progress["status"] != "completed"
            or pointer["step"] < 20000
            or not (run / "results.json").is_file()
            or not (run / "finalists.json").is_file()
        ):
            raise ValueError("Completed FINAL gallery required")
        receipt = base / "plot-review/source.json"
        snapshot(base, receipt.read_bytes())
    entries = catalog()
    rebuild([r for r in entries if r.slug == "pokemon"], booklets=False)
    rebuild([r for r in entries if r.slug != "pokemon"], booklets=False, html_only=True)
    package(ROOT, SITE, entries)
    if base is None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pokemon.scale_publish",
                str(SITE.parent),
                "--portable",
                "--root",
                str(root),
            ],
            cwd=ROOT,
            check=True,
        )
    else:
        scale_publish.publish(
            base,
            root,
            rebuild=rebuild_audits or not (base / "plot-review/fixed-inputs.json").is_file(),
            site=SITE,
        )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("deps", type=Path)
    cli.add_argument("folder", nargs="?", default="")
    cli.add_argument("--rebuild", action="store_true", help="Rebuild the cached fixed audits")
    args = cli.parse_args()
    build(args.deps, Path(args.folder) if args.folder else None, rebuild_audits=args.rebuild)


if __name__ == "__main__":
    main()
