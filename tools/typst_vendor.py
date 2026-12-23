#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "typst>=0.15,<0.16",
# ]
# ///
"""Compile Typst documents when packages.typst.org is unreachable.

Typst Universe packages are published from the GitHub monorepo typst/packages,
so the exact files the registry serves can be fetched with git instead:

    uv run tools/typst_vendor.py erase/paper/erase.typ          # vendor every @preview import, then compile the PDF
    uv run tools/typst_vendor.py erase/paper/erase.typ --png    # also render one PNG per page
    uv run tools/typst_vendor.py erase/paper/erase.typ --all    # also the phone PDF and the HTML page
    uv run tools/typst_vendor.py hanabi/figures/last-draw.typ --svg  # a standalone diagram

Every paper in the repository is built with it. The compiler's root is the repository, so a
paper can read shared files such as /tools/shared_docs.typ and its game's README. Fonts come only from Typst's own set and
from a fonts/ folder beside the document. With network access to the registry, plain
`typst compile --root . --ignore-system-fonts --font-path <dir>/fonts <doc>.typ` gives the same PDF;
add `--input edition=phone` for the phone edition, or `--features html --format html` for HTML.

It scans the document for "@preview/name:version" imports, sparse-checks-out just
those package directories, scans them for their own imports (recursively), and
copies them into a local package directory that typst is pointed at. Packages
that ship WASM plugins (diagraph, cetz >= 0.4, ...) work unchanged, because the
.wasm files live inside the package directory.
"""

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys

import typst

REPO = "https://github.com/typst/packages"
ROOT = pathlib.Path(__file__).resolve().parent.parent  # the repository: the compiler's root
IMPORT = re.compile(r"@preview/([a-z0-9-]+):(\d+\.\d+\.\d+)")


def git(*args, cwd=None):
    subprocess.run(
        ["git", *args], cwd=cwd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )


LOCAL = re.compile(r'#(?:import|include)\s+"([^"@][^"]*\.typ)"')


def imports_in(entry):
    """@preview imports reachable from one .typ file by following its local imports.
    Docs, examples and tests inside a package are never followed, so their imports are skipped."""
    seen, stack, found = set(), [entry.resolve()], set()
    while stack:
        f = stack.pop()
        if f in seen or not f.exists():
            continue
        seen.add(f)
        text = f.read_text(errors="ignore")
        found |= set(IMPORT.findall(text))
        # in the repository, "/x.typ" is relative to its root (packages are not followed there)
        inside = f.is_relative_to(ROOT)
        stack += [
            (ROOT / rel[1:] if rel.startswith("/") and inside else f.parent / rel).resolve()
            for rel in LOCAL.findall(text)
        ]
    return found


def entrypoint(pkg_dir):
    toml = (pkg_dir / "typst.toml").read_text()
    m = re.search(r'entrypoint\s*=\s*"([^"]+)"', toml)
    if m is None:
        sys.exit(f"{pkg_dir / 'typst.toml'}: no entrypoint")
    return pkg_dir / m.group(1)


def package_files(directory):
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Package symlink {path}")
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return files


def vendor(doc, cache, out):
    lock = json.loads((ROOT / "tools/typst-packages.json").read_text())
    todo, done = set(imports_in(doc)), set()
    while todo - done:
        wanted = sorted(todo - done)
        for name, ver in wanted:
            key = f"{name}/{ver}"
            if key not in lock["packages"]:
                raise ValueError(
                    f"Unpinned Typst package {key}; review and update the package manifest"
                )
            expected = lock["packages"][key]
            dst = out / "preview" / name / ver
            if not dst.exists():
                if not (cache / ".git").exists():
                    git("clone", "-q", "--filter=blob:none", "--sparse", REPO, str(cache))
                if subprocess.run(
                    ["git", "cat-file", "-e", lock["registry"] + "^{commit}"],
                    cwd=cache,
                    capture_output=True,
                ).returncode:
                    git("fetch", "origin", lock["registry"], cwd=cache)
                # Read pinned blobs directly. Existing registry checkouts stay untouched.
                payloads = {}
                for relative, digest in expected.items():
                    data = subprocess.check_output(
                        ["git", "show", f"{lock['registry']}:packages/preview/{key}/{relative}"],
                        cwd=cache,
                    )
                    if hashlib.sha256(data).hexdigest() != digest:
                        raise ValueError(f"Pinned registry content differs for {key}/{relative}")
                    payloads[relative] = data
                for relative, data in payloads.items():
                    target = dst / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
            if package_files(dst) != expected:
                raise ValueError(f"Cached Typst package differs from manifest: {key}")
            print(f"  verified {name}:{ver}")
            done.add((name, ver))
            todo |= imports_in(entrypoint(dst))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("doc", type=pathlib.Path)
    cache = pathlib.Path.home() / ".cache"
    ap.add_argument("--packages", type=pathlib.Path, default=cache / "typst-vendored")
    ap.add_argument("--cache", type=pathlib.Path, default=cache / "typst-packages-git")
    ap.add_argument("--png", action="store_true")
    editions = ap.add_mutually_exclusive_group()
    editions.add_argument(
        "--all", action="store_true", help="also build the phone PDF and the HTML page"
    )
    editions.add_argument(
        "--html-only", action="store_true", help="build the HTML page without writing PDFs"
    )
    ap.add_argument("--svg", action="store_true", help="render a single-page diagram as SVG only")
    a = ap.parse_args()
    if a.html_only and (a.png or a.svg):
        ap.error("--html-only cannot be combined with --png or --svg")
    if a.svg and (a.png or a.all):
        ap.error("--svg cannot be combined with --png or --all")
    a.packages.mkdir(parents=True, exist_ok=True)
    vendor(a.doc, a.cache, a.packages)
    # Only Typst's own fonts and any in a fonts/ folder beside the document, never the
    # system's, so that a PDF comes out byte for byte the same on every machine.
    fonts = [str(f) for f in [a.doc.parent / "fonts"] if f.is_dir()]
    pkgs = str(a.packages)
    if not a.html_only:
        output = a.doc.with_suffix(".svg" if a.svg else ".pdf")
        typst.compile(
            str(a.doc),
            output=str(output),
            format="svg" if a.svg else "pdf",
            package_path=pkgs,
            font_paths=fonts,
            ignore_system_fonts=True,
            root=str(ROOT),
        )
        print(f"wrote {output}")
    if a.png:
        pattern = str(a.doc.with_name(a.doc.stem + "-{p}.png"))
        typst.compile(
            str(a.doc),
            output=pattern,
            format="png",
            ppi=110,
            package_path=pkgs,
            root=str(ROOT),
            font_paths=fonts,
            ignore_system_fonts=True,
        )
        print(f"wrote {pattern}")
    if a.all:
        phone = a.doc.with_name(a.doc.stem + "-phone.pdf")
        typst.compile(
            str(a.doc),
            output=str(phone),
            sys_inputs={"edition": "phone"},
            package_path=pkgs,
            root=str(ROOT),
            font_paths=fonts,
            ignore_system_fonts=True,
        )
        print(f"wrote {phone}")
    if a.all or a.html_only:
        html = a.doc.with_suffix(".html")
        typst.compile(
            str(a.doc),
            output=str(html),
            format="html",
            package_path=pkgs,
            root=str(ROOT),
            font_paths=fonts,
            ignore_system_fonts=True,
        )
        print(f"wrote {html}")


if __name__ == "__main__":
    main()
