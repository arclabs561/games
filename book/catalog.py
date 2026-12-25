"""Keep chapter order, paper sources and the checks behind the reading notes together."""

import argparse
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# The PDFs are build outputs. Each `papers-*` tag publishes them as a GitHub release, and the
# pages link to the newest one.
DOWNLOADS = "https://github.com/arclabs561/games/releases/latest/download"

# Studies in the README's index that have no paper or chapter yet.
NOT_IN_BOOK = {"battle_line"}


@dataclass(frozen=True)
class Study:
    slug: str
    name: str
    topic: str
    condition: str
    claim: str
    method: str
    test: str
    related: str
    bridge: dict[str, str]

    def check_location(self, root: Path) -> str:
        path, name = self.test.split("::")
        for lineno, line in enumerate((root / path).read_text().splitlines(), 1):
            if line.startswith(f"def {name}("):
                return f"{path}#L{lineno}"
        raise ValueError(f"Missing test {self.test}")


def source(root: Path, slug: str) -> Path:
    folder = root / slug
    if slug == "erase":
        folder /= "paper"
    return folder / f"{slug}.typ"


def editions(rows: list[Study]) -> list[Path]:
    """Every published PDF, relative to the repository: books, booklets and papers."""
    sources = [Path("docs/notebooks.typ"), Path("docs/puzzles.typ")]
    sources += [source(Path(), row.slug) for row in rows]
    pdfs = [doc.with_name(doc.stem + end) for doc in sources for end in (".pdf", "-phone.pdf")]
    return [Path("book/Games-Desktop.pdf"), Path("book/Games-Phone.pdf"), *pdfs]


def catalog(root: Path = ROOT) -> list[Study]:
    book = root / "book"
    items = json.loads((book / "catalog.json").read_text())
    rows = [Study(**item) for item in items]
    validate(root, rows)
    return rows


def validate(root: Path, rows: list[Study]) -> None:
    index = (root / "README.md").read_text()
    studies = re.findall(r"^\*\*\[[^\]]+\]\(([a-z0-9_]+)/\)\*\*", index, re.M)
    studies = [s for s in studies if s not in NOT_IN_BOOK]
    slugs = {row.slug for row in rows}
    if len(rows) != len(slugs) or len(studies) != len(rows) or slugs != set(studies) or not rows:
        raise ValueError("Catalog and study index must have the same games exactly once")
    if len({row.test for row in rows}) != len(rows):
        raise ValueError("Each example needs its own check")
    book = root / "book"
    if {p.stem for p in book.glob("c[0-9]*.typ")} != {f"c{i:02}" for i in range(1, len(rows) + 1)}:
        raise ValueError("Missing or unlisted chapter")
    for i, row in enumerate(rows, 1):
        if not isinstance(row.bridge, dict) or row.bridge.keys() != {"title", "body"}:
            raise ValueError(f"Missing connection in chapter {i}")
        text = [v for k, v in vars(row).items() if k != "bridge"]
        if not all(isinstance(v, str) and v.strip() for v in [*text, *row.bridge.values()]):
            raise ValueError(f"Empty field in chapter {i}")
        chapter = (book / f"c{i:02}.typ").read_text()
        start = re.search(r'^#start\(\s*(\d+),\s*"([^"]+)"', chapter, re.M)
        if not start or int(start[1]) != i or start[2] != row.name:
            raise ValueError(f"Chapter {i} disagrees with {row.name}")
        if row.related == row.slug or row.related not in slugs:
            raise ValueError(f"Bad related study for {row.slug}")
        path = source(root, row.slug).relative_to(root).with_suffix("").as_posix()
        expected = f"| {i} | [{row.name}]({row.slug}/) | [Phone]({DOWNLOADS}/{row.slug}-phone.pdf) | [Print]({DOWNLOADS}/{row.slug}.pdf) | [Typst]({path}.typ) |"
        if expected not in index.splitlines():
            raise ValueError(f"Paper index disagrees with chapter {i}")
        if not source(root, row.slug).is_file() or not (root / row.slug / "README.md").is_file():
            raise ValueError(f"Missing study or paper source for {row.slug}")
        if not re.fullmatch(r"tests/test_[a-z0-9_]+\.py::test_[a-zA-Z0-9_]+", row.test):
            raise ValueError(f"Expected one pytest function for {row.slug}")
        test, _ = row.test.split("::")
        if not re.fullmatch(rf"tests/test_{row.slug}(?:_\w+)?\.py", test):
            raise ValueError(f"Check belongs to another game: {row.test}")
        row.check_location(root)


def rebuild(rows: list[Study], *, booklets: bool = True, html_only: bool = False) -> None:
    # Build the standalone drawing first. The Hanabi paper may include it.
    def compile_one(doc: Path, flag: str) -> None:
        subprocess.run(
            ["uv", "run", "--locked", "tools/typst_vendor.py", str(doc.relative_to(ROOT)), flag],
            cwd=ROOT,
            check=True,
        )

    if any(row.slug == "hanabi" for row in rows):
        compile_one(ROOT / "hanabi/figures/last-draw.typ", "--svg")
    for row in rows:
        compile_one(source(ROOT, row.slug), "--html-only" if html_only else "--all")
    for booklet in ("puzzles", "notebooks") if booklets else ():
        compile_one(ROOT / "docs" / (booklet + ".typ"), "--html-only" if html_only else "--all")


def collect(rows: list[Study], dest: Path) -> None:
    """Copy the built PDFs into one folder. A release has no folders, so names must differ."""
    pdfs = editions(rows)
    if len({pdf.name for pdf in pdfs}) != len(pdfs):
        raise ValueError("Two editions share a file name")
    for pdf in pdfs:
        if not (ROOT / pdf).read_bytes().startswith(b"%PDF-"):
            raise ValueError(f"Not a PDF: {pdf}")
    dest.mkdir(parents=True)
    for pdf in pdfs:
        shutil.copy(ROOT / pdf, dest)


def check_examples(entries: list[Study]) -> None:
    # A skipped test, even a single parameter case, leaves the cited example unchecked.
    report = ROOT / "dist" / "book-checks.xml"
    report.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            "uv",
            "run",
            "--locked",
            "pytest",
            "-q",
            f"--junitxml={report}",
            *(row.test for row in entries),
        ],
        cwd=ROOT,
        check=True,
    )
    check_cases(ET.parse(report).getroot(), entries)


def check_cases(report: ET.Element, entries: list[Study]) -> None:
    passed = set()
    for case in report.iter("testcase"):
        name = case.attrib["name"].split("[", 1)[0]
        test = (case.attrib["classname"].split(".")[-1], name)
        if any(case.find(tag) is not None for tag in ("failure", "skipped", "error")):
            raise ValueError(f"Unverified book example: {test}")
        passed.add(test)
    for entry in entries:
        file, name = entry.test.split("::")
        if (Path(file).stem, name) not in passed:
            raise ValueError(f"Missing result for {entry.test}")


def main(argv: list[str] | None = None) -> None:
    entries = catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("paper", "papers", "collect", "examples"))
    parser.add_argument("slug", nargs="?", choices=[row.slug for row in entries])
    args = parser.parse_args(argv)
    if (args.command == "paper") != (args.slug is not None):
        parser.error("paper requires a game slug; the other commands take no slug")
    if args.command == "paper":
        rebuild([row for row in entries if row.slug == args.slug], booklets=False)
    elif args.command == "papers":
        rebuild(entries)
    elif args.command == "collect":
        collect(entries, ROOT / "dist/release")
    else:
        check_examples(entries)


if __name__ == "__main__":
    main()
