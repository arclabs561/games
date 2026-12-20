"""Compile blinded mutations of the actual opening Boggle chapter page."""

import argparse
import hashlib
import json
import random
import shutil
import tempfile
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "control": "Clean opening page, with no planted defect.",
    "missing": "CUP has no directional arrows.",
    "reversed": "The C-to-U arrow points backward.",
    "reuse": "The CUPCAKE route illegally revisits the starting C.",
    "caption": "Instructions say left from U to P, contradicting the board.",
    "tiny": "Board letters are too small at reading size.",
    "spoiler": "The challenge reveals its answer before the reader can try.",
}


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected one mutation anchor: {old!r}")
    return text.replace(old, new, 1)


def sources(defect: str) -> tuple[str, str]:
    chapter = (ROOT / "book/c01.typ").read_text().split("#turn(title:", 1)[0]
    board = (ROOT / "book/assets/boggle-paths.typ").read_text()
    if defect == "missing":
        board = replace_once(board, "for (a, b) in edges.dedup() {", "for (a, b) in () {")
    elif defect == "reversed":
        board = replace_once(
            board,
            "arrow(middle(a), middle(b), blue,",
            "arrow(middle(if a == 5 and b == 1 { b } else { a }), middle(if a == 5 and b == 1 { a } else { b }), blue,",
        )
    elif defect == "reuse":
        chapter = replace_once(
            chapter, '"CUP", (routes.cup,)', '"CUPCAKE", ((5, 1, 2, 5, 9, 10, 11),)'
        )
        board = replace_once(
            board,
            '    assert.eq(path.dedup().len(), path.len(), message: "A word cannot reuse a die")',
            "",
        )
    elif defect == "caption":
        chapter = replace_once(chapter, "then right to P", "then left to P")
    elif defect == "tiny":
        board = replace_once(board, "text(face, size: side * 0.51,", "text(face, size: 2pt,")
    elif defect == "spoiler":
        chapter = replace_once(
            chapter,
            "Why can’t you take that step?",
            "Why can’t you take that step? You already used that C; a word cannot reuse a die.",
        )
    elif defect != "control":
        raise ValueError(f"Unknown defect: {defect}")
    return chapter, board


def build(out: Path, seed: int = 42) -> dict:
    import typst

    pages = out / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    defects = list(TARGETS)
    random.Random(seed).shuffle(defects)
    cases = []
    with tempfile.TemporaryDirectory(prefix="boggle-review-") as directory:
        stage = Path(directory)
        (stage / "assets").mkdir()
        for name in ("design.typ", "catalog.json"):
            shutil.copyfile(ROOT / "book" / name, stage / name)
        for name in ("arrow.typ", "boggle.json"):
            shutil.copyfile(ROOT / "book/assets" / name, stage / "assets" / name)
        for index, defect in enumerate(defects):
            ident = hashlib.sha256(f"boggle:{seed}:{index}".encode()).hexdigest()[:16]
            chapter, board = sources(defect)
            (stage / "page.typ").write_text(chapter)
            (stage / "assets/boggle-paths.typ").write_text(board)
            dest = pages / f"{ident}.pdf"
            typst.compile(
                str(stage / "page.typ"),
                output=str(dest),
                root=str(stage),
                ignore_system_fonts=True,
                timestamp=0,
            )
            reader = PdfReader(dest)
            if len(reader.pages) != 1:
                raise ValueError("Expected one chapter page")
            if ident in reader.pages[0].extract_text():
                raise ValueError("Case identifier leaked into text")
            cases.append(
                {
                    "id": ident,
                    "pdf": f"pages/{ident}.pdf",
                    "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                    "defect": defect,
                    "target": TARGETS[defect],
                    "region": (
                        None
                        if defect == "control"
                        else [0.07, 0.69, 0.93, 0.79]
                        if defect == "spoiler"
                        else [0.07, 0.28, 0.93, 0.33]
                        if defect == "caption"
                        else [0.25, 0.34, 0.75, 0.62]
                    ),
                }
            )
    manifest = {"cases": cases}
    (out / "cases.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.out, args.seed)


if __name__ == "__main__":
    main()
