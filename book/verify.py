#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["pypdf==6.21.4"]
# ///
"""Independently check the saved editions against their original papers."""

import argparse
import io
import json
import math
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, NameObject, NullObject


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_opening_piles(page):
    """Require the worked example, drawing and caption together on the first leaf."""
    parts = []
    operators = []

    def before(op, *_):
        # The pinned Typst renderer paints each shaded ball as four cubic arcs.
        # Plain text extraction alone would accept a caption with no illustration.
        operators.append(op)
        if operators[-7:] == [b"m", b"c", b"c", b"c", b"c", b"h", b"B"]:
            parts.append("\x00")

    page.extract_text(
        visitor_operand_before=before, visitor_text=lambda text, *_: parts.append(text)
    )
    text = "".join("".join(parts).split())
    example = "1+4+9+16=30balls,betweenthesquares25and36."
    caption = "Figure1:Asquarepileoffourlayers(30balls)"
    require(
        example + "\x00" * (30 + 20) + caption in text,
        "Cannonballs page 1 must show both piles immediately after the four-layer calculation",
    )


def destination(reader, annotation):
    action = annotation.get("/A", {})
    dest = annotation["/Dest"] if "/Dest" in annotation else None
    if dest is None and action.get("/S") == "/GoTo":
        dest = action["/D"]
    if isinstance(dest, str):
        require(dest in reader.named_destinations, f"Unknown destination {dest}")
        dest = reader.named_destinations[dest].dest_array
    return dest


def page_ids(reader):
    return {page.indirect_reference.idnum: n + 1 for n, page in enumerate(reader.pages)}


def targets(reader, page, ids):
    result = []
    for ref in page.annotations or []:
        annotation = ref.get_object()
        dest = destination(reader, annotation)
        if dest is not None:
            require(hasattr(dest[0], "idnum") and dest[0].idnum in ids, "Dangling link")
            result.append(ids[dest[0].idnum])
    return result


def footer_target(reader, page, ids, left, right, expected, label):
    annotations = []
    for ref in page.annotations or []:
        annotation = ref.get_object()
        rect = list(map(float, annotation["/Rect"]))
        if (
            abs(rect[0] - left) < 0.1
            and abs(rect[2] - right) < 0.1
            and rect[1] <= 10
            and rect[3] <= 35
        ):
            annotations.append(annotation)
    require(len(annotations) == 1, f"Missing or duplicate {label} footer")
    dest = destination(reader, annotations[0])
    require(dest is not None and ids[dest[0].idnum] == expected, f"Wrong {label} footer")


def outline_pairs(reader, items):
    result = []
    for item in items:
        if isinstance(item, list):
            result.extend(outline_pairs(reader, item))
        else:
            page = reader.get_destination_page_number(item)
            require(page is not None and 0 <= page < len(reader.pages), "Bad bookmark")
            result.append((str(item.title), page + 1))
    return result


def check_contents(reader, page, ids, chapters, papers):
    """A permutation of the paper links preserves coverage but breaks the reading order."""
    width = float(page.mediabox.width)
    left, right = [], []
    for ref in page.annotations or []:
        a = ref.get_object()
        x, bottom, _, top = map(float, a["/Rect"])
        dest = destination(reader, a)
        if dest is None or x < width - 316.8:
            continue
        target = ids[dest[0].idnum]
        if target in chapters or target in papers:
            (right if x > width - 55 else left).append(((bottom + top) / 2, target))
    right.sort(reverse=True)
    require([p for _, p in right] == papers, "Wrong contents paper order")
    for (y, _), expected in zip(right, chapters, strict=True):
        # Typst emits separate rectangles for the game, intervening space and question.
        require(
            {p for h, p in left if abs(h - y) < 5} == {expected}, "Wrong contents chapter order"
        )


def verify_edition(reader, info, catalog, edition, repo):
    require(len(catalog) == 18, "Expected 18 papers")
    require(len({row["slug"] for row in catalog}) == 18, "Duplicate catalog slug")
    count = len(reader.pages)
    require(count == info["total_pages"], "Page count disagrees with index")
    for key, value in info.items():
        require(type(value) is int and 1 <= value <= count, f"Bad index entry {key}")
    ids = page_ids(reader)
    links = []
    for number, page in enumerate(reader.pages, 1):
        for ref in page.annotations or []:
            a = ref.get_object()
            require(a.get("/Subtype") == "/Link", f"Unknown annotation on {number}")
            rect = list(map(float, a["/Rect"]))
            require(len(rect) == 4 and all(math.isfinite(v) for v in rect), "Bad rectangle")
            require(
                0 <= rect[0] <= rect[2] <= float(page.mediabox.width) + 0.1
                and 0 <= rect[1] <= rect[3] <= float(page.mediabox.height) + 0.1,
                f"Link outside page {number}: {rect}",
            )
            action = a.get("/A", {})
            if "/URI" in action:
                require("games.invalid" not in str(action["/URI"]), "Unresolved placeholder")
                require(action.get("/S") == "/URI", "Bad URI action")
            else:
                require(destination(reader, a) is not None, "Unknown link action")
        links.append(set(targets(reader, page, ids)))
    chapter_starts = [info[f"c{i:02}"] for i in range(1, 19)]
    paper_starts = [info[f"p{i}"] for i in range(1, 19)]
    require(chapter_starts == sorted(set(chapter_starts)), "Chapter order")
    require(paper_starts == sorted(set(paper_starts)), "Paper order")
    require(
        info["intro"] == 1
        and chapter_starts[-1] < info["voices"] < info["papers"] < paper_starts[0],
        "Front matter order",
    )
    require(
        set(chapter_starts + paper_starts).issubset(links[info["chapters"] - 1]),
        "Contents missing chapter or paper links",
    )
    step = 2 if edition == "Desktop" else 1
    check_contents(reader, reader.pages[info["chapters"] - 1], ids, chapter_starts, paper_starts)
    require(paper_starts[0] - info["papers"] == 6 // step, "Reading notes page coverage")
    for n in range(6 // step):
        expected = set(paper_starts[n * 3 * step : (n + 1) * 3 * step])
        require(expected.issubset(links[info["papers"] - 1 + n]), "Reading notes paper links")
        note_page = reader.pages[info["papers"] - 1 + n]
        urls = {
            str(a.get_object()["/A"]["/URI"])
            for a in note_page.annotations or []
            if "/URI" in a.get_object().get("/A", {})
        }
        for entry in catalog[n * 3 * step : (n + 1) * 3 * step]:
            test, function = entry["test"].split("::")
            lines = (repo / test).read_text().splitlines()
            numbers = [i for i, line in enumerate(lines, 1) if line.startswith(f"def {function}(")]
            require(len(numbers) == 1, f"Ambiguous or missing check: {function}")
            require(
                f"https://github.com/arclabs561/games/blob/main/{test}#L{numbers[0]}" in urls,
                f"Missing evidence link: {function}",
            )
        group = chapter_starts[n * 3 * step : (n + 1) * 3 * step]
        require(set(group) <= links[info["voices"] - 1 + n], "Reading list chapter links")
    all_bookmarks = outline_pairs(reader, reader.outline)
    top = [
        (str(item.title), reader.get_destination_page_number(item) + 1)
        for item in reader.outline
        if not isinstance(item, list)
    ]
    require(("Introduction", info["intro"]) in top, "Introduction bookmark")
    require(("Full papers", paper_starts[0]) in top, "Full papers bookmark")
    for i, row in enumerate(catalog):
        chapter, start = chapter_starts[i], paper_starts[i]
        chapter_end = chapter_starts[i + 1] if i < 17 else info["voices"]
        require((row["name"], chapter) in top, f"Chapter bookmark: {row['slug']}")
        require((row["name"], start) in all_bookmarks, f"Paper bookmark: {row['slug']}")
        for page in range(chapter, chapter_end):
            actual = links[page - 1]
            require(
                {info["chapters"], start}.issubset(actual),
                f"Chapter navigation: {row['slug']} page {page}",
            )
            bound = reader.pages[page - 1]
            for col in range(step):
                footer_target(
                    reader,
                    bound,
                    ids,
                    col * 316.8 + 78,
                    col * 316.8 + 120,
                    info[f"n{i // 3}"],
                    "Check",
                )
                footer_target(
                    reader,
                    bound,
                    ids,
                    col * 316.8 + 182,
                    col * 316.8 + 230,
                    info[f"v{i // 3}"],
                    "Reading",
                )
                footer_target(
                    reader, bound, ids, col * 316.8 + 240, col * 316.8 + 297, start, "Full paper"
                )
        slug = row["slug"]
        directory = repo / slug / "paper" if slug == "erase" else repo / slug
        original = PdfReader(directory / (slug + ("-phone" if edition == "Phone" else "") + ".pdf"))
        if slug == "cannonballs":
            verify_opening_piles(original.pages[0])
        stop = paper_starts[i + 1] if i < 17 else count + 1
        require(stop - start == (len(original.pages) + step - 1) // step, f"Paper coverage: {slug}")
        source_ids = page_ids(original)
        for page in range(start, stop):
            actual = links[page - 1]
            require(
                {info["chapters"], chapter}.issubset(actual),
                f"Paper navigation: {slug} page {page}",
            )
            bound = reader.pages[page - 1]
            width = float(bound.mediabox.width)
            check_rect = (265, 355) if step == 2 else (85, 139)
            footer_target(reader, bound, ids, *check_rect, info[f"n{i // 3}"], "Paper check")
            footer_target(reader, bound, ids, width - 105, width - 15, chapter, "Short study")
        for local, source in enumerate(original.pages):
            page = reader.pages[start - 1 + local // step]
            objects = page["/Resources"]["/XObject"]
            name = f"/Paper{local}"
            require(name in objects, f"Missing original page: {slug} {local}")
            content = source.get_contents()
            require(
                content is not None and objects[name].get_data() == content.get_data(),
                f"Changed original stream: {slug} {local}",
            )
            dx = (local % 2) * 540 - (72 if slug == "erase" else 36) if step == 2 else 0
            dy = -6 if step == 2 else 0
            for ref in source.annotations or []:
                annotation = ref.get_object()
                rect = [
                    float(v) + (dx if k % 2 == 0 else dy) for k, v in enumerate(annotation["/Rect"])
                ]
                matches = [
                    a.get_object()
                    for a in page.annotations or []
                    if all(
                        abs(float(x) - y) < 0.02
                        for x, y in zip(a.get_object()["/Rect"], rect, strict=True)
                    )
                ]
                require(len(matches) == 1, f"Original annotation rectangle: {slug} {local}")
                actual = matches[0]
                dest = destination(original, annotation)
                if dest is None:
                    uri = annotation.get("/A", {}).get("/URI")
                    require(
                        uri is not None and actual.get("/A", {}).get("/URI") == uri,
                        f"Changed original URI: {slug} {local}",
                    )
                    continue
                target = source_ids[dest[0].idnum] - 1
                got = destination(reader, actual)
                require(
                    got is not None and ids[got[0].idnum] == start + target // step,
                    f"Changed original destination: {slug} {local}",
                )
                require(len(got) == len(dest) and got[1] == dest[1], "Changed destination fit")
                tx = (target % 2) * 540 - (72 if slug == "erase" else 36) if step == 2 else 0
                for k in range(2, len(dest)):
                    expected = dest[k]
                    if isinstance(expected, NullObject):
                        require(
                            isinstance(got[k], NullObject), "Changed null destination coordinate"
                        )
                    else:
                        shift = (tx if k == 2 else dy if k == 3 else 0) if dest[1] == "/XYZ" else 0
                        require(
                            abs(float(got[k]) - float(expected) - shift) < 0.02,
                            "Changed destination coordinate",
                        )
        for title, page in outline_pairs(original, original.outline):
            require(
                (title, start + (page - 1) // step) in all_bookmarks,
                f"Original bookmark: {slug} {title}",
            )
    return {"edition": edition, "pages": count, "papers": len(catalog)}


def self_test(path, info, catalog, edition, repo):
    """Reject saved mutations whose destinations still point to valid pages."""
    for label, source_key, wrong_key, error in [
        ("full paper", "c01", "p2", "Chapter navigation"),
        ("short study", "p1", "c02", "Paper navigation"),
        ("contents swap", "chapters", "p2", "Wrong contents paper order"),
    ]:
        writer = PdfWriter(clone_from=path)
        source_page = writer.pages[info[source_key] - 1]
        expected = info["c01" if source_key == "p1" else "p1"] - 1
        old_ref = writer.pages[expected].indirect_reference
        new_ref = writer.pages[info[wrong_key] - 1].indirect_reference
        changed = False
        for ref in source_page.annotations or []:
            annotation = ref.get_object()
            dest = annotation["/Dest"] if "/Dest" in annotation else None
            if dest is not None and (
                dest[0] == old_ref or (source_key == "chapters" and dest[0] == new_ref)
            ):
                annotation[NameObject("/Dest")] = ArrayObject(
                    [new_ref if dest[0] == old_ref else old_ref, *dest[1:]]
                )
                changed = True
        require(changed, f"Mutation could not find {label} link")
        buf = io.BytesIO()
        writer.write(buf)
        buf.seek(0)
        try:
            verify_edition(PdfReader(buf), info, catalog, edition, repo)
        except ValueError as exc:
            if error not in str(exc):
                raise
            continue
        raise ValueError(f"Verifier accepted misdirected {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent.parent
    catalog = json.loads((args.book_dir / "catalog.json").read_text())
    index = json.loads((args.book_dir / "book-index.json").read_text())
    for edition in ("Desktop", "Phone"):
        path = args.book_dir / f"Games-{edition}.pdf"
        print(json.dumps(verify_edition(PdfReader(path), index[edition], catalog, edition, repo)))
        if args.self_test:
            self_test(path, index[edition], catalog, edition, repo)
            print(f"{edition}: wrong-but-valid navigation mutations rejected")


if __name__ == "__main__":
    main()
