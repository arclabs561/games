#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["typst==0.15.2", "pypdf==7.4.2", "reportlab==4.4.9"]
# ///
"""Bind both editions. Reuse each published paper with its own resources and links."""

import argparse
import io
import json
import sys
from pathlib import Path

import typst
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    Fit,
    FloatObject,
    NameObject,
    NullObject,
    RectangleObject,
)
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from book.catalog import catalog, source  # ty: ignore[import-not-found]  # noqa: E402

rows = catalog(ROOT.parent)
names = [row.name for row in rows]
slugs = [row.slug for row in rows]


def typeset(part):
    inputs = {row.slug: row.check_location(ROOT.parent) for row in rows} if part == "notes" else {}
    try:
        # The chapter and its paper share the game's figures and computed results.
        data = typst.compile(
            str(ROOT / (part + ".typ")),
            root=str(ROOT.parent),
            sys_inputs=inputs,
            ignore_system_fonts=True,
        )
    except typst.TypstError as exc:
        raise ValueError(f"Cannot typeset {part}: {exc.diagnostic}") from exc
    return PdfReader(io.BytesIO(data))


parts = ["intro", *(f"c{i:02}" for i in range(1, len(rows) + 1)), "voices", "notes"]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--chapter", choices=slugs, help="Build just this chapter in both editions")
parser.add_argument("--out", type=Path, help="Directory for standalone copies")
args = parser.parse_args()
if bool(args.chapter) != bool(args.out):
    parser.error("use --chapter and --out together")
if args.chapter:
    parts = [f"c{slugs.index(args.chapter) + 1:02}"]
readers = {k: typeset(k) for k in parts}
for key, r in readers.items():
    if len(r.pages) % 2:
        raise ValueError(f"{key} has {len(r.pages)} pages. Each chapter needs complete spreads.")
if not args.chapter:
    connections = typeset("connections")
    if len(connections.pages) != len(rows) + 2:
        raise ValueError("A reading invitation crossed a spread boundary")


def front_form(w, p, col, x, objects, commands):
    form = DecodedStreamObject()
    form.set_data(p.get_contents().get_data())
    form.update(
        {
            NameObject("/Type"): NameObject("/XObject"),
            NameObject("/Subtype"): NameObject("/Form"),
            NameObject("/BBox"): RectangleObject(p.mediabox),
            NameObject("/Resources"): p["/Resources"].clone(w),
        }
    )
    if "/Group" in p:
        form[NameObject("/Group")] = p["/Group"].clone(w)
    name = f"/P{col}"
    objects[NameObject(name)] = w._add_object(form.flate_encode())
    commands.append(f"q 1 0 0 1 {x} 0 cm {name} Do Q")


def bind(edition):
    desktop = edition == "Desktop"
    w = PdfWriter()
    pending = []
    starts = {}
    seq = []
    for key, r in readers.items():
        starts["papers" if key == "notes" else key] = len(seq) // (2 if desktop else 1)
        seq.extend((key, n, p) for n, p in enumerate(r.pages))
    starts["chapters"] = 0 if desktop else 1
    if not args.chapter:
        for k in range((len(rows) + 2) // 3):
            starts[f"v{k}"] = starts["voices"] + k // (2 if desktop else 1)
            starts[f"n{k}"] = starts["papers"] + k // (2 if desktop else 1)

    def addlinks(page_number, p, x=0):
        for ref in p.annotations or []:
            a = ref.get_object()
            rect = [float(v) + (x if i % 2 == 0 else 0) for i, v in enumerate(a["/Rect"])]
            if "/A" in a and "/URI" in a["/A"]:
                uri = str(a["/A"]["/URI"])
                pending.append((page_number, rect, uri, None))
            elif "/Dest" in a:
                raise ValueError("Unexpected local front PDF destination")

    for j in range(0, len(seq), 2 if desktop else 1):
        group = seq[j : j + 2] if desktop else seq[j : j + 1]
        width, height = 316.8 * (2 if desktop else 1), 547.2
        pg = w.add_blank_page(width, height)
        pn = len(w.pages) - 1
        objects = DictionaryObject()
        commands = []
        pg[NameObject("/Resources")] = DictionaryObject({NameObject("/XObject"): objects})
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=(width, height), invariant=True)
        for col, (key, n, p) in enumerate(group):
            x = col * 316.8
            if (
                abs(float(p.mediabox.width) - 316.8) > 0.1
                or abs(float(p.mediabox.height) - 547.2) > 0.1
            ):
                raise ValueError(f"Unexpected page size for {key}")
            front_form(w, p, col, x, objects, commands)
            addlinks(pn, p, x)
            c.setFillColorRGB(0.25, 0.27, 0.30)
            c.setFont("Times-Roman", 8.5)
            if args.chapter:
                c.drawCentredString(x + 158.4, 17, str(n + 1))
                continue
            c.drawString(x + 23, 17, "Chapters")
            c.drawCentredString(x + 158.4, 17, str(j + col + 1))
            pending.append((pn, [x + 20, 10, x + 65, 29], "https://games.invalid/chapters", None))
            label, target = "Sources", "voices"
            if key.startswith("c"):
                number = int(key[1:])
                label, target = "Full paper", f"p{number}"
                c.drawString(x + 86, 17, "Check")
                pending.append(
                    (
                        pn,
                        [x + 78, 10, x + 120, 29],
                        "https://games.invalid/n" + str((number - 1) // 3),
                        None,
                    )
                )
                c.drawString(x + 190, 17, "Reading")
                pending.append(
                    (
                        pn,
                        [x + 182, 10, x + 230, 29],
                        "https://games.invalid/v" + str((number - 1) // 3),
                        None,
                    )
                )
            elif key == "voices":
                label, target = "Checks", f"n{n}"
            elif key == "notes":
                target = f"v{n}"
            elif key == "intro":
                label, target = ("Drive Ya Nuts", "c02") if n == 0 else ("Checks", "papers")
            c.drawRightString(x + 293.8, 17, label)
            pending.append(
                (
                    pn,
                    [x + 240, 10, x + 297, 29],
                    "https://games.invalid/" + target,
                    None,
                )
            )
        if desktop:
            c.setStrokeColorRGB(0.80, 0.81, 0.82)
            c.setLineWidth(0.4)
            c.line(316.8, 39, 316.8, 520)
        stream = DecodedStreamObject()
        stream.set_data(("\n".join(commands)).encode())
        pg[NameObject("/Contents")] = w._add_object(stream)
        c.showPage()
        c.save()
        buf.seek(0)
        pg.merge_page(PdfReader(buf).pages[0])
    if args.chapter:
        args.out.mkdir(exist_ok=True, parents=True)
        for pn, rect, url, _ in pending:
            if not isinstance(url, str) or url.startswith("https://games.invalid/"):
                raise ValueError("Standalone chapter cannot resolve a book-only link")
            w.add_annotation(pn, Link(rect=RectangleObject(rect), url=url))
        title = rows[slugs.index(args.chapter)].topic
        w.add_metadata({"/Title": f"{title} — {edition}"})
        path = args.out / f"{args.chapter}-chapter-{edition}.pdf"
        w.write(path)
        print(path, len(w.pages), "pages")
        return
    paper_readers = {}
    paper_maps = {}
    for number, key in enumerate(slugs, 1):
        reader = PdfReader(
            source(ROOT.parent, key).with_name(key + (".pdf" if desktop else "-phone.pdf"))
        )
        paper_readers[key] = reader
        starts[f"p{number}"] = len(w.pages)
        step = 2 if desktop else 1
        mapping = {i: len(w.pages) + i // step for i in range(len(reader.pages))}
        paper_maps[key] = mapping
        if key == "erase" and desktop:
            (answer,) = [
                n
                for n, page in enumerate(reader.pages)
                if "four tens in the center" in " ".join(page.extract_text().split())
            ]
            starts["erase-answer"] = mapping[answer]
        offsets = {
            i: ((i % 2) * 540 - (72 if key == "erase" else 36), -6) if desktop else (0, 0)
            for i in mapping
        }
        ids = {}
        for i, page in enumerate(reader.pages):
            reference = page.indirect_reference
            if reference is None:
                raise ValueError(f"Unaddressable page {i + 1} in {key}")
            ids[reference.idnum] = i
        for first in range(0, len(reader.pages), step):
            width, height = (1080, 789) if desktop else (316.8, 547.2)
            pg = w.add_blank_page(width, height)
            pn = len(w.pages) - 1
            objects = DictionaryObject()
            pg[NameObject("/Resources")] = DictionaryObject({NameObject("/XObject"): objects})
            commands = []
            for local in range(first, min(first + step, len(reader.pages))):
                src = reader.pages[local]
                dx, dy = offsets[local]
                crop = (
                    (
                        72 if key == "erase" else 36,
                        42,
                        (72 if key == "erase" else 36) + 540,
                        790,
                    )
                    if desktop
                    else tuple(src.mediabox)
                )
                form = DecodedStreamObject()
                content = src.get_contents()
                if content is None:
                    raise ValueError(f"Missing paper page contents for {key} page {local + 1}")
                form.set_data(content.get_data())
                form.update(
                    {
                        NameObject("/Type"): NameObject("/XObject"),
                        NameObject("/Subtype"): NameObject("/Form"),
                        NameObject("/BBox"): RectangleObject(crop),
                        NameObject("/Resources"): src["/Resources"].clone(w),
                    }
                )
                if "/Group" in src:
                    form[NameObject("/Group")] = src["/Group"].clone(w)
                name = "/Paper" + str(local)
                objects[NameObject(name)] = w._add_object(form.flate_encode())
                commands.append(f"q 1 0 0 1 {dx} {dy} cm {name} Do Q")
                for ref in src.annotations or []:
                    annotation = ref.get_object()
                    rect = [
                        float(v) + (dx if i % 2 == 0 else dy)
                        for i, v in enumerate(annotation["/Rect"])
                    ]
                    if "/A" in annotation and "/URI" in annotation["/A"]:
                        pending.append((pn, rect, str(annotation["/A"]["/URI"]), None))
                        continue
                    dest = annotation["/Dest"] if "/Dest" in annotation else None
                    if dest is None and annotation.get("/A", {}).get("/S") == "/GoTo":
                        dest = annotation["/A"]["/D"]
                    if isinstance(dest, str):
                        dest = reader.named_destinations[dest].dest_array
                    if dest is None:
                        raise ValueError("Unknown paper annotation")
                    target = ids[dest[0].idnum]
                    transformed = list(dest)
                    tx, ty = offsets[target]
                    if str(dest[1]) == "/XYZ":
                        for pos, shift in [(2, tx), (3, ty)]:
                            if not isinstance(dest[pos], NullObject):
                                transformed[pos] = FloatObject(float(dest[pos]) + shift)
                    elif desktop and str(dest[1]) != "/Fit":
                        raise ValueError("Unsupported destination fit " + str(dest[1]))
                    pending.append((pn, rect, mapping[target], transformed))
            last_spread = first + step >= len(reader.pages)
            if desktop and last_spread and len(reader.pages) % 2:
                insert = {"erase": 0, "tenzi": 1}.get(key, number + 1)
                note = connections.pages[insert]
                front_form(w, note, 1, 540, objects, commands)
                addlinks(pn, note, 540)
            stream = DecodedStreamObject()
            stream.set_data(("\n".join(commands)).encode())
            pg[NameObject("/Contents")] = w._add_object(stream)
            buf = io.BytesIO()
            c = canvas.Canvas(buf, pagesize=(width, height), invariant=True)
            c.setFont("Times-Roman", 12 if desktop else 9)
            c.setFillColorRGB(0.25, 0.27, 0.30)
            links = [
                ("Chapters", "chapters", 22),
                ("Short study", f"c{slugs.index(key) + 1:02}", width - 100),
            ]
            if desktop:
                links.insert(1, ("Check the result", f"n{(number - 1) // 3}", 270))
                if last_spread:
                    label, target = (
                        ("Next paper", f"p{number + 1}")
                        if number < len(slugs)
                        else ("Introduction", "intro")
                    )
                    links.append((label, target, 785))
                c.setStrokeColorRGB(0.8, 0.81, 0.82)
                c.setLineWidth(0.4)
                c.line(540, 42, 540, 744)
                c.drawCentredString(540, 18, names[slugs.index(key)])
            else:
                links.insert(1, ("Check", f"n{(number - 1) // 3}", 90))
            for label, target, x in links:
                c.drawString(x, 19, label)
                pending.append(
                    (
                        pn,
                        [x - 5, 8, x + (85 if desktop or label == "Short study" else 49), 34],
                        "https://games.invalid/" + target,
                        None,
                    )
                )
            c.showPage()
            c.save()
            buf.seek(0)
            pg.merge_page(PdfReader(buf).pages[0])
    for pn, rect, dest, original in pending:
        if isinstance(dest, str) and dest.startswith("https://games.invalid/"):
            dest = starts[dest.rsplit("/", 1)[1]]
        if isinstance(dest, int):
            annotation = w.add_annotation(
                pn, Link(rect=RectangleObject(rect), target_page_index=dest, fit=Fit.fit())
            )
            if original is not None:
                # Retain the original paper zoom/position after translating its page.
                annotation[NameObject("/Dest")] = ArrayObject(
                    [w.pages[dest].indirect_reference] + [v.clone(w) for v in original[1:]]
                )
        else:
            w.add_annotation(pn, Link(rect=RectangleObject(rect), url=dest))
    for key, title in (
        [("intro", "Introduction")]
        + [(f"c{i + 1:02}", name) for i, name in enumerate(names)]
        + [("voices", "Further reading"), ("papers", "How to check a result")]
    ):
        w.add_outline_item(title=title, page_number=starts[key])
    parent = w.add_outline_item(title="Full papers", page_number=starts["p1"])

    def paper_outlines(reader, mapping, items, parent=None):
        last = parent
        for entry in items:
            if isinstance(entry, list):
                paper_outlines(reader, mapping, entry, last)
            else:
                page = reader.get_destination_page_number(entry)
                if page is not None:
                    last = w.add_outline_item(
                        title=entry.title, page_number=mapping[page], parent=parent
                    )

    for number, key in enumerate(slugs, 1):
        group = w.add_outline_item(
            title=names[slugs.index(key)], page_number=starts[f"p{number}"], parent=parent
        )
        paper_outlines(paper_readers[key], paper_maps[key], paper_readers[key].outline, group)
    w.add_metadata(
        {
            "/Title": f"Games — {edition} edition",
            "/Subject": "Seventeen chapters and seventeen mathematical papers",
        }
    )
    path = ROOT / f"Games-{edition}.pdf"
    w.write(path)
    print(edition, len(w.pages), "pages")
    return {**{k: v + 1 for k, v in starts.items()}, "total_pages": len(w.pages)}


if args.chapter:
    bind("Desktop")
    bind("Phone")
else:
    index = {edition: bind(edition) for edition in ("Phone", "Desktop")}
    (ROOT / "book-index.json").write_text(json.dumps(index, indent=2) + "\n")
