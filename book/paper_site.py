"""Build a portable reader from the same catalog and Typst sources as the books."""

import argparse
from html import escape
from pathlib import Path

from book.catalog import ROOT, Study, catalog, rebuild, source

SITE = ROOT / "dist/papers"
STYLE = """<style>
:root{color-scheme:light dark}body{max-width:44rem;margin:auto;padding:1rem 1rem 4rem;font:1.12rem/1.5 Georgia,serif;color:#172837;background:#fcfbf5}
h1{font-size:2.2rem;line-height:1.1}h2{margin:0;font-size:1.25rem}a{color:#005e8b;text-underline-offset:.17em}
article{padding:1rem 0;border-top:1px solid #93a6a6}p{margin:.4rem 0}nav{font:1rem/1.6 system-ui,sans-serif;display:flex;flex-wrap:wrap;gap:.4rem 1.1rem}
nav a{padding:.4rem 0}@media(prefers-color-scheme:dark){body{background:#142329;color:#f4f1e5}a{color:#a2e2f3}}
</style>"""
NAV = """<style>
nav.editions{font:1rem/1.5 system-ui,sans-serif;display:flex;flex-wrap:wrap;gap:.4rem 1rem;border-bottom:1px solid #8d9b9d;margin-bottom:1.2rem;padding-bottom:.6rem}
nav.editions a{text-decoration:underline;text-underline-offset:.2em;padding:.4rem 0}
body{overflow-wrap:anywhere}pre,math[display=block]{overflow-x:auto;max-width:100%}
</style>"""


def paths(rows: list[Study]) -> list[str]:
    return ["index.html"] + [
        r.slug + suffix for r in rows for suffix in (".html", ".pdf", "-phone.pdf")
    ]


def pdf_links(slug: str) -> str:
    return f'<a href="{slug}-phone.pdf">Phone PDF</a><a href="{slug}.pdf">Print PDF</a>'


def package(root: Path, dest: Path, rows: list[Study]) -> None:
    payloads = {}
    articles = []
    for r in rows:
        doc = source(root, r.slug)
        html = doc.with_suffix(".html").read_text()
        if html.count("<body>") != 1 or "</head>" not in html:
            raise ValueError(f"Unexpected Typst HTML for {r.slug}")
        nav = f'<nav class="editions" aria-label="Paper editions"><a href="index.html">All games</a>{pdf_links(r.slug)}</nav>'
        html = html.replace("</head>", NAV + "</head>", 1).replace("<body>", "<body>" + nav, 1)
        payloads[f"{r.slug}.html"] = html.encode()
        for suffix in ("-phone.pdf", ".pdf"):
            data = doc.with_name(r.slug + suffix).read_bytes()
            if not data.startswith(b"%PDF-"):
                raise ValueError(f"Unexpected edition for {r.slug}")
            payloads[r.slug + suffix] = data
        articles.append(
            f'<article><h2><a href="{r.slug}.html">{escape(r.name)}</a> · {escape(r.topic)}</h2><p>{escape(r.condition)}</p><p>{escape(r.claim)}</p><nav>{pdf_links(r.slug)}</nav></article>'
        )
    payloads["index.html"] = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Games · Papers</title>'
        + STYLE
        + "</head><body><main><h1>Games</h1><p>Choose a game to read its paper in your browser. Each paper also has a narrow phone edition and a print edition.</p>"
        + "".join(articles)
        + "</main></body></html>"
    ).encode()
    # Validate the complete input set before replacing an existing reader.
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        (dest / name).write_bytes(data)


if __name__ == "__main__":
    entries = catalog()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--slug", choices=[r.slug for r in entries])
    args = cli.parse_args()
    rebuild(
        [r for r in entries if not args.slug or r.slug == args.slug], booklets=False, html_only=True
    )
    if not args.slug:
        package(ROOT, SITE, entries)
        print(SITE / "index.html")
