"""Compile the same data and Typst drawing into a web figure and both PDF sizes."""

import base64
import json
import re
from dataclasses import asdict
from html import escape
from pathlib import Path

import typst

from pokemon import figure_breadth, figure_pilots, figure_practice, figure_training, winner_identity
from pokemon.gallery_login import atomic

HERE = Path(__file__).parent
TOPICS = {
    "M": "Moves",
    "T": "Training and players",
    "S": "Team selection",
    "N": "Substitutions",
    "E": "Coverage",
    "P": "Simulation speed",
    "H": "Pilot studies",
}


def collect(out=None, rounds=None, winners=None, choices=None):
    registry = {}
    sources = (
        (figure_pilots,)
        if out is None
        else (figure_training, figure_practice, figure_breadth, figure_pilots)
    )
    for source in sources:
        for name, figure in source.figures(out, rounds, winners, choices).items():
            if name in registry or not figure.panels or not figure.title or not figure.caption:
                raise ValueError(f"Duplicate or empty figure {name}")
            registry[name] = dict(id=name, topic=TOPICS[name[0]], **asdict(figure))
    keys = json.loads((HERE / "plot_keys.json").read_bytes())
    if out is None:
        keys = {k: v for k, v in keys.items() if k.startswith("H")}
    if set(registry) != set(keys):
        raise ValueError(f"Missing or unexpected figures {set(keys) ^ set(registry)}")
    samples = {
        "M1": "Each team tried each moveset against 1,400 matched opponents. The intervals resample 20 groups of 70 battles.",
        "T3": "Against 612 opposing sets, each counted once. Added Speed is hypothetical and may require moving training points from another stat.",
        "T1": "Extra rules affect which teams combine and retire. Stat maximums use 209 specimens with eight training plans apiece.",
        "T2": "The basic method combines and edits winners. Stat maximums use the same 209 specimens and eight training plans as T1.",
        "S1": "In each of the last 100 rounds the two winners faced the same opponents. Basic selection combines and edits teams. Extra rules change pairing and retirement.",
        "S2": "First three runs. The shuffle matters only when a tie spans the last place that advances.",
        "S4": "The first 1,400 rounds of both methods covered 11,043,200 practice battles. A timeout counted as a loss for selection.",
        "S6": "SpD is Special Defense. Band means Choice Band and Sitrus means Sitrus Berry. Returning teams count each time.",
        "S3": "One winning trio per method in the final practice round.",
        "S5": "Each method contributes one winner per round. Following the most common next pick can miss a more frequent complete trio.",
        "S9": "The table shows one pair from run 1, round 2. Only one slot changes. Each version uses the same battle program against the same 15 opponents. These are individual wins, not streaks.",
        "S8": "A line filling a cell means all runs had that species count. Order, items and training can still vary.",
        "S7": "Count each species once per winning trio, in any position.",
        "N1": "Tried means entered at least once. Each bar divides the first count by the second.",
        "N2": "Extra rules, runs 1–3. Each group of 15 opponents can contribute several comparisons.",
        "E3": "Two methods tested 64 teams each per round. The catalog fixes each species’ ability, nature and inherited stats.",
        "E4": "The rule picks a replacement Pokémon. The edit chance controls how often the program tries another change after combining teams. Frequency alone cannot tell us which settings win.",
        "P1": "A fixed schedule assigns all jobs up front. In a queue each free worker takes another batch.",
        "H1": "The first team to win all 14 practice battles won the selection tie. The random method drew each team independently.",
        "H2": "Five runs per level with 56 matched battles each. The power rule adjusts move power for accuracy, type matchup and same-type bonus.",
        "H4": "For each roster, two registered trios each faced the same 48 opponents.",
        "H5": "All orders of a species trio stayed together when splitting the teams between training and testing.",
    }
    sheets = [dict(registry[k], sample=samples.get(k, keys[k]["sample"])) for k in keys]
    data = winner_identity.load()
    if choices is not None and winner_identity.extract(choices) != data:
        raise ValueError("The recorded winners differ from the study snapshot")
    notes = {
        "D1": "Count winners within each of 20 runs per method. Each row adds a distinction. EVs are training points. The brackets show the lowest and highest counts.",
        "D2": "The last 100 rounds give 99 adjacent pairs per run. Successive winners can come from different teams, so a difference need not be a deliberate edit.",
        "D3": "20 final winners per method, one per run. Each row requires all preceding features to match too.",
        "D4": "Separate level 50 pilot. Each program faced the same 56 test battles on each trio. An unchanged program gets a zero by design.",
    }
    comparison = [
        dict(id=k, topic="Winning teams", sample=notes[k], **asdict(f))
        for k, f in winner_identity.figures(data).items()
    ]
    return sheets + comparison


def compile_charts(sheets, edition):
    raw = json.dumps(sheets, allow_nan=False, ensure_ascii=False)
    return typst.compile(
        str(HERE / "figure_book.typ"),
        root=str(HERE.parent),
        ignore_system_fonts=True,
        format="svg" if edition == "svg" else "pdf",
        sys_inputs={"figures": raw, "edition": edition},
    )


def render(out, sheets):
    directory = out / "papers"
    if directory.resolve() != directory.absolute():
        raise ValueError("Unexpected linked figure directory")
    directory.mkdir(exist_ok=True)
    paths = []
    drawings = compile_charts(sheets, "svg")
    if isinstance(drawings, bytes):
        drawings = [drawings]
    charts = {}
    for sheet, drawing in zip(sheets, drawings, strict=True):
        charts[sheet["id"]] = dict(title=sheet["title"], html=figure_html(sheet, drawing))
    for edition, suffix in (("phone", "-phone"), ("print", "")):
        pdf = compile_charts(sheets, edition)
        if not isinstance(pdf, bytes) or not pdf.startswith(b"%PDF-"):
            raise ValueError("Missing figure book")
        path = directory / f"pokemon-figures{suffix}.pdf"
        atomic(path, pdf)
        paths.append(path)
    path = out / "figures.json"
    atomic(
        path, (json.dumps(sheets, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    )
    paths.append(path)
    return charts, paths


def figure_html(sheet, drawing):
    """Give the SVG a text equivalent, including every plotted observation."""
    lines = []
    for p in sheet["panels"]:
        lines.append(f"<strong>{escape(p['heading'])}</strong>")
        if "rows" in p:
            if p["key"]:
                lines.append(escape(p["key"]))
            for row in p["rows"]:
                detail = escape(row["text"])
                if row["dots"]:
                    digits = 3 if p["unit"] == "pp" else 2
                    detail += (
                        " · "
                        + ", ".join(f"{x:.{digits}f}" for x in row["dots"])
                        + escape(p["unit"])
                    )
                lines.append(f"{escape(row['label'])} · {detail}")
        else:
            for row in p["cells"]:
                fields = [f"{k} {v}" for k, v in zip(p["columns"], row, strict=True)]
                lines.append(escape(" · ".join(fields)))
    svg = base64.b64encode(drawing).decode()
    key = sheet["id"]
    return (
        f'<figure class="plate"><img src="data:image/svg+xml;base64,{svg}" alt="{escape(sheet["title"])}. Values follow below.">'
        f"<figcaption>{escape(sheet['caption'])}</figcaption></figure>"
        f'<p class="sample">{escape(sheet["sample"])}</p>'
        '<details class="figure-values"><summary>Read the values</summary>'
        + "".join(f"<p>{line}</p>" for line in lines)
        + f'<a download="{key}.svg" href="#" class="save-plate">Save vector figure</a></details>'
    )


def navigation():
    return (
        '<nav class="figure-editions" aria-label="Figure editions">'
        '<a href="papers/pokemon-figures-phone.pdf">Phone PDF</a>'
        '<a href="papers/pokemon-figures.pdf">Print PDF</a>'
        '<a href="figures.json">Figure data</a></nav>'
        """<script>document.addEventListener('click',e=>{
            const el=e.target.closest('a.save-plate');
            if(el)el.href=el.closest('article').querySelector('.plate img').src;
        })</script>"""
    )


def identity_page(out, charts, portraits):
    data = winner_identity.load()
    names = sorted({m["name"] for m in data["builds"]})
    payload = dict(data, portraits={n: portraits[n] for n in names})
    page = (HERE / "identity.html").read_text()
    for key, chart in charts.items():
        if key.startswith("D"):
            content = f'<article id="{key}" class="pilot"><h2>{escape(chart["title"])}</h2>{chart["html"]}</article>'
            page = page.replace(f"__{key}__", content)
    page = (
        page.replace("__FINDING__", escape(winner_identity.overview(data)))
        .replace("__PLAYER_EXAMPLE__", escape(winner_identity.player_example()))
        .replace("__NAV__", navigation())
        .replace("__WINNERS__", json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c"))
    )
    if re.search(r"__D[0-9]+__", page):
        raise ValueError("Missing team comparison")
    path = out / "identity.html"
    atomic(path, page.encode())
    return path


def portable(out, images):
    sheets = collect()
    charts, _ = render(out, sheets)
    identity_page(out, charts, images)
    return (
        '<section id="figures"><h2>Battle experiments</h2>'
        + '<p><a href="identity.html">Did the same three Pokémon keep winning?</a></p>'
        + navigation()
        + "".join(
            f'<article class="pilot" id="{key}"><h3>{escape(row["title"])}</h3>{row["html"]}</article>'
            for key, row in charts.items()
            if key.startswith("H")
        )
        + "</section>"
    )


def verify_links(out, files):
    """Every figure download must be present in the verified publication."""
    links = re.findall(r'href="([^"]+)"', navigation())
    for name in links:
        if out / name not in files:
            raise ValueError(f"Missing figure download {name}")
