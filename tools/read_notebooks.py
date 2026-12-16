"""Build a single offline reading copy from the checked notebooks. Never execute a cell."""

import argparse
import base64
import json
import re
from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser
from pathlib import Path

from latex2mathml.converter import Converter
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Study:
    path: str
    name: str
    question: str
    section: str
    figures: tuple[str, ...]

    @property
    def slug(self) -> str:
        return Path(self.path).stem


STUDIES = (
    Study(
        "boggle/boggle.ipynb",
        "Boggle",
        "Why can the new dice spell CUP and CAKE but never CUPCAKE?",
        "can-cup-and-cake-share-their-dice",
        (
            "A path spells traveler on a four-by-four board.",
            "Words that balance frequent appearances on the board against rarity in English.",
            "Distribution of the number of words found per board.",
            "Average words found at each vowel count.",
            "The two Cs, P and K need four dice. Only ACHOPS, AFFKPS and CIMOTU can supply them.",
            "The highest-scoring four-by-four board with a longest word traced.",
            "A long path on Boyan’s five-by-five board.",
            "Board score as the search tries one change at a time.",
        ),
    ),
    Study(
        "egyptian_ratscrew/egyptian_ratscrew.ipynb",
        "Egyptian Ratscrew",
        "Can you win every slap and still play forever?",
        "note",
        (
            "Three piles to test the pair and sandwich rules.",
            "Distribution of game lengths for different numbers of players.",
            "Fraction of games still going as more cards are laid.",
            "Both outcomes of the slap return to the same nine-card position with roles exchanged.",
            "The chance of ending on the next card follows a repeating cycle.",
            "How the fraction of slaps won translates into games won.",
            "Fraction of Beggar-my-neighbour deals still going by trick.",
            "Effect of mistaken slaps on the faster player’s chance of winning.",
            "Observed win fractions against the predictions from slap shares.",
        ),
    ),
    Study(
        "pokemon/pokemon.ipynb",
        "Pokémon",
        "How much more common must Ground attacks get to change the best defense?",
        "how-little-ground-changes-the-winner",
        (
            "The type chart, with attacks along the rows and defenders in columns.",
            "Seven attacking types hit all eighteen single types for extra damage.",
            "Steel/Fairy and Steel/Flying tie when Ground carries an extra eighth of its original weight.",
            "Damage multipliers for Steel/Fairy.",
            "Attack and defense scores for individual typings.",
            "Stat percentile against cover percentile for individual Pokémon.",
            "Attack and defense scores of random teams.",
        ),
    ),
    Study(
        "maps/shelf.ipynb",
        "Books by color",
        "How small can you make the biggest jump in color?",
        "all-139-css-colors",
        (
            "Twelve colored spines in the order bought.",
            "The same books sorted by different color coordinates.",
            "Alternative orders of twelve books compared with the shortest path.",
            "Orders of 139 colors. The self-organizing map attains the smallest possible worst jump.",
        ),
    ),
    Study(
        "maps/jl.ipynb",
        "Random projections",
        "How often does a small nudge change a Codenames guess?",
        "when-a-small-distortion-changes-a-decision",
        (
            "Distribution of the change in squared distance for one pair of words.",
            "Worst distance distortion as projection dimension increases.",
        ),
    ),
    Study(
        "maps/sne.ipynb",
        "SNE and t-SNE",
        "Which Pokémon stay neighbors when you draw six stats on a page?",
        "pok-mon-stats",
        (
            "Cluster layouts illustrate crowding in low dimensions.",
            "Maps of Pokémon by base stats.",
            "Precision and recall of the neighborhoods as the neighborhood size changes.",
        ),
    ),
    Study(
        "maps/som.ipynb",
        "Self-organizing maps",
        "When several Pokémon share a square, can you still name the five nearest?",
        "what-a-tied-position-leaves-undecided",
        (
            "Successive stages as the map arranges colors on a grid.",
            "Pokémon stats across the grid, with distances between neighboring units.",
        ),
    ),
)

# Key each passage by chapter and note. The notes share their source
# with the corresponding studies so a correction does not need a second edit here.
NOTES = {
    **{
        (study, f"{study}-ties"): (
            "results/ties.md",
            "Maps",
            "maps/results/ties.md",
            "# Equal neighbors",
            None,
        )
        for study in ("sne", "som")
    },
    ("boggle", "boggle-unseen"): (
        "README.md#how-can-most-words-be-missing-while-most-appearances-are-familiar",
        "Boggle",
        "boggle/README.md",
        "## How can most words be missing",
        "## Is the highest-ranked cube",
    ),
    ("egyptian_ratscrew", "three-players"): (
        "README.md#when-does-a-third-player-change-the-answer",
        "Egyptian Ratscrew",
        "egyptian_ratscrew/README.md",
        "### When does a third player",
        "### What the slap randomness buys",
    ),
    ("shelf", "shelf-distance"): (
        "results/shelf-distance.md",
        "The color shelf",
        "maps/results/shelf-distance.md",
        "# Which book belongs next to black?",
        None,
    ),
    ("pokemon", "pokemon-usage"): (
        "results/weighted-chart.md",
        "Pokémon",
        "pokemon/results/weighted-chart.md",
        "# Usage tells us who is on the team",
        None,
    ),
    ("boggle", "boggle"): (
        "../hanabi/README.md#what-can-you-deduce-without-a-hint",
        "Hanabi",
        "hanabi/README.md",
        "## What can you deduce",
        "## Can a clue",
    ),
    ("egyptian_ratscrew", "egyptian_ratscrew"): (
        "nine-cards.md",
        "Egyptian Ratscrew",
        "egyptian_ratscrew/nine-cards.md",
        "# Can a perfect slap",
        None,
    ),
    ("pokemon", "pokemon-starters"): (
        "results/score-sensitivity.md",
        "Pokémon",
        "pokemon/results/score-sensitivity.md",
        "# The best starter changes",
        None,
    ),
    ("pokemon", "pokemon"): (
        "../ev_nova/README.md",
        "Escape Velocity Nova",
        "ev_nova/README.md",
        "# Escape Velocity Nova",
        "## What happens",
    ),
    ("jl", "jl"): (
        "README.md#random-projections-and-the-guessers-pick",
        "Codenames",
        "maps/README.md",
        "## Random projections and the guesser",
        "## Bits per dimension",
    ),
}

# Cross-game passages belong after the notebooks, away from each chapter's conclusions.
RELATED_NOTES = {("boggle", "boggle"), ("pokemon", "pokemon")}


def equation(content, options):
    return Converter(display="block" if options["display_mode"] else "inline").convert(content)


MD = (
    MarkdownIt("commonmark", {"html": False})
    .enable("table")
    .use(dollarmath_plugin, renderer=equation, double_inline=True, allow_labels=False)
)


def markdown(source: str, slug: str, sections: list[tuple[str, str]]) -> str:
    tokens = MD.parse(source)
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            title = tokens[i + 1].content
            anchor = slug + "-" + re.sub("[^a-z0-9]+", "-", title.lower()).strip("-")
            token.attrSet("id", anchor)
            sections.append((anchor, title))
    body = MD.renderer.render(tokens, MD.options, {})
    return body.replace("<table>", '<div class="scroll" tabindex="0"><table>').replace(
        "</table>", "</table></div>"
    )


class DataFrame(HTMLParser):
    """Keep only the text and structure of a saved pandas table."""

    tags = {"table", "thead", "tbody", "tr", "td", "th"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self.cell = False

    def handle_starttag(self, tag, attrs):
        if tag in self.tags:
            self.parts.append(f"<{tag}>")
            self.cell = tag in {"td", "th"}

    def handle_endtag(self, tag):
        if tag in self.tags:
            self.parts.append(f"</{tag}>")
            self.cell = False

    def handle_data(self, data):
        if self.cell:
            self.parts.append(escape(data))


def output_html(output, captions) -> str:
    data = output.get("data", {})
    if "image/png" in data:
        png = "".join(data["image/png"]).strip()
        raw = base64.b64decode(png, validate=True)
        width = int.from_bytes(raw[16:20])
        height = int.from_bytes(raw[20:24])
        alt = escape(next(captions))
        return (
            f'<figure><img loading="lazy" width="{width}" height="{height}" '
            f'alt="{alt}" src="data:image/png;base64,{png}"></figure>'
        )
    if "text/html" in data:
        table = DataFrame()
        table.feed("".join(data["text/html"]))
        table.close()
        if table.parts:
            return '<div class="scroll" tabindex="0">' + "".join(table.parts) + "</div>"
    if "text/plain" in data or output["output_type"] == "stream":
        value = "".join(data.get("text/plain", output.get("text", "")))
        return f'<pre class="output" tabindex="0">{escape(value.rstrip())}</pre>'
    raise ValueError(f"Unrecognized notebook output: {output['output_type']}")


def svg(path: Path) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(path.read_bytes()).decode()


def excerpt(body: str, path: str, slug: str) -> str:
    """Embed figures and retain public references in an offline study passage."""
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    # Omit a paper's download bar when those files aren't in the offline edition.
    body = re.sub(r"(?m)^\[Paper\]\([^)]+\.pdf\) · \[Phone edition\]\([^)]+\.pdf\)$", "", body)

    # The excerpt leaves the rest of its source page behind, including its anchors.
    def local_link(match: re.Match[str]) -> str:
        label, target = match.groups()
        if slug == "boggle" and target == "../boggle/README.md#can-cup-and-cake-share-their-dice":
            return f"[{label}](#boggle-can-cup-and-cake-share-their-dice)"
        return label

    body = re.sub(r"(?<!!)\[([^\]]+)\]\(((?!https?://)[^)]+)\)", local_link, body)
    return re.sub(
        r'src="((?:\.\./)?figures/[\w.-]+\.svg)"',
        lambda m: f'src="{svg((ROOT / path).parent / m[1])}"',
        markdown(body, slug + "-note", []),
    )


def companion(chapter: str, slug: str) -> str:
    _, name, path, start, end = NOTES[chapter, slug]
    src = (ROOT / path).read_text()
    text = src[src.index(start) : src.index(end) if end else None]
    title, body = text.split("\n", 1)
    title = title.lstrip("# ")
    if slug == "pokemon":
        body += "\n" + src[src.index("## Data") : src.index("## Sources")]
    content = excerpt(body, path, slug)
    back = f'<a class="return" href="#{slug}-reference">↑ Return to the passage</a>'
    if slug == "sne-ties":
        back = (
            '<a class="return" href="#sne-ties-reference">Return to t-SNE</a> '
            '<a class="return" href="#som-ties-reference">Return to the self-organizing map</a>'
        )
    return (
        f'<aside id="{slug}-note"><div class="label">From {name}</div>'
        f"<h2>{escape(title)}</h2>{content}{back}</aside>"
    )


def chapter(study: Study, number: int) -> str:
    slug = study.slug
    cells = json.loads((ROOT / study.path).read_text())["cells"]
    captions = iter(study.figures)
    parts = []
    sections = []
    code = 0
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            parts.append(markdown(source, slug, sections))
            continue
        if cell["cell_type"] != "code":
            raise ValueError(study.path)
        code += 1
        outputs = "".join(output_html(o, captions) for o in cell["outputs"])
        label = f"Code {code:02d}"
        hidden = ""
        if "nbval-ignore-output" in cell["metadata"].get("tags", []):
            label += " · run details"
            hidden, outputs = outputs, ""
        parts.append(
            f'<details><summary>{label}</summary><pre tabindex="0"><code>'
            f"{escape(source)}</code></pre>{hidden}</details>{outputs}"
        )
    if next(captions, None) is not None:
        raise ValueError(f"Unused figure descriptions for {study.path}")
    body = "".join(parts)
    for chapter_slug, note in NOTES:
        if chapter_slug != slug:
            continue
        link = f'href="{NOTES[slug, note][0]}"'
        if body.count(link) != 1:
            raise ValueError(f"Expected one {link} in {study.path}")
        # Both Maps notebooks point to the same passage and it links back to each.
        target = "sne-ties" if note == "som-ties" else note
        body = body.replace(link, f'id="{note}-reference" href="#{target}-note"')
        if target == note and (slug, note) not in RELATED_NOTES:
            body += companion(slug, note)
    links = "".join(f'<a href="#{anchor}">{escape(title)}</a>' for anchor, title in sections[1:])
    return (
        f'<article id="{slug}"><nav><a href="#contents">↑ Contents</a>'
        f'<a href="#{slug}">{number:02d} &nbsp; {study.name} ↑</a></nav>'
        f'<details class="index"><summary>Sections in this notebook</summary>{links}</details>'
        f'{body}<a class="return" href="#contents">↑ All seven notebooks</a></article>'
    )


def document(title: str, body: str, extra_css: str = "") -> str:
    styles = Path(__file__).with_name("reader.css").read_text()
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'">
<title>{escape(title)}</title><style>{styles}{extra_css}</style></head>
<body><main>{body}</main></body></html>
"""


def build() -> str:
    rows = "".join(
        f'<div><span class="num">{n:02d}</span><a href="#{s.slug}">{s.name}</a>'
        f'<a href="#{s.slug}-{s.section}">{s.question} <i aria-hidden="true">↘</i></a></div>'
        for n, s in enumerate(STUDIES, 1)
    )
    articles = "\n".join(chapter(s, n) for n, s in enumerate(STUDIES, 1))
    related = "".join(companion(*key) for key in NOTES if key in RELATED_NOTES)
    board = svg(ROOT / "boggle/figures/random-board.svg")
    body = f"""<div class="notebooks"><header id="contents">
<div class="mast"><strong>Games</strong><span>Notebook reference</span></div>
<div class="intro"><div><h1>Inside the calculations</h1>
<p>Seven notebooks with their complete code, saved results and figures.</p>
<p class="screen-only">Choose a chapter or jump to an example. Open a code cell to inspect the calculation.</p>
<p class="print-only">This reference follows the original cell order. Code and saved output appear together. Linked source passages follow the relevant notebook or appear in Related studies.</p></div>
<a href="#boggle" aria-label="Read Boggle"><img src="{board}" alt="A path spells traveler on a Boggle board."></a></div>
<nav aria-label="Notebooks" class="list">{rows}</nav>
<p class="fine">The calculations, figures and linked study passages are included.
External references need a connection. Code is for reading only.</p></header>
{articles}
<section class="related-notes" id="related-studies"><h1>Related studies</h1>
<p>Two comparisons linked from the notebooks.</p>{related}</section>
</div>
"""
    return document("Games · Seven notebooks", body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist/notebooks.html")
    target = parser.parse_args().out
    html = build()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html)
    print(target)


if __name__ == "__main__":
    main()
