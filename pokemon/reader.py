"""Build the interactive edition from the compiled paper and available experiment pages."""

import json
import re
from html import escape
from pathlib import Path

from pokemon.gallery_login import atomic
from pokemon.pokemon_types import chart

HERE = Path(__file__).parent
# A single reading order for the contents, section links and adjacent pages.
SECTIONS = (
    (
        "Start with a battle",
        (
            ("story", "Why did Dragonite faint before it could attack?"),
            ("decisions", "Replay a turn to see when Reflect helped"),
            ("moves", "Check which moves a Pokémon can learn"),
            ("radar", "Compare stats before and after training"),
        ),
    ),
    (
        "Choose a team",
        (
            ("trios", "Compare Tower finalists by streak or Silver wins"),
            ("plots", "Should the fastest Pokémon go first? Compare all six orders"),
            ("guide", "Find a team by species and explore player questions"),
            ("finalists", "How far apart were the finalists after changing one move or item?"),
            ("p18", "Did any level 100 trio reach 70 wins in a row?"),
            ("national", "Which third Pokémon helped one fixed pair at levels 60 and 100?"),
            ("challenge", "Compare two orders of the same level 100 team"),
            ("doubles", "Compare two four-member doubles teams on new opponents"),
        ),
    ),
    (
        "Test changes to a team",
        (
            ("wiggle", "Change a move or a nature"),
            ("builds", "Change moves, items and training together"),
            ("rings", "Try one change or several"),
            ("landscape", "Did the top, middle and bottom teams stay apart on new opponents?"),
            ("picks", "Predict which of eight teams will last longest"),
            ("scout", "What if you could see the opponent’s full team before picking yours?"),
            ("retest", "When is a forecast too close to justify a switch?"),
        ),
    ),
    (
        "Build stronger teams",
        (
            ("identity", "Did the same three Pokémon keep winning?"),
            ("mating", "Compare ordinary teams, fresh draws and evolved finalists"),
            ("selection", "Should the next team inherit from a specialist or an all-rounder?"),
            ("validation", "Did the extra team-building rules help against archived winners?"),
            ("next", "Predict a better trio, change a winner or start over?"),
            ("refinement", "Keep improving one team or start over"),
            ("winners", "Which three species kept winning practice together?"),
            ("choices", "Fix the first Pokémon. Which teammates won beside it?"),
            ("neighbors", "Which replacements faced the same opponents?"),
            ("coverage/variables", "Count the setups tried for each species"),
        ),
    ),
    (
        "Change the player or the opponent",
        (
            ("optimizer", "Check whether a different player changes the ranking"),
            ("training", "Compare a trained player with hand-written rules"),
            ("evolution", "Did rules suggested by a language model beat random edits?"),
            ("layers", "Did changing the team and player together help?"),
            ("challengers", "Challenge past winners with new opponents"),
            ("learning", "What should the player remember between turns? A proposed test"),
            ("audit", "How much weight should one dramatic replay carry?"),
        ),
    ),
)
# Experiments inherit a paper section from their directory group. Adding a study
# to SECTIONS updates both directions without changing the manuscript.
SECTION_TOPICS = {
    "Start with a battle": "The 35th trainer",
    "Choose a team": "Should your fastest Pokémon go first?",
    "Test changes to a team": "What to take to a team builder",
    "Build stronger teams": "Can one replacement beat a fresh draw?",
    "Change the player or the opponent": "Whole battles are a different experiment",
}


def topic_anchor(title):
    return title.lower().replace(" ", "-")


CHAPTERS = {
    "Can one replacement beat a fresh draw?": (
        "identity",
        "Compare the winning setups from 40 runs",
    ),
    "Two types change the problem": ("moves", "Look up the attacks one Pokémon can actually learn"),
    "Whole battles are a different experiment": (
        "optimizer",
        "Compare the same teams under different players",
    ),
    "What did the move catalog leave out?": ("moves", "Check a move and its acquisition route"),
    "The 35th trainer": ("story", "Replay the same trainer with a different lead"),
    "Can the best team lose every time?": (
        "decisions#cycle",
        "Inspect the three teams and the matchup matrix",
    ),
    "Should your fastest Pokémon go first?": (
        "plots#leadAdvice",
        "Try each lead and see when the advice backfires",
    ),
    "What to take to a team builder": ("guide", "Look up the best tested lineup for a species"),
}
ALL = {slug for _, entries in SECTIONS for slug, _ in entries}
LEGACY = """<script>
(function(){
 function followBookmark(){
 const target=location.hash;
 if(!target || document.getElementById(target.slice(1)))return;
 const plot=/^#(?:[STEPNHMKR]\\d+|training|selection|neighborhoods|operations|archive|notes)$/.test(target);
 location.replace((plot?'plots':'validation')+'.html'+target);
 }
 addEventListener('hashchange',followBookmark);
 followBookmark();
})();
</script>"""


def data(portraits):
    members = ["Milotic", "Donphan", "Swampert"]
    attacks = ["Electric", "Ice", "Grass", "Fighting", "Ground", "Dark", "Flying", "Poison"]
    types = chart(6)
    rows = {}
    for attack in attacks:
        x, y = (types[attack.lower()].get(t, 1) for t in ("water", "ground"))
        rows[attack] = [x, y, x * y]
    return dict(pictures={n: portraits[n] for n in members}, rows=rows)


def example(inputs):
    cells = []
    for (species, src), types in zip(
        inputs["pictures"].items(), ("Water", "Ground", "Water / Ground"), strict=True
    ):
        cells.append(
            f'<div><img src="{escape(src)}" alt=""><strong>{species}</strong><span>{types}</span><b></b></div>'
        )
    buttons = "".join(
        f'<button type="button" data-hits="{json.dumps(values)}">{k}</button>'
        for k, values in inputs["rows"].items()
    )
    return (
        (HERE / "type_example.html")
        .read_text()
        .replace("__DEFENDERS__", "".join(cells))
        .replace("__ATTACKS__", buttons)
    )


def link(path, title):
    return f'<a href="{escape(path)}">{escape(title)}</a>'


def path(slug):
    page, hashmark, anchor = slug.partition("#")
    return page + ".html" + hashmark + anchor


def contents(available):
    parts = [
        '<h1>Battle studies</h1><p class="subtitle">Pokémon</p>',
        "<p>Choose a question. For a Tower streak, one loss ends the attempt. In an individual battle test, a loss costs only that game. A team can lead one ranking and lose the other.</p>",
    ]
    if "plots" in available:
        parts.append(
            '<p class="reader-related">'
            + link("plots.html#figures", "Browse the figures and download the PDF editions →")
            + "</p>"
        )
    for title, entries in SECTIONS:
        items = []
        for slug, label in entries:
            if slug in available:
                items.append(f"<li>{link(path(slug), label)}</li>")
        if items:
            parts.append(
                f'<h2 id="{topic_anchor(title)}">{title}</h2><ol class="study-list">{"".join(items)}</ol>'
            )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Battle studies · Pokémon</title></head><body><main>'
        + "".join(parts)
        + "</main></body></html>"
    )


def frame(page, slug, available):
    """Wrap a generated document once. Keep simulation scripts and data intact."""
    if 'id="reader-nav"' in page or "<main" not in page:
        return page
    prefix = "../" if "/" in slug else ""
    paper = "index" in available
    links = [
        ("index", "Paper"),
        ("studies", "Studies"),
        ("plots", "Tower"),
        ("guide#questions", "Questions"),
    ]
    nav = "".join(
        f'<a href="{prefix}{path(k)}"'
        + (' aria-current="page"' if k.split("#")[0] == slug else "")
        + f">{label}</a>"
        for k, label in links
        if k.split("#")[0] in available
    )
    pages = [(s, t) for _, group in SECTIONS for s, t in group if s in available]
    previous = following = ""
    for i, (s, _title) in enumerate(pages):
        if s == slug:
            if i:
                k, t = pages[i - 1]
                previous = link(prefix + path(k), "← " + t)
            if i + 1 < len(pages):
                k, t = pages[i + 1]
                following = link(prefix + path(k), t + " →")
            break
    label = next((key for key, group in SECTIONS if slug in dict(group)), "")
    bar = f'<div id="reader-nav" role="navigation" aria-label="Pokémon study">{nav}</div>'
    if label:
        topic = SECTION_TOPICS[label]
        related = link(prefix + "studies.html#" + topic_anchor(label), label)
        back = link(prefix + "index.html#paper-" + topic_anchor(label), topic)
        bar += f'<div class="reader-topic">{related} · {back}</div>'
    original = re.search(r"<header>(.*?)</header>", page, re.S)
    if original:
        jumps = re.findall(r'<a\b[^>]*href="(#[^"]+)"[^>]*>([^<]*)</a>', original[1])
        if jumps:
            bar += '<details class="reader-jumps"><summary>On this page</summary>'
            bar += "".join(link(dest, caption) for dest, caption in jumps) + "</details>"
    if slug == "index" and paper:
        following = link("studies.html", "Explore the battle studies →")
    footer = f'<div id="reader-end">{previous}{following}</div>'
    # Some early generated exports omit body and head tags.
    page = re.sub(
        r"(<body\b[^>]*>)|(?=<(?:header|main)\b)", lambda m: m.group() + bar, page, count=1
    )
    if slug not in {"studies", "index"}:
        footer += """<script>
        (()=>{
          function reveal(){
            const target=document.getElementById(location.hash.slice(1));
            if(!target)return;
            let changed=false;
            for(let e=target.parentElement;e;e=e.parentElement){
              if(e.tagName==="DETAILS"&&!e.open){e.open=true;changed=true}
            }
            if(changed)target.scrollIntoView();
          }
          addEventListener("hashchange",reveal);addEventListener("DOMContentLoaded",reveal);
        })();
        </script>"""
    tail = footer + '<style id="reader-style">' + (HERE / "reader.css").read_text() + "</style>"
    page = page.replace("<main>", f'<main data-study="{slug}">', 1)
    for end in ("</body>", "</html>"):
        if end in page:
            return page.replace(end, tail + end, 1)
    return page + tail


def podium(ranked, images):
    rows = []
    for row in ranked["teams"][:3]:
        faces = "".join(
            f'<span><img alt="" src="{escape(images[m["species"]])}">{escape(m["species"])}</span>'
            for m in row["members"]
        )
        rows.append(f"<div><b>№ {row['rank']}</b>{faces}<b>{row['mean']}</b></div>")
    return (
        '<div class="podium"><div><b>Lv. 50</b><span>Lead</span><span>Second</span><span>Third</span><b>Wins</b></div>'
        + "".join(rows)
        + '</div><a href="trios.html#compare">Compare any two trios on the road to Silver →</a>'
    )


def paper_page(doc, inputs, available):
    """Carry the manuscript and its math through unchanged. Add links at headings."""
    doc = doc.replace('href="index.html"', 'href="papers/index.html"').replace(
        'href="pokemon', 'href="papers/pokemon'
    )
    doc = doc.replace("<body>", "<body><main>", 1).replace("</body>", "</main></body>", 1)
    toc = []

    def chapter(match):
        level, number, title = match.groups()
        slug = "section-" + number.rstrip(".").replace(".", "-")
        toc.append(f'<li class="level-{level}">{link("#" + slug, number + " " + title)}</li>')
        heading = f'<h{level} id="{slug}">{number} {title}</h{level}>'
        if title in CHAPTERS:
            target, caption = CHAPTERS[title]
            if target.split("#")[0] in available:
                heading += (
                    '<div class="reader-related">' + link(path(target), caption + " →") + "</div>"
                )
        for group, entries in SECTIONS:
            if title == SECTION_TOPICS[group] and "studies" in available:
                heading = f'<span id="paper-{topic_anchor(group)}"></span>' + heading
                count = sum(k in available for k, _ in entries)
                if count:
                    jump = link("studies.html#" + topic_anchor(group), group + f" ({count}) →")
                    heading += f'<div class="reader-related">{jump}</div>'
        return heading

    doc = re.sub(r"<h([23])>([\d.]+) ([^<]+)</h[23]>", chapter, doc)
    if not toc or '<p class="subtitle">' not in doc:
        raise ValueError("Expected a numbered Typst study")
    mark = (
        '<details class="reader-toc"><summary>Contents</summary><ol>'
        + "".join(toc)
        + "</ol></details>"
    )
    doc = doc.replace(
        '<p class="subtitle">Pokémon</p>', '<p class="subtitle">Pokémon</p>' + mark, 1
    )
    if "trios" in available:
        doc = doc.replace("</nav>", '<a href="trios.html">Top 50</a></nav>', 1)
    if "plots" in available:
        doc = doc.replace("</nav>", '<a href="plots.html#figures">Figures</a></nav>', 1)
    if "podium" in inputs and "trios" in available:
        # The printed table and the illustrated edition share the same P80 rows.
        position = doc.index("<figure>", doc.index('id="tower-podium"'))
        end = doc.index("</figure>", position) + len("</figure>")
        header = doc[position : doc.index("</figcaption>", position) + len("</figcaption>")]
        doc = doc[:position] + header + inputs["podium"] + "</figure>" + doc[end:]
    start = doc.index("</p>", doc.index("</details>") + len("</details>")) + 4
    # Put the question before the example when the manuscript opens with definitions.
    if doc.startswith("<p>Pick seven attack types", start):
        start = doc.index("</p>", start) + 4
    doc = doc[:start] + example(inputs) + doc[start:]
    if "validation" in available:
        doc = doc.replace("</body>", LEGACY + "</body>", 1)
    return frame(doc, "index", available)


def finish(out, files, images, *, portable=False):
    """Apply the same edition to all registered pages before computing their hashes."""
    pages = {}
    for f in files:
        if f.suffix == ".html" and f.parent.name != "papers":
            slug = f.stem if f.parent == out else "coverage/" + f.stem
            if slug in ALL:
                pages[slug] = f
    available = set(pages) | {"studies", "index"}
    paper = out / "papers/pokemon.html"
    inputs = data(images)
    if out / "trios.json" in files:
        ranked = json.loads((out / "trios.json").read_bytes())
        inputs["podium"] = podium(ranked, images)
    extra = out / "reader-data.json"
    atomic(extra, json.dumps(inputs).encode())
    files.append(extra)
    for slug, f in pages.items():
        page = f.read_text()
        if slug != "coverage/variables":
            target = "plots" if slug in {"choices", "radar", "winners"} else "validation"
            page = page.replace('href="index.html"', f'href="{target}.html"')
        if slug == "story":
            page = page.replace('href="papers/pokemon.html"', 'href="index.html#section-7-3"')
        if portable:
            page = portable_links(page, available)
        atomic(f, frame(page, slug, available).encode())
    catalog = contents(available)
    front = (
        paper_page(paper.read_text(), inputs, available)
        if paper.exists() and (portable or paper in files)
        else frame(catalog, "index", available)
    )
    for slug, body in [("studies", frame(catalog, "studies", available)), ("index", front)]:
        f = out / path(slug)
        atomic(f, body.encode())
        files.append(f)


def portable_links(page, available):
    """Omit links to studies that require a private run archive."""

    def kept(m):
        return m.group() if m[1] in available else ""

    return re.sub(r'<a href="([a-z0-9_-]+)\.html(?:#[^"]*)?">[^<]*</a>', kept, page)
