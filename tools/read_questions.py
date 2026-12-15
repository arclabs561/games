"""Make a self-contained puzzle book from the same questions GitHub displays."""

import re
from html import escape
from pathlib import Path

from tools.read_notebooks import ROOT, document, markdown, svg


def illustration(slug: str, block: str) -> str:
    """Use the actual rows in the plain-text diagram for the typeset version."""
    lines = block.splitlines()
    if slug in ("erase", "egyptian_ratscrew"):
        hands = []
        for line in lines:
            label, values = re.split(r"\s{2,}", line.strip(), maxsplit=1)
            cards = " ".join(f"<b>{v}</b>" for v in values.split())
            hands.append(f"<figure><span>{cards}</span><figcaption>{label}</figcaption></figure>")
        return '<div class="deal">' + "".join(hands) + "</div>"
    if slug == "freecell":
        squares = []
        for rank in block.split():
            kind = "red" if rank[-1] in "♥♦" else "black"
            squares.append(f'<span class="{kind}">{rank if rank != "·" else ""}</span>')
        return '<div class="columns">' + "".join(squares) + "</div>"
    if slug in ("mastermind", "boggle"):
        return (
            '<div class="tiles">' + "".join(f"<b>{word}</b>" for word in block.split()) + "</div>"
        )
    if slug == "drive_ya_nuts":
        rows = []
        for line in lines:
            letter, *sides = line.split()
            numbers = "".join(f"<span>{n}</span>" for n in sides)
            rows.append(f"<div><b>{letter}</b>{numbers}</div>")
        return '<div class="nuts">' + "".join(rows) + "</div>"
    return f"<pre>{block}</pre>"


def passage(source: str, slug: str) -> str:
    body = markdown(source, slug, [])
    body = re.sub(
        r'<pre><code class="language-text">(.*?)</code></pre>',
        lambda m: illustration(slug, m[1]),
        body,
        flags=re.S,
    )
    return re.sub(
        r'src="([\w-]+/figures/[\w.-]+\.svg)"',
        lambda m: f'src="{svg(ROOT / m[1])}"',
        body,
    )


def build() -> str:
    intro, *entries = (ROOT / "QUESTIONS.md").read_text().split("\n## ")
    title, subtitle = intro.strip().split("\n\n")
    title = title.removeprefix("# ")
    index = []
    pages = []
    for entry in entries:
        game, text = entry.strip().split("\n\n### ", 1)
        question, text = text.split("\n\n", 1)
        challenge, rest = text.split("<details>\n<summary>Hint</summary>")
        hint, rest = rest.split("</details>\n\n<details>\n<summary>Answer</summary>")
        # The repository edition links directly to the study. The portable edition
        # needs only the self-contained answer and any public sources within it.
        answer, link = rest.removesuffix("</details>").strip().rsplit("\n\n", 1)
        path = re.fullmatch(r"\[[^\]]+\]\(([^)]+)\)", link)
        if not path or not (ROOT / path[1].split("#")[0]).is_file():
            raise ValueError(f"Missing study in {game}")
        slug = path[1].split("/")[0]
        game, question = escape(game), escape(question)
        index.append((slug, game, question))
        pages.append(
            f'<article id="{slug}" tabindex="-1">'
            f'<div class="eyebrow">{game}</div><h1>{question}</h1>'
            f"{passage(challenge, slug)}"
            f'<details class="hint"><summary>Hint</summary>{passage(hint, slug)}</details>'
            f'<details class="answer"><summary>Answer</summary>{passage(answer, slug)}</details>'
        )
    items = "".join(
        f'<li><a href="#{slug}"><b>{game}</b><span>{question}</span></a></li>'
        for slug, game, question in index
    )
    contents = (
        '<section id="contents" tabindex="-1"><h1><span class="screen">All questions</span>'
        f'<span class="print">{escape(title)}</span></h1>'
        f"<p>{escape(subtitle)}</p><ol>{items}</ol></section>"
    )
    for i in range(len(pages)):
        back, prev, _ = index[i - 1] if i else ("contents", "All questions", "")
        forward, nxt, _ = index[i + 1] if i + 1 < len(pages) else ("contents", "All questions", "")
        pages[i] += (
            f'<footer><a href="#{back}">← {prev}</a>'
            f"<span>{i + 1} / {len(pages)}</span>"
            f'<a href="#{forward}">{nxt} →</a></footer></article>'
        )
    head = (
        f'<div class="book"><div class="spine"><a href="#{index[0][0]}">{escape(title)}</a>'
        '<a href="#contents">Contents</a></div>'
    )
    return document(
        title,
        head + contents + "".join(pages) + "</div>",
        Path(__file__).with_suffix(".css").read_text(),
    )


if __name__ == "__main__":
    target = ROOT / "dist/questions.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build())
    print(target)
