"""Make a self-contained puzzle book from the same questions GitHub displays."""

import re
from html import escape
from pathlib import Path

from tools.read_notebooks import ROOT, document, excerpt, markdown, svg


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


def study_passage(target: str, slug: str) -> str:
    """Carry the linked section with the answer, even without a checkout."""
    path, _, anchor = target.partition("#")
    source = (ROOT / path).read_text()
    for section in re.split(r"(?m)(?=^#+ )", source)[1:]:
        title, _, body = section.partition("\n")
        title = title.lstrip("# ")
        if not anchor or anchor == re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-"):
            if not body.strip():
                break
            return excerpt(body, path, slug)
    raise ValueError(f"Missing or empty study section in {target}")


def group(source: str) -> tuple[str, str]:
    """Each group returns to contents after its last question."""
    intro, *entries = source.split("\n## ")
    title, subtitle = intro.strip().removeprefix("# ").split("\n\n")
    index = []
    pages = []
    for entry in entries:
        game, text = entry.strip().split("\n\n### ", 1)
        question, text = text.split("\n\n", 1)
        challenge, rest = text.split("<details>\n<summary>Hint</summary>")
        hint, rest = rest.split("</details>\n\n<details>\n<summary>Answer</summary>")
        answer, link = rest.removesuffix("</details>").strip().rsplit("\n\n", 1)
        path = re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", link)
        if not path:
            raise ValueError(f"Missing study in {game}")
        label, target = path.groups()
        slug = target.split("/")[0]
        game, question = escape(game), escape(question)
        index.append((slug, game, question))
        pages.append(
            f'<article id="{slug}" tabindex="-1">'
            f'<div class="eyebrow">{game}</div><h1>{question}</h1>'
            f"{passage(challenge, slug)}"
            f'<details class="hint"><summary>Hint</summary>{passage(hint, slug)}</details>'
            f'<details class="answer"><summary>Answer</summary>{passage(answer, slug)}'
            f'<details class="study"><summary>{escape(label)}</summary>'
            f"{study_passage(target, slug)}</details></details>"
        )
    items = "".join(
        f'<li><a href="#{slug}"><b>{game}</b><span>{question}</span></a></li>'
        for slug, game, question in index
    )
    contents = f"<h2>{escape(title)}</h2><p>{escape(subtitle)}</p><ol>{items}</ol>"
    for i in range(len(pages)):
        back, prev, _ = index[i - 1] if i else ("contents", "Contents", "")
        forward, nxt, _ = index[i + 1] if i + 1 < len(pages) else ("contents", "Contents", "")
        pages[i] += (
            f'<footer><a href="#{back}">← {prev}</a>'
            f"<span>{i + 1} / {len(pages)}</span>"
            f'<a href="#{forward}">{nxt} →</a></footer></article>'
        )
    return contents, "".join(pages)


def build() -> str:
    source = (ROOT / "QUESTIONS.md").read_text()
    puzzles, examples = source.split("\n# Worked examples\n")
    first, problems = group(puzzles)
    more, notes = group("# Worked examples\n" + examples)
    title = "Game questions"
    head = (
        f'<div class="book"><div class="spine"><a href="#">{title}</a>'
        '<a href="#contents">Contents</a></div>'
    )
    contents = f'<section id="contents" tabindex="-1">{first}{more}</section>'
    return document(
        title,
        head + contents + problems + notes + "</div>",
        Path(__file__).with_suffix(".css").read_text(),
    )


if __name__ == "__main__":
    target = ROOT / "dist/questions.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(build())
    print(target)
