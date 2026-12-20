"""Collect every game's open questions into OPEN.md at the repository root.

    python3 tools/open_questions.py           # rewrites OPEN.md
    python3 tools/open_questions.py --check   # exits 1 if OPEN.md is not what it would write

Look in top-level folders with a README.md, skipping the book and support directories.
A game's open questions are the top-level bullets under any
heading named "Open questions", "Questions open" or "Questions left open", up to the
next heading of the same or a higher level. A mention of open cases elsewhere in a heading
does not make its bullets questions. Each question
gets one status, assigned from its text by the first rule that matches:

1. **blocked on data**: it asks for data the repository does not have, such as a list of real
   screens, a card list, a running copy of a game, an experiment with people, or a source
   with clear terms.
2. **blocked on compute**: it names a search or a run that was too large, such as a disk-backed
   search, larger budgets, or more training steps.
3. **partly answered**: it reports a partial result, such as a bound, a reported count that was
   not checked, or a case that was settled while others were not.
4. **open**: anything else.

The rules read words, not meaning, so a status is a guide for choosing work, not a finding.
Standard library only.
"""

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import urljoin

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "OPEN.md"
NOT_GAMES = {"book", "experiments", "tools", "tests"}

RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "blocked on data",
        re.compile(
            r"list of real|card list|running copy|with people|than with embedding|"
            r"source with clear terms|matchup table is an image|evaluation service|"
            r"real screens|a list of|tournament decks|not measurements",
            re.IGNORECASE,
        ),
    ),
    (
        "blocked on compute",
        re.compile(
            r"disk-backed|larger budgets|more steps|\b16 GB\b|hours an arm|"
            r"was started and cancelled|not enough to decide|more training",
            re.IGNORECASE,
        ),
    ),
    (
        "partly answered",
        re.compile(
            r"\breports\b|not checked|it was not|allows at most|found \d+|only \d+ reaches|"
            r"worked out only|tried counting|only the simulated|remainders rule out|"
            r"the free-order game|is the hardest|have not been tried|has not been checked|"
            r"the source comments",
            re.IGNORECASE,
        ),
    ),
]
STATUSES = [name for name, _ in RULES] + ["open"]


def status(question: str) -> str:
    """The status of one question, by the first rule whose words it contains."""
    for name, pattern in RULES:
        if pattern.search(question):
            return name
    return "open"


def heading(line: str) -> tuple[int, str] | None:
    """The level and text of a Markdown heading, or None."""
    m = re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
    return (len(m[1]), m[2]) if m else None


def is_open_heading(text: str) -> bool:
    return re.fullmatch(r"open questions|questions (?:left )?open", text, re.IGNORECASE) is not None


def open_questions(readme: str) -> list[str]:
    """The top-level bullets under every open-questions heading, each joined into one line."""
    questions: list[str] = []
    level = None  # the level of the open section we are in, if any
    in_code = False
    current: list[str] | None = None

    def flush() -> None:
        nonlocal current
        if current:
            # HTML comments, such as the paper-only cross-references of shared sections, are
            # hidden on GitHub, so they are left out here too
            questions.append(re.sub(r"\s*<!--.*?-->", "", " ".join(current)))
        current = None

    for line in readme.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        h = None if in_code else heading(line)
        if h:
            if level is not None and h[0] <= level:
                flush()
                level = None
            if level is None and is_open_heading(h[1]):
                level = h[0]
            continue
        if level is None or in_code:
            continue
        if line.startswith(("- ", "* ")):
            flush()
            current = [line[2:].strip()]
        elif current is not None and line.startswith("  ") and line.strip():
            current.append(line.strip())
        elif not line.strip():
            continue
        else:
            flush()  # a paragraph ends the list item
    flush()
    return questions


def games(root: Path = ROOT) -> list[Path]:
    """Game folders with a README.md, in alphabetical order."""
    return sorted(
        p.parent
        for p in root.glob("*/README.md")
        if p.parent.name not in NOT_GAMES and not p.parent.name.startswith(".")
    )


def title(readme: str, folder: str) -> str:
    """The README's first heading, or the folder name."""
    for line in readme.splitlines():
        h = heading(line)
        if h and h[0] == 1:
            return h[1]
    return folder


def cell(text: str) -> str:
    """Text safe inside a Markdown table cell."""
    return text.replace("|", "\\|")


def root_links(question: str, folder: str) -> str:
    """Rebase inline Markdown links from a game's README to the root index."""

    def rebase(match: re.Match[str]) -> str:
        target = match["target"]
        if (
            target is None
            or target.startswith("/")
            or re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target)
        ):
            return match[0]
        destination = urljoin(f"/{folder}/README.md", target).lstrip("/")
        return f"]({destination}"

    # Leave inline code alone. A link title, when present, follows the destination.
    return re.sub(r"`+[^`]*`+|\]\((?P<target>[^\s)]+)", rebase, question)


def render(root: Path = ROOT) -> str:
    rows: list[tuple[str, str, str, str]] = []
    without: list[str] = []
    for folder in games(root):
        readme = (folder / "README.md").read_text(encoding="utf-8")
        qs = open_questions(readme)
        name = title(readme, folder.name)
        if not qs:
            without.append(f"[{name}]({folder.name}/README.md)")
        for q in qs:
            rows.append((folder.name, name, root_links(q, folder.name), status(q)))
    counts = {s: sum(r[3] == s for r in rows) for s in STATUSES}
    lines = [
        "# Open questions",
        "",
        f"{len(rows)} open questions from {len(games(root)) - len(without)} games' READMEs, "
        "collected by `tools/open_questions.py`. Edit the READMEs, not this file, then run "
        "`python3 tools/open_questions.py`; a test checks that this file is current.",
        "",
        "Each status comes from the question's wording, by the rules in the script's docstring. "
        "It guides the choice of what to work on next and is not itself a finding.",
        "",
        "| Status | Questions |",
        "|---|---:|",
        *(f"| {s} | {counts[s]} |" for s in STATUSES),
        "",
    ]
    if without:
        lines += [f"No open-questions section: {', '.join(without)}.", ""]
    lines += ["| Game | Question | Status |", "|---|---|---|"]
    for folder, name, q, s in rows:
        lines.append(f"| [{cell(name)}]({folder}/README.md) | {cell(q)} | {s} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with OPEN.md, write nothing")
    args = parser.parse_args(argv)
    text = render()
    if args.check:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print("OPEN.md is current" if same else "OPEN.md is out of date")
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
