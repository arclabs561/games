"""Deterministic reading assignments and explicit answer-page visibility."""

from dataclasses import dataclass

SPECIALISTS = ("novice", "mathematician", "player", "illustrator", "editor", "skeptic", "curious")
PERSPECTIVES = ("general", *SPECIALISTS)
VIEWS = ("image", "text", "both", "before", "after")
SUFFIXES = dict(
    general="",
    novice="Read as a newcomer: follow the first example and identify unexplained steps or terms.",
    mathematician="Read as a mathematician: check assumptions, deductions and the scope of claims.",
    player="Read as a player: try a legal move and check whether the rules and examples guide it.",
    illustrator="Read as an illustrator: check diagrams, labels, arrows and their relation to the prose.",
    editor="Which passage could you cut? Name the lines, the cost to the reader and what must survive.",
    skeptic="Why would a player care? Challenge a claim with a legal counterexample or a change of rule.",
    curious="Look for an opportunity to explore. Propose a specific extension, unasked question or shorter proof, grounded in the supplied example. Mark conjectures explicitly.",
)


@dataclass(frozen=True)
class Task:
    sample: int
    perspective: str
    view: str
    suffix: str


def plan(
    samples: int,
    perspectives: tuple[str, ...] = SPECIALISTS,
    views: tuple[str, ...] = ("both",),
) -> list[Task]:
    """Cycle through views within each role, preserving prefixes as samples grow."""
    if samples < 0:
        raise ValueError("samples must be nonnegative")
    for label, selected, allowed in (
        ("perspectives", perspectives, PERSPECTIVES),
        ("views", views, VIEWS),
    ):
        if not selected or len(set(selected)) != len(selected):
            raise ValueError(f"{label} must be nonempty and unique")
        if any(value not in allowed for value in selected):
            raise ValueError(f"unknown {label}")
    return [
        Task(
            sample=i + 1,
            perspective=(role := perspectives[(i // len(views)) % len(perspectives)]),
            view=views[i % len(views)],
            suffix=SUFFIXES[role],
        )
        for i in range(samples)
    ]


def visible_pages(task: Task, pages: list[int], answer_page: int | None) -> list[int]:
    """Hide the answer page and later pages for before readings only."""
    if task.view == "before":
        if answer_page is None:
            raise ValueError("before view requires an answer page")
        return [page for page in pages if page < answer_page]
    return list(pages)
