"""Check assignment coverage, matched views and answer isolation."""

from itertools import product

import pytest

from tools.review_tasks import PERSPECTIVES, SPECIALISTS, VIEWS, plan, visible_pages


def test_default_roles_rotate_with_stable_prefix():
    tasks = plan(15)
    assert tasks[:8] == plan(8)
    assert [task.sample for task in tasks] == list(range(1, 16))
    assert tuple(task.perspective for task in tasks[:7]) == SPECIALISTS
    assert tasks[0].suffix == tasks[7].suffix
    assert len({task.suffix for task in tasks}) == 7
    assert {task.view for task in tasks} == {"both"}


def test_interleaved_views_match_roles_and_cover_every_pair():
    views = ("image", "text", "both")
    tasks = plan(21, SPECIALISTS, views)
    assert {(t.perspective, t.view) for t in tasks} == set(product(SPECIALISTS, views))
    assert tasks == plan(23, SPECIALISTS, views)[:21]
    for i in range(0, 21, 3):
        assert len({t.perspective for t in tasks[i : i + 3]}) == 1
        assert len({t.suffix for t in tasks[i : i + 3]}) == 1


def test_before_excludes_answer_and_every_later_page():
    pages = [5, 1, 3, 7]
    tasks = plan(len(VIEWS), ("novice",), VIEWS)
    for task in tasks:
        assert visible_pages(task, pages, 3) == ([1] if task.view == "before" else pages)
    before = next(t for t in tasks if t.view == "before")
    assert visible_pages(before, pages, 1) == []
    with pytest.raises(ValueError, match="answer page"):
        visible_pages(before, pages, None)
    assert pages == [5, 1, 3, 7]


@pytest.mark.parametrize(
    "count,roles,views",
    [
        (-1, PERSPECTIVES, VIEWS),
        (1, (), VIEWS),
        (1, PERSPECTIVES, ()),
        (1, ("unknown",), VIEWS),
        (1, PERSPECTIVES, ("unknown",)),
        (1, ("novice", "novice"), VIEWS),
        (1, PERSPECTIVES, ("text", "text")),
    ],
)
def test_invalid_plan(count, roles, views):
    with pytest.raises(ValueError):
        plan(count, roles, views)


def test_zero_samples():
    assert plan(0) == []


def test_general_has_no_extra_instructions():
    assert plan(1, ("general",))[0].suffix == ""
