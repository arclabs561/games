"""Formulas in the papers keep a function's argument out of its subscript."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def swallowed(source: str) -> list[str]:
    """Subscripts and superscripts that take the argument after them. Typst reads `$R_c(n)$` as
    R with subscript c(n). The space in `$R_c (n)$` keeps (n) on the line."""
    formulas = re.findall(r"(?<!\\)\$((?:\\.|[^$\\])*)\$", source)
    return [m for f in formulas for m in re.findall(r"\w*[_^][A-Za-z]+\([^)]*\)", f)]


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("$R_c(n)$", ["R_c(n)"]),
        ("$H_pi(T)$", ["H_pi(T)"]),
        ("$R_c (n)$", []),
        ("$V_(h-1) (S)$ and $log_10(2)$", []),
        ("#let a_b(c) = 1", []),
    ],
)
def test_the_check_tells_the_two_spellings_apart(source, found):
    assert swallowed(source) == found


def test_no_paper_hides_an_argument_in_a_subscript():
    names = subprocess.run(
        ["git", "ls-files", "*.typ"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert names
    bad = {n: hits for n in names if (hits := swallowed((ROOT / n).read_text()))}
    assert not bad
