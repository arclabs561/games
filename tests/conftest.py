"""Settings every test needs before it imports a game."""

import os
from pathlib import Path

import pytest

# macOS defaults to a window backend, whose text measurements move SVG labels by a few
# hundredths of a point. The committed figures are drawn with Agg, as on Linux.
# An explicit MPLBACKEND still wins, and subprocesses inherit this one.
os.environ.setdefault("MPLBACKEND", "Agg")


def pytest_runtest_setup(item):
    """The PDFs are build outputs, so a fresh checkout has none for these tests to read.
    CI's papers job builds them and sets REQUIRE_PDFS, and then a missing one is a failure."""
    built = Path(__file__).parent.parent / "book/Games-Phone.pdf"
    if item.get_closest_marker("pdf") and not built.exists() and "REQUIRE_PDFS" not in os.environ:
        pytest.skip("run `just book` to build the PDFs")
