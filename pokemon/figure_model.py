"""Data shared by the web and paper editions of a Frontier figure."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Row:
    label: str
    value: float
    text: str
    start: float | None = None
    interval: tuple[float, float] | None = None
    dots: list[float] | None = None


@dataclass(frozen=True)
class Panel:
    heading: str
    rows: list[Row]
    lo: float = 0
    hi: float = 100
    unit: str = "%"
    key: str = ""
    reference: float | None = None

    def __post_init__(self):
        if not self.rows or not isfinite(self.hi - self.lo) or self.hi <= self.lo:
            raise ValueError(f"Empty plot or invalid limits in {self.heading}")
        for row in self.rows:
            if row.interval and row.interval[1] < row.interval[0]:
                raise ValueError(f"Reversed interval in {row.label}")
            points = (
                row.value,
                row.start,
                self.reference,
                *(row.interval or ()),
                *(row.dots or ()),
            )
            if any(x is not None and not self.lo <= x <= self.hi for x in points):
                raise ValueError(f"Point outside {self.heading} scale in {row.label}")
            if (
                row.start is None
                and row.dots is None
                and not row.interval
                and not self.lo <= 0 <= self.hi
            ):
                raise ValueError(f"Bar needs a zero baseline in {self.heading}")


@dataclass(frozen=True)
class Matrix:
    heading: str
    columns: list[str]
    cells: list[list[str]]
    fractions: list[list[float]] | None = None

    def __post_init__(self):
        if not self.cells or any(len(r) != len(self.columns) for r in self.cells):
            raise ValueError("Unaligned matrix")
        if self.fractions is not None:
            for row, values in zip(self.cells, self.fractions, strict=True):
                if len(values) != len(row) - 1 or not all(0 <= x <= 1 for x in values):
                    raise ValueError("Invalid normalized values")


@dataclass(frozen=True)
class Figure:
    title: str
    panels: Sequence[Panel | Matrix]
    caption: str
