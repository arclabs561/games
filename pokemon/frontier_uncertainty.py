"""Exploratory sensitivity of five-seed paired comparisons to sign swaps and omissions."""

import itertools
import json
from pathlib import Path

HERE = Path(__file__).parent / "results"


def sensitivity(differences):
    if len(differences) != 5 or any(type(x) is not int or abs(x) > 64 for x in differences):
        raise ValueError("Expected five integer gaps from 64 paired battles")
    observed = abs(sum(differences))
    totals = [
        abs(sum(sign * d for sign, d in zip(signs, differences, strict=True)))
        for signs in itertools.product((-1, 1), repeat=5)
    ]
    omitted = [(sum(differences) - d) / (4 * 64) for d in differences]
    return dict(
        differences=differences,
        mean=sum(differences) / (5 * 64),
        positive=sum(d > 0 for d in differences),
        negative=sum(d < 0 for d in differences),
        zero=differences.count(0),
        sign_p=sum(t >= observed for t in totals) / 32,
        leave_one_out=omitted,
        leave_one_out_range=[min(omitted), max(omitted)],
    )


def holm(rows):
    adjusted = [0.0] * len(rows)
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(rows)), key=lambda i: rows[i])):
        previous = min(1.0, max(previous, (len(rows) - rank) * rows[index]))
        adjusted[index] = previous
    return adjusted


def report():
    p46 = json.loads((HERE / "p46.json").read_bytes())
    p42 = json.loads((HERE / "p42.json").read_bytes())
    generations = []
    for gen in range(1, 5):
        rows = sorted((r for r in p46["rows"] if r["generation"] == gen), key=lambda r: r["seed"])
        if [r["seed"] for r in rows] != list(range(5)):
            raise ValueError("Missing P46 seed")
        gaps = []
        for row in rows:
            if any(len(arm) != 64 for arm in row["outcomes"]):
                raise ValueError("Wrong P46 test panel")
            gaps.append(
                sum(r["win"] for r in row["outcomes"][2])
                - sum(r["win"] for r in row["outcomes"][1])
            )
        generations.append(dict(generation=gen, **sensitivity(gaps)))
    for row, p in zip(generations, holm([r["sign_p"] for r in generations]), strict=True):
        row["holm_p"] = p
    rows = sorted(p42["rows"], key=lambda r: r["seed"])
    if [r["seed"] for r in rows] != list(range(5)):
        raise ValueError("Missing P42 seed")
    return dict(
        p46=generations,
        p42=sensitivity([r["evolved"]["wins"] - r["baseline"]["wins"] for r in rows]),
        notes=[
            "Post hoc sensitivity analysis. All 32 sign assignments are enumerated with inclusive two-sided ties.",
            "Exact enumeration concerns the reference distribution only. Validity assumes independent paired seed differences whose signs are exchangeable under the null.",
            "These algorithms were not randomly assigned to sides. Sign symmetry is an assumption, not a consequence of the experiment.",
            "Holm covers the four P46 generation comparisons. P42 is a separate descriptive sensitivity check.",
            "Five nonzero pairs have minimum two-sided p 0.0625. Zeros make the effective resolution coarser.",
            "Omitting a seed gives a sensitivity range, not a confidence interval. Means are fractions of 64 test games per seed.",
            "No correction here removes simulator error, opponent-pool bias, player limitations or post hoc hypothesis selection.",
        ],
    )


if __name__ == "__main__":
    (HERE / "uncertainty.json").write_text(json.dumps(report(), indent=2) + "\n")
