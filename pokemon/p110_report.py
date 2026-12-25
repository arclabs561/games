"""P110's planned tests and tables: python -m pokemon.p110_report RUN"""

import json
import sys
from pathlib import Path

import numpy as np

DRAWS = 20000


def paired(gap: np.ndarray, rng) -> dict:
    """Mean gap with a bootstrap interval and a sign-flip p value over its rows."""
    means = gap[rng.integers(0, len(gap), (DRAWS, len(gap)))].mean(1)
    flips = (rng.choice([-1, 1], (DRAWS, len(gap))) * gap).mean(1)
    p = (1 + (abs(flips) >= abs(gap.mean()) - 1e-12).sum()) / (DRAWS + 1)
    low, high = np.quantile(means, [0.025, 0.975])
    return dict(gap=gap.mean(), low=low, high=high, p=p, n=len(gap))


def holm(tests: dict) -> None:
    worst = 0.0
    for k, name in enumerate(sorted(tests, key=lambda n: tests[n]["p"])):
        worst = max(worst, min(1, tests[name]["p"] * (len(tests) - k)))
        tests[name]["holm"] = worst


def hand(rates: dict) -> str:
    """The better of our own teams on these same battles, which favours it."""
    ours = [n for n in rates if n not in ("swift", "anyone") and "/" not in n]
    return max(ours, key=lambda n: np.mean(rates[n]))


def main() -> None:
    report = json.loads((Path(sys.argv[1]) / "test.json").read_text())
    rng, tests, other = np.random.default_rng(110), {}, {}
    for g, r in report.items():
        x = {n: np.array(v) for n, v in r["rates"]["evolved/swift"].items()}
        tests[f"{g}: evolved team over our own"] = paired(x["swift"] - x[hand(x)], rng)
        run = {
            m: np.array([v.mean() for n, v in x.items() if n.startswith(m + "/")])
            for m in ("knockout", "random", "mixed")
        }
        tests[f"{g}: knockout over random"] = paired(run["knockout"] - run["random"], rng)
        other[f"{g}: mixed over knockout"] = paired(run["mixed"] - run["knockout"], rng)
        y = {n: np.array(v) for n, v in r["rates"]["human/swift"].items()}
        h = {m: np.array([v.mean() for n, v in y.items() if n.startswith(m + "/")]) for m in run}
        other[f"{g}: knockout over random, human field"] = paired(h["knockout"] - h["random"], rng)
        print(f"\n{g}: win rate by field and player; our own team in brackets is the better one")
        for name in ("swift", "anyone"):
            print(" ", name, r["teams"][name])
        for cell, v in r["rates"].items():
            own = hand(v)
            gap = paired(np.array(v["swift"]) - np.array(v[own]), rng)
            if cell != "evolved/swift":
                other[f"{g}: evolved team over our own, {cell}"] = gap
            shown = {n: f"{100 * np.mean(v[n]):.1f}" for n in ("swift", "anyone", own)}
            print(f"  {cell:18} {shown}")
        print("  runs, evolved field:", {m: f"{100 * v.mean():.1f}" for m, v in run.items()})
        print("  runs, human field:  ", {m: f"{100 * v.mean():.1f}" for m, v in h.items()})
    holm(tests)
    for title, rows in (("planned tests", tests), ("not tested, shown only", other)):
        print(f"\n{title}")
        for n, t in rows.items():
            tail = f" p {t['p']:.4f} Holm {t['holm']:.4f}" if "holm" in t else ""
            print(
                f"  {n}: {100 * t['gap']:+.1f} [{100 * t['low']:+.1f}, {100 * t['high']:+.1f}] n {t['n']}{tail}"
            )


if __name__ == "__main__":
    main()
