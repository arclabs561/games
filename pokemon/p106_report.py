"""Audit full factorial IV outcomes and estimate cross-replicate Walsh energy."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon import p106
from pokemon.overnight import HERE, atomic
from pokemon.scale_audit import verify
from pokemon.stat_goals import STATS


def basis():
    """Rows are genotypes, columns are subsets; high IV has sign +1."""
    return np.array(
        [
            [(-1) ** ((subset & (63 ^ mask)).bit_count()) for subset in range(64)]
            for mask in range(64)
        ],
        dtype=float,
    )


def coefficients(outcomes):
    return np.asarray(outcomes, dtype=float) @ basis() / 64


def cross_energy(coefs):
    """Unbiased conditional squared means from independent replicate products."""
    a = np.asarray(coefs, dtype=float)
    r = a.shape[-2]
    verify(r > 1, "Need independent replicates")
    return (a.sum(axis=-2) ** 2 - (a * a).sum(axis=-2)) / (r * (r - 1))


def audit(outcomes, coefs):
    """Reconstruct explicitly using products, independent of the basis builder."""
    y = np.asarray(outcomes, dtype=float)
    rec = np.zeros_like(y)
    for mask in range(64):
        for subset in range(64):
            sign = 1
            for j in range(6):
                if subset & (1 << j):
                    sign *= 1 if mask & (1 << j) else -1
            rec[..., mask] += coefs[..., subset] * sign
    error = float(np.max(np.abs(rec - y)))
    parseval = float(np.max(np.abs((y * y).mean(axis=-1) - (coefs * coefs).sum(axis=-1))))
    verify(error < 1e-12 and parseval < 1e-12, "Walsh audit failed")
    return dict(reconstruction_max_error=error, parseval_max_error=parseval)


def analyze(raw):
    y = np.array([[int(c == "1") for c in row] for row in raw], dtype=float).reshape(-1, 4, 64)
    n = len(y)
    verify(n > 1, "Insufficient cases")
    c = coefficients(y)
    checks = audit(y, c)
    energy = cross_energy(c)
    mean = c.mean(axis=1)
    rng = np.random.default_rng(106)
    sample = rng.integers(0, n, (10000, n))

    def estimate(values):
        x = np.asarray(values, dtype=float)
        return dict(
            mean=float(x.mean()),
            interval=np.quantile(x[sample].mean(axis=1), [0.025, 0.975]).tolist(),
            sd=float(x.std(ddof=1)),
            mde_80=float(2.8 * x.std(ddof=1) / n**0.5),
        )

    def term(mask):
        return dict(
            mask=mask,
            stats=[s for j, s in enumerate(STATS) if mask & (1 << j)],
            coefficient=estimate(mean[:, mask]),
            energy=estimate(energy[:, mask]),
        )

    orders = np.array([i.bit_count() for i in range(64)])
    groups = {"1": orders == 1, "2": orders == 2, "3plus": orders >= 3}
    grouped = {k: energy[:, keep].sum(axis=-1) for k, keep in groups.items()}
    energies = {
        k: dict(
            **estimate(grouped[k]),
            naive=float((c[..., keep] ** 2).sum(axis=-1).mean()),
            terms=int(keep.sum()),
        )
        for k, keep in groups.items()
    }
    summary = dict(
        n=n,
        games=int(y.size),
        replicates=4,
        genotypes=64,
        all_low=estimate(y[..., 0].mean(axis=1)),
        all_high=estimate(y[..., 63].mean(axis=1)),
        high_minus_low=estimate((y[..., 63] - y[..., 0]).mean(axis=1)),
        constant_observed_cases=int((y.min(axis=(1, 2)) == y.max(axis=(1, 2))).sum()),
        varying_within_any_replicate_cases=int((y.min(axis=2) != y.max(axis=2)).any(axis=1).sum()),
    )
    return dict(
        summary=summary,
        audit=checks,
        main_effects=[
            dict(**term(1 << j), high_minus_low=estimate(2 * mean[:, 1 << j])) for j in range(6)
        ],
        pairs=[term(m) for m in range(64) if m.bit_count() == 2],
        energy=energies,
        contrasts={
            "interaction_minus_additive": estimate(grouped["2"] + grouped["3plus"] - grouped["1"]),
            "higher_minus_pairwise": estimate(grouped["3plus"] - grouped["2"]),
        },
    )


def report(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    meta, complete = read("manifest.json"), read("complete.json")
    verify(complete["identity"] == p106.stamp(meta), "Manifest mismatch")
    verify(
        len(complete["checks"]) == p106.N and complete["games"] == 256 * p106.N, "Incomplete run"
    )
    cases: list[dict] = []
    for i, checksum in enumerate(complete["checks"]):
        saved = read(f"case-{i:03}.json")
        item = saved["item"]
        verify(saved["sha256"] == checksum == p106.stamp(item), "Case digest")
        row = item["row"]
        verify(
            row["i"] == i and item["input"] == p106.stamp([complete["identity"], row]),
            "Case identity",
        )
        result = item["result"]
        verify(len(result) == 256 and set(result) <= set("01CD"), "Raw outcomes")
        games = p106.jobs(row)
        for r in range(4):
            block = games[r * 64 : (r + 1) * 64]
            verify(
                len({str(g["seed"]) for g in block}) == 1
                and len({g["aiSeed"] for g in block}) == 1,
                "Unpaired luck",
            )
            for mask, game in enumerate(block):
                for j, mon in enumerate(game["team"]):
                    orig = row["team"][j]
                    verify(dict(mon, ivs=orig["ivs"]) == orig, "Changed non-IV traits")
                    if j == row["slot"]:
                        verify(
                            mon["ivs"]
                            == {s: 31 if mask & (1 << k) else 3 for k, s in enumerate(STATS)},
                            "IV coding",
                        )
                        verify(all(v % 4 == 3 for v in mon["ivs"].values()), "Hidden Power changed")
                    else:
                        verify(mon == orig, "Changed teammate")
        cases.append(dict(**row, result=result, statuses=dict(Counter(result))))
    result = analyze([c["result"] for c in cases])
    result.update(
        experiment="P106",
        metadata=meta,
        status="complete",
        execution=read("status.json"),
        stats=list(STATS),
        low=3,
        high=31,
        bootstrap=dict(unit="case", draws=10000, seed=106, coverage="pointwise 95% percentile"),
        statuses=dict(Counter("".join(c["result"] for c in cases))),
        cases=cases,
        limitations=[
            "Hypothetical IV probes, not an attainable roster or optimized team.",
            "Fixed P101 empirical field and P70 policy; fresh healthy single battles only.",
            "Cross-replicate estimates can be negative; no truncation or individual discovery claim.",
            "No pilot power estimate was preregistered; reported mde_80 values are post-run sensitivity summaries, not prospective power.",
            "Quantitative genetics analogy only; no biological inference.",
        ],
        source="https://pmc.ncbi.nlm.nih.gov/articles/PMC5986866/",
    )
    atomic(HERE / "results/p106.json", result)
    text = [
        "# P106. Six IVs changed together",
        "",
        f"{p106.N} fresh matchups; 64 hypothetical IV vectors; four paired luck replicates each.",
        "",
        "IVs are 3 or 31, preserving Hidden Power. Other traits and opposing teams stay fixed.",
        "",
        "Cross-replicate Walsh energy estimates expected outcome variation, with within-seed noise removed in expectation. Negative estimates remain negative. Intervals bootstrap whole cases and are pointwise, not adjusted for multiple comparisons.",
        "",
        "| Order | Expected-response energy | 95% interval | Naive noisy energy |",
        "| --- | ---: | --- | ---: |",
    ]
    for k, e in result["energy"].items():
        text.append(
            f"| {k} | {e['mean']:.6f} | {e['interval'][0]:.6f} to {e['interval'][1]:.6f} | {e['naive']:.6f} |"
        )
    d = result["summary"]["high_minus_low"]
    text += [
        "",
        f"All-high minus all-low win probability: {100 * d['mean']:.2f} percentage points (95% interval {100 * d['interval'][0]:.2f} to {100 * d['interval'][1]:.2f}).",
        "",
        f"The post-run 80%-power sensitivity approximation for that endpoint is {100 * d['mde_80']:.2f} percentage points. No pilot power estimate was preregistered; this is not an equivalence result.",
        "",
        "All six signed main effects, all 15 pairs, paired energy contrasts, raw outcomes, case statuses, source hashes and reconstruction/Parseval checks are in [p106.json](p106.json).",
        "",
        "This is an exploratory game response surface, not a trained or optimal team, a streak estimate, an attainable roster, or a biological finding.",
        "",
        "The [Walsh decomposition reference](https://pmc.ncbi.nlm.nih.gov/articles/PMC5986866/) motivates separating interaction orders. Reproduce with `python -m pokemon.p106_report RUN_FOLDER`; the run is specified in [P106](../../experiments/plans/P106.md).",
        "",
    ]
    (HERE / "results/p106.md").write_text("\n".join(text))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
