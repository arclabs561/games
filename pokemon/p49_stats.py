"""Paired P49 estimates, preserving whole searches as the resampling unit."""

import numpy as np


def contrast(units, generation):
    """Integer half-points across ten games avoid ambiguous permutation ties."""
    units = np.asarray(units, dtype=np.int64)
    delta = units / 20
    draws = np.random.default_rng(49).integers(64, size=(10000, 64))
    flips = np.random.default_rng(490 + generation).choice([-1, 1], size=(49999, 64))
    p = (1 + int((np.abs(flips @ units) >= abs(units.sum())).sum())) / 50000
    return dict(
        gain=float(delta.mean()),
        interval=np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        p=p,
        better=int((units > 0).sum()),
        equal=int((units == 0).sum()),
        worse=int((units < 0).sum()),
        iqm=float(np.sort(delta)[16:48].mean()),
        spread=[float(delta.min()), float(delta.max())],
        seeds=delta.tolist(),
    )


def summarize(rows, champions):
    """Return champion scores and paired challenger improvements for four generations."""
    if len(rows) != 256 or [(r["generation"], r["seed"]) for r in rows] != [
        (g, s) for g in range(1, 5) for s in range(64)
    ]:
        raise ValueError("Require all 256 ordered generation/search pairs")
    if len(champions) != 4 or any(len(c) != 5 for c in champions):
        raise ValueError("Require five frozen champions per generation")
    results = []
    for g in range(1, 5):
        block = rows[(g - 1) * 64 : g * 64]
        raw = np.asarray([r["results"] for r in block])
        if raw.shape != (64, 3, 4, 5, 2) or not np.isin(raw, ["W", "L", "D", "C"]).all():
            raise ValueError("Invalid outcome shape or symbol")
        points = np.where(raw == "W", 2, np.where(raw == "L", 0, 1))
        per_seed = points.mean(axis=(3, 4)) / 2
        effect = contrast((points[:, 1, 0] - points[:, 2, 0]).sum(axis=(1, 2)), g)
        pilot = contrast((points[:, 2, 1] - points[:, 2, 0]).sum(axis=(1, 2)), g)
        results.append(
            dict(
                generation=g,
                champions=[
                    dict(team=t, scores=(points[:, :, :, i].mean(axis=(0, 3)) / 2).tolist())
                    for i, t in enumerate(champions[g - 1])
                ],
                scores=per_seed.mean(axis=0).tolist(),
                effect=effect,
                pilot=pilot,
                draws=int((raw == "D").sum()),
                caps=int((raw == "C").sum()),
                outcome_counts={
                    k: (raw == k).sum(axis=(0, 3, 4)).tolist() for k in ["W", "L", "D", "C"]
                },
                challenger_gains=(per_seed[:, 1] - per_seed[:, 2]).mean(axis=0).tolist(),
                examples=[
                    dict(
                        seed=r["seed"],
                        team=r["team"],
                        opponent=r["opponent"],
                        static=r["static"],
                        founder=r["founder"],
                        scores=s.tolist(),
                    )
                    for r, s in zip(block, per_seed, strict=True)
                ],
            )
        )
    previous = 0.0
    for rank, r in enumerate(sorted(results, key=lambda r: r["effect"]["p"])):
        effect = r["effect"]
        previous = min(1.0, max(previous, (4 - rank) * effect["p"]))
        effect["holm"] = previous
        effect["advance"] = effect["gain"] >= 0.05 and effect["interval"][0] > 0 and previous < 0.05
    return results
