"""Replay equal-budget offspring acquisition on the complete P106 IV cube."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("uniform", "gp")
BUDGET = 16
NOISE = 0.125 + 1e-10
KERNEL = np.array([[0.25 * np.exp(-(i ^ j).bit_count() / 2) for j in range(64)] for i in range(64)])


def posterior(observed, values, candidates):
    """GPML equations 2.25–26, fixed kernel and Gaussian working noise."""
    covariance = KERNEL[np.ix_(observed, observed)] + NOISE * np.eye(len(observed))
    cross = KERNEL[np.ix_(candidates, observed)]
    means = 0.5 + cross @ np.linalg.solve(covariance, np.asarray(values) - 0.5)
    variances = 0.25 - (cross * np.linalg.solve(covariance, cross.T).T).sum(axis=1)
    return means, np.sqrt(np.maximum(variances, 0))


def proposals(parents, observed, rng):
    """Crossover plus one bit mutation; fill a short pool with unseen genotypes."""
    available = set(range(64)) - set(observed)
    result = []
    for _ in range(256):
        a, b = rng.choices(parents, k=2)
        mask = rng.randrange(64)
        child = ((a & mask) | (b & (63 ^ mask))) ^ (1 << rng.randrange(6))
        if child in available and child not in result:
            result.append(child)
        if len(result) == 16:
            break
    if len(result) < 16:
        result.extend(rng.sample(sorted(available - set(result)), 16 - len(result)))
    return result


def search(evaluate, case, split, arm):
    """Only the acquisition oracle can reveal practice scores; no test argument."""
    if arm not in ARMS:
        raise ValueError("Unknown acquisition arm")
    tag = f"P113-{case}-{split}"
    priority = random.Random(tag + "-priority").sample(range(64), 64)
    order = {g: i for i, g in enumerate(priority)}
    observed = random.Random(tag + "-initial").sample(range(64), 4)
    scores = {g: float(evaluate(g)) for g in observed}

    def ranked():
        return sorted(observed, key=lambda g: (-scores[g], order[g]))

    initial = ranked()[0]
    pools = []
    for step in range(BUDGET - 4):
        pool = proposals(ranked()[:4], observed, random.Random(tag + f"-proposal-{step}"))
        pools.append(pool)
        if arm == "uniform":
            chosen = random.Random(tag + f"-acquire-{step}").choice(pool)
        else:
            means, sd = posterior(observed, [scores[g] for g in observed], pool)
            acquisition = dict(zip(pool, means + sd, strict=True))
            chosen = min(pool, key=lambda g: (-acquisition[g], order[g]))
        observed.append(chosen)
        scores[chosen] = float(evaluate(chosen))
    return dict(
        selected=ranked()[0],
        initial=initial,
        acquired=observed,
        practice=[scores[g] for g in observed],
        pools=pools,
    )


def cube(case):
    """P106 stores replicate-major outcomes, with mask increasing within replicate."""
    raw = case["result"]
    if len(raw) != 256 or set(raw) - set("01CD"):
        raise ValueError("Invalid P106 outcome cube")
    return np.array([float(x == "1") for x in raw]).reshape(4, 64)


def estimate(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        raise ValueError("Need independent cases")
    rng = np.random.default_rng(113)
    sampled = values[rng.integers(n, size=(10000, n))].mean(axis=1)
    sd = float(values.std(ddof=1))
    return dict(
        mean=float(values.mean()),
        interval=np.quantile(sampled, [0.025, 0.975]).tolist(),
        n=n,
        sd=sd,
        mde_80=2.8 * sd / n**0.5,
        positive=int((values > 0).sum()),
        negative=int((values < 0).sum()),
        zero=int((values == 0).sum()),
    )


def analyze(source):
    rows: list[dict] = []
    for case in source["cases"]:
        outcomes = cube(case)
        folds = []
        for split in range(2):
            practice = outcomes[2 * split : 2 * split + 2].mean(axis=0)
            test = outcomes[2 * (1 - split) : 2 * (1 - split) + 2].mean(axis=0)
            arms = {
                arm: search(lambda g, practice=practice: practice[g], case["i"], split, arm)
                for arm in ARMS
            }
            # Freeze both choices before revealing test scores.
            for arm in arms.values():
                arm["heldout"] = float(test[arm["selected"]])
                arm["initial_heldout"] = float(test[arm["initial"]])
            folds.append(arms)
        scores = {arm: sum(f[arm]["heldout"] for f in folds) / 2 for arm in ARMS}
        rows.append(
            dict(
                case=case["i"],
                source_run=case["run"],
                folds=folds,
                scores=scores,
                difference=scores["gp"] - scores["uniform"],
            )
        )
    if len({r["case"] for r in rows}) != len(rows):
        raise ValueError("Repeated case identifier")
    primary = estimate([r["difference"] for r in rows])
    return dict(
        experiment="P113",
        status="complete",
        arms=list(ARMS),
        n=len(rows),
        primary=primary,
        summary={a: estimate([r["scores"][a] for r in rows]) for a in ARMS},
        initial=estimate(
            [sum(f["uniform"]["initial_heldout"] for f in r["folds"]) / 2 for r in rows]
        ),
        budget=dict(
            genotypes_per_arm_split=BUDGET,
            practice_outcomes_per_genotype=2,
            splits_per_case=2,
            new_simulations=0,
        ),
        rows=rows,
    )


def article(data):
    p = data["primary"]
    lo, hi = p["interval"]
    return f"""# P113. Can a Gaussian process pick better offspring?

GP-assisted selection changed held-out win probability by {100 * p["mean"]:+.2f}
percentage points versus uniform offspring selection (95% interval
{100 * lo:+.2f} to {100 * hi:+.2f}). This exploratory replay does not establish
equivalence or an advantage outside the sampled matchups.

| Selection | Held-out wins | Evaluated genotypes per split |
| --- | ---: | ---: |
| Initial incumbent, no further search | {100 * data["initial"]["mean"]:.2f}% | 4 |
| Uniform offspring evaluation | {100 * data["summary"]["uniform"]["mean"]:.2f}% | 16 |
| GP-assisted offspring evaluation | {100 * data["summary"]["gp"]["mean"]:.2f}% | 16 |

All {data["n"]} P106 cases remain, including constant outcomes. Both search arms
share four starts and acquire twelve more genotypes from crossover and mutation
proposals. Only the acquisition rule differs; both choose the final genotype by
measured practice wins. Each evaluation reads two recorded practice outcomes.
The initial incumbent is a descriptive baseline with a smaller budget.

Two complementary luck splits swap practice and test replicates. Choices are
frozen before test scores are read. Their differences are averaged within case;
the interval resamples whole cases 10,000 times with seed 113. GP led in
{p["positive"]} cases, trailed in {p["negative"]}, and tied in {p["zero"]}.
The paired case SD is {100 * p["sd"]:.2f} points; the post-run approximate
80%-power detectable difference is {100 * p["mde_80"]:.2f} points.

This is selected-genotype quality, not prediction accuracy. The Gaussian
process uses a fixed Hamming kernel and Gaussian working noise. Its uncertainty
is an acquisition heuristic: correlated binary outcomes do not satisfy the
independent Gaussian-noise model. Parameters were not tuned on this replay.

The source cube was already public and analyzed. Test luck is hidden from each
search, but opponents are shared between practice and test. These hypothetical
IV changes do not establish obtainable specimens, new-trainer performance,
whole-team optimization or longer Tower streaks. Cases are sampled independently
conditional on the fixed P101 roster. No new battles were simulated.

The [plan](../../experiments/plans/P113.md), [records](p113.json), and
[P106 source](p106.json) retain the recipe, inputs, proposals and selections.
Rebuild with `OPENBLAS_NUM_THREADS=1 uv run python -m pokemon.p113`.

[Rasmussen and Williams, chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf)
gives the posterior equations. [Gaier, Asteroth and Mouret](https://arxiv.org/abs/1806.05865)
motivates surrogate-assisted search; this replay does not reproduce their
algorithm.
"""


def build():
    path = HERE / "results/p106.json"
    raw = path.read_bytes()
    data = analyze(json.loads(raw))
    data["source"] = dict(
        path="pokemon/results/p106.json",
        sha256=hashlib.sha256(raw).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        plan_sha256=hashlib.sha256(
            (HERE.parent / "experiments/plans/P113.md").read_bytes()
        ).hexdigest(),
    )
    return data


if __name__ == "__main__":
    result = build()
    (HERE / "results/p113.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    (HERE / "results/p113.md").write_text(article(result))
    print(json.dumps(result["primary"]))
