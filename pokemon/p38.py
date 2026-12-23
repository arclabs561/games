"""Test the value of knowing an opponent separately from fixed Tower leads."""

import argparse
import json
import signal
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from pokemon.overnight import HERE, atomic, revision
from pokemon.p18 import Fleet
from pokemon.p18_builds import Builds
from pokemon.p20 import ladder
from pokemon.p20_tower import Tower
from pokemon.p25 import evaluate
from pokemon.p31_gp import pool
from pokemon.p35 import expected, panel
from pokemon.p35_model import Design
from pokemon.p36 import family
from pokemon.p37 import design
from pokemon.scale_audit import verify


def orders(t):
    return [t, [t[1], t[0], t[2]], [t[2], t[1], t[0]]]


def candidates(box, used, *, prefix="P38", groups=64):
    previous = json.loads((HERE / "results/p37.json").read_bytes())
    used.update(family(r["team"]) for r in previous["rows"])
    used.update(family(t) for g in previous["disagreement"]["picks"] for t in g["teams"])
    teams = []
    for i in range(1, 17):
        for t in pool(box, f"{prefix}-{i}")[::8]:
            if family(t) in used:
                continue
            used.add(family(t))
            teams.extend(orders(t))
            if len(teams) == groups * 12:
                verify(all(box.valid(teams)), "entry")
                return teams
    raise ValueError("Insufficient teams")


def field(tower, prefix, per_round=32):
    return [
        dict(
            ladder(tower, i, prefix=prefix)[7 * (3 + i // per_round) + i % per_round % 6],
            ladder=True,
        )
        for i in range(4 * per_round)
    ]


def predictor(folder, fit, sim):
    data, y, types, used = design(folder, sim)
    verify(
        data.vec.get_feature_names_out().tolist()
        == json.loads((fit / "vocabulary.json").read_bytes()),
        "features",
    )
    stats = json.loads((HERE / "results/p37.json").read_bytes())["training"]["diagnostics"][
        "opponents"
    ]
    weights = []
    for row in stats:
        w = np.load(fit / f"opponents-{row['seed']}.npy")
        np.testing.assert_allclose(data.compute(w, "opponents", y)[0], row["loss"], rtol=1e-10)
        weights.append(w)

    def predict(entries, foes, rounds):
        ids = [(i, j, k) for i in range(len(entries)) for j, k in enumerate(rounds)]
        x = Design(entries, foes, types, ids, data.vec)
        return np.stack(
            [x.compute(w, "opponents").reshape(len(entries), len(foes)) for w in weights]
        )

    return predict, used


def plan(folder, fit, root, sim, out):
    predict, used = predictor(folder, fit, sim)
    with Builds(sim, 100) as box:
        teams = candidates(box, used)
    tower = Tower(root, 100)
    test = field(tower, "P38-scout")
    blind = field(tower, "P38-blind")

    raw = predict(
        teams, [e["rival"] for e in test + blind], [3 + i % 128 // 32 for i in range(256)]
    ).reshape(5, 64, 4, 3, 256)
    known = raw[:, :, :, :, :128]
    prior = raw[:, :, :, :, 128:].reshape(5, 64, 4, 3, 4, 32).mean(axis=-1)
    fixed = [t for i in range(64) for t in teams[i * 12 : i * 12 + 3]]
    practice = panel(tower, "P38-practice")
    probs = predict(fixed, practice, [i % 70 // 7 for i in range(len(practice))]).reshape(
        5, 64, 3, 24, 70
    )
    means = expected(probs.mean(axis=0))
    frozen = dict(
        teams=teams[::3],
        foes=test,
        known=known.mean(axis=0).tolist(),
        prior=prior.mean(axis=0).tolist(),
        scout=known.mean(axis=0)[:, :, 0, :].argmax(axis=1).tolist(),
        blind=prior.mean(axis=0)[:, :, 0, :].argmax(axis=1).tolist(),
        individualScout=known[:, :, :, 0, :].argmax(axis=2).tolist(),
        individualBlind=prior[:, :, :, 0, :].argmax(axis=2).tolist(),
        forecast=means.tolist(),
        lead=means.argmax(axis=1).tolist(),
        individualLead=expected(probs).argmax(axis=2).tolist(),
    )
    atomic(out / "frozen.json", frozen)
    return frozen, teams, fixed


def paired(delta, strata):
    a = np.asarray(delta, dtype=float)
    n, m = a.shape
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(100):
        means = a[rng.integers(n, size=(100, n))].mean(axis=1)
        ids = rng.integers(m // strata, size=(100, strata, m // strata)) + np.arange(strata)[
            None, :, None
        ] * (m // strata)
        draws.extend(np.take_along_axis(means, ids.reshape(100, m), axis=1).mean(axis=1))
    return dict(
        difference=float(a.mean()),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        detectable=float(2.8 * np.std(draws, ddof=1)),
        iqm=float(np.sort(a.mean(axis=1))[n // 4 : -n // 4].mean()),
        gained=int((a > 0).sum()),
        lost=int((a < 0).sum()),
        same=int((a == 0).sum()),
    )


def pick(outcomes, picks):
    return np.take_along_axis(outcomes, np.asarray(picks)[:, None, :], axis=1)[:, 0, :]


def compare(outcomes, prior, known):
    before = pick(outcomes, prior)
    after = pick(outcomes, known)
    return dict(
        before=int(before.sum()),
        after=int(after.sum()),
        n=before.size,
        changed=int((prior != known).sum()),
        **paired(after - before, 4),
    )


def summarize(d):
    y = np.array(d["wins"], dtype=int)
    lengths = np.array(d["lengths"], dtype=int)
    verify(y.shape == (64, 4, 3, 128) and lengths.shape == (64, 3, 32), "shape")
    prior = np.repeat(np.array(d["prior"]), 32, axis=-1)
    known = np.array(d["known"])
    a = prior[:, :, 0].argmax(axis=1)
    b = known[:, :, 0].argmax(axis=1)
    verify(
        a.tolist() == np.repeat(d["blind"], 32, axis=1).tolist() and b.tolist() == d["scout"],
        "scouting choice",
    )
    primary = compare(y[:, :, 0], a, b)
    primary["rounds"] = [
        [int(pick(y[:, :, 0], p).reshape(64, 4, 32)[:, i].sum()) for p in [a, b]] for i in range(4)
    ]
    primary["fits"] = [
        float((pick(y[:, :, 0], new) - pick(y[:, :, 0], np.repeat(old, 32, axis=1))).mean())
        for old, new in zip(d["individualBlind"], d["individualScout"], strict=True)
    ]
    errors = []
    for p in (prior, known):
        p = p.clip(1e-12, 1 - 1e-12)
        errors.append(
            dict(
                brier=float(np.mean((p - y) ** 2)),
                logLoss=float(-np.log(np.where(y, p, 1 - p)).mean()),
            )
        )
    lead = compare(y[:, 0], prior[:, 0].argmax(axis=1), known[:, 0].argmax(axis=1))
    chosen = np.array(d["forecast"]).argmax(axis=1)
    verify(chosen.tolist() == d["lead"], "fixed choice")
    old = lengths[:, 0]
    new = lengths[np.arange(64), chosen]
    fixed = dict(
        means=[float(x.mean()) for x in (old, new)],
        silver=[int((x >= 35).sum()) for x in (old, new)],
        changed=int((chosen != 0).sum()),
        fits=[float((lengths[np.arange(64), v] - old).mean()) for v in d["individualLead"]],
        **paired(new - old, 1),
    )
    return dict(primary=primary, errors=errors, leadOnly=lead, fixed=fixed)


def run(folder, fit, root, sim, out):
    start = time.monotonic()
    out.mkdir()
    frozen, teams, fixed = plan(folder, fit, root, sim, out)
    print("frozen", time.monotonic() - start, flush=True)
    wins = []
    with ExitStack() as stack:
        fleet = Fleet(stack, sim, out, 15)
        for i in range(64):
            rows = fleet.play(
                ["P38", i], [(t, None) for t in teams[i * 12 : i * 12 + 12]], frozen["foes"]
            )
            wins.append(np.array([[r[0] for r in row] for row in rows]).reshape(4, 3, 128).tolist())
            atomic(out / "progress.json", dict(groups=i + 1, games=fleet.games))
        verify(fleet.games == 98304, "panel")
    print("scout complete", time.monotonic() - start, flush=True)
    target = out / "streak"
    target.mkdir()
    evaluate(
        root, sim, target, [dict(team=t) for t in fixed], "P38-streak", 32, lambda r: r, workers=15
    )
    saved = json.loads((target / "results.json").read_bytes())
    verify(saved["games"] + fleet.games <= 528384, "budget")
    d = dict(
        frozen,
        wins=wins,
        lengths=np.array([r["lengths"] for r in saved["rows"]]).reshape(64, 3, 32).tolist(),
        games=fleet.games + saved["games"],
        caps=[fleet.caps, saved["caps"]],
        revision=revision(HERE),
        engine=saved["engine"],
        seconds=time.monotonic() - start,
    )
    atomic(out / "results.json", dict(d, **summarize(d)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "fit", "root", "sim", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    args = cli.parse_args()

    def stop(*_):
        raise TimeoutError("P38 deadline")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(1200)
    run(args.folder, args.fit, args.root, args.sim, args.out)
