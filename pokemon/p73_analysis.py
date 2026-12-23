"""Reconstruct narrow births and cache hits before publishing the paired width trial."""

import argparse
import subprocess
from pathlib import Path

import numpy as np

from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic
from pokemon.p53_report import read
from pokemon.p55 import digest
from pokemon.p69_analysis import lengths, top
from pokemon.p71_analysis import contrast
from pokemon.p72_analysis import report
from pokemon.p72_builds import WideRefinement
from pokemon.p73 import NarrowRefinement, cached, exact, learning
from pokemon.scale_audit import verify


def check_panel(row, panel, ids, cache, n):
    screen = panel.startswith("round")
    if not screen:
        verify(set(row[panel]) == set(map(str, ids)), "Panel entrants")
    games = reused = 0
    for i in ids:
        b = row["builds"][i]
        values = b["rank"] if screen else row[panel][str(i)]
        lengths(values, n)
        key = exact(b["team"])
        if key in cache:
            verify(values == cache[key], "Cached outcomes differ")
            reused += n
        else:
            games += sum(min(x + 1, 70) for x in values)
    counts = row["counts"][panel]
    verify(
        counts["starts"] == n * len(ids) - reused
        and counts["reused_starts"] == reused
        and counts["games"] == games
        and 0 <= counts["caps"] <= counts["starts"],
        "Panel accounting",
    )


def replay_wide(row, source, sampler):
    check = dict(i=row["i"], builds=[sampler.preset(source["team"])])
    for stage in range(4):
        for j in sampler.populate(check, stage):
            check["builds"][j]["rank"] = row["builds"][j]["rank"]
    for key in ("builds", "populations", "births"):
        verify(check[key] == row[key], f"Wide replay mismatch in {key}")


def replay(row, wide, sampler):
    builds = row["builds"]
    verify(len(builds) == 61 and builds[0] == wide["builds"][0], "Preset or budget")
    check = dict(i=row["i"], builds=[builds[0]])
    cache = cached(wide, "screen")
    for stage in range(20):
        ids = sampler.populate(check, stage)
        for j in ids:
            check["builds"][j]["rank"] = builds[j]["rank"]
        check_panel(row, f"round-{stage}", ids, cache, 2)
    verify(check["builds"] == builds and check["populations"] == row["populations"], "Birth replay")
    ids = [0, *top(builds, range(1, 61))[:2]]
    check_panel(row, "select", ids, cached(wide, "select"), 3)
    chosen = min(ids, key=lambda i: (-sum(row["select"][str(i)]), i))
    verify(row["winners"] == {"evolved": chosen}, "Selection mismatch")
    check_panel(row, "test", {0, chosen}, cached(wide, "test"), 12)


def score(row, arm="evolved"):
    return row["test"][str(row["winners"][arm])]


def profile(run):
    return {k: v for k, v in run.items() if k not in ("rows", "summary")}


def transfer(rows):
    """Pair each selected build with its own preset at every evaluation stage."""
    pairs = []
    for row in rows:
        j = row["winners"]["evolved"]
        if j == 0:
            continue
        builds = row["builds"]
        pairs.append(
            [
                np.mean(builds[j]["rank"]) - np.mean(builds[0]["rank"]),
                np.mean(row["select"][str(j)]) - np.mean(row["select"]["0"]),
                np.mean(score(row)) - np.mean(row["test"]["0"]),
            ]
        )
    if not pairs:
        return dict(changed=0)
    data = np.asarray(pairs)
    return dict(
        changed=len(pairs),
        stage_gains=data.mean(axis=0).tolist(),
        improved=int(sum(data[:, 2] > 0)),
        tied=int(sum(data[:, 2] == 0)),
        worse=int(sum(data[:, 2] < 0)),
        screen_test_correlation=float(np.corrcoef(data[:, 0], data[:, 2])[0, 1])
        if np.ptp(data[:, 0]) and np.ptp(data[:, 2])
        else None,
    )


def summarize(wide, narrow):
    w, n = wide["rows"], narrow["rows"]
    scores = dict(
        original=[r["test"]["0"] for r in w],
        single=[score(r, "random") for r in w],
        wide=[score(r) for r in w],
        narrow=[score(r) for r in n],
    )
    a = {k: np.asarray(v) for k, v in scores.items()}
    delta = a["wide"] - a["narrow"]
    paired = contrast(delta.mean(axis=0))
    verify(paired == narrow["summary"]["wide_minus_narrow"], "Contrast mismatch")
    curves = {}
    for key, rows in (("wide", w), ("narrow", n)):
        data = [learning(r) for r in rows]
        verify(data == narrow["summary"]["learning_" + key], "Learning curve mismatch")
        curves[key] = {k: float(np.mean([d[k] for d in data])) for k in data[0]}
    return dict(
        runs=dict(wide=profile(wide), narrow=profile(narrow)),
        wider_trial={k: v for k, v in wide["summary"].items() if k != "lineups"},
        means={k: float(v.mean()) for k, v in a.items()},
        wide_minus_narrow=paired,
        screening_gain=curves,
        selected_edits=dict(wide=transfer(w), narrow=transfer(n)),
        by_lineup=[
            dict(
                names=[m["species"] for m in r["builds"][0]["team"]],
                wins={k: v[i] for k, v in scores.items()},
            )
            for i, r in enumerate(w)
        ],
    )


def audit(deps, reference, folder):
    wide = report(reference)
    narrow = read(folder / "raw.json")
    verify(
        read(folder / "status.json")["phase"] == "complete"
        and narrow["reference_sha"] == digest(reference / "raw.json"),
        "Wrong reference or incomplete",
    )
    for panel in ("screen", "select", "test"):
        name = panel + "-panel.json"
        verify(digest(reference / name) == digest(folder / name), "Unmatched opponents")
    root, sim, engine = verified_inputs(deps)
    verify(engine == wide["compiled"] == narrow["compiled"], "Engine mismatch")
    source = read(HERE / "results/p67.json")
    pool = source["species_pool"]
    with subprocess.Popen(
        ["node", str(HERE / "p18_validate.js"), str(sim), str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        wide_sampler = WideRefinement(root, proc, pool)
        sampler = NarrowRefinement(root, proc, pool)
        for i, (w, n, frozen) in enumerate(
            zip(wide["rows"], narrow["rows"], read(folder / "frozen.json"), strict=True)
        ):
            verify(w["i"] == n["i"] == i, "Lineup mismatch")
            before = {k: v for k, v in n.items() if k != "test"}
            before["counts"] = {k: v for k, v in n["counts"].items() if k != "test"}
            verify(before == frozen, "Changed after selection")
            replay_wide(w, source["teams"][i], wide_sampler)
            replay(n, w, sampler)
        verify(dict(wide_sampler.rejected) == wide["rejected"], "Wide rejection drift")
        verify(dict(sampler.rejected) == narrow["rejected"], "Rejection drift")
    for key in ("games", "starts", "reused_starts", "caps"):
        verify(
            sum(c[key] for r in narrow["rows"] for c in r["counts"].values()) == narrow[key],
            "Run totals",
        )
    return summarize(wide, narrow)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("deps", "reference", "folder", "out"):
        cli.add_argument("--" + flag, type=Path, required=True)
    args = cli.parse_args()
    atomic(args.out, audit(args.deps, args.reference, args.folder))
