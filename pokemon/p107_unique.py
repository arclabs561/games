"""Exploratory P107 replay with one tie position per unique complete team."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

from pokemon import p101, p107
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, atomic, revision
from pokemon.p41 import Guard
from pokemon.p55 import digest
from pokemon.p101_play import Judge
from pokemon.p101_selection import rank


def winner(teams, scores, tag):
    """Rank each distinct complete team once; duplicates must agree on scores."""
    unique = {}
    for i, team in enumerate(teams):
        key = p101.fingerprint(team)
        if key in unique:
            if scores[str(unique[key])] != scores[str(i)]:
                raise ValueError("Duplicate team has inconsistent scores")
        else:
            unique[key] = i
    return rank(list(unique.values()), scores, tag)[0]


class ReplayMatches(p101.Matches):
    """Read verified original records before writing any new sidecar matches."""

    source: Path
    replay_only: bool

    def play(self, job):
        old = self.source / f"{job[0]}.json"
        if old.exists():
            saved = json.loads(old.read_text())
            if saved["job"] != job[0] or saved["sha256"] != p101.fingerprint(saved["records"]):
                raise ValueError("Invalid original cache record")
            p101.streak(saved["records"])
            return saved["records"]
        if self.replay_only and not (self.out / f"{job[0]}.json").exists():
            raise ValueError("Report recovery cannot simulate missing records")
        return super().play(job)


def run(deps, source, out, *, resume=False):
    start = time.time()
    if out.exists() and not resume:
        raise ValueError("Expected a fresh sidecar directory")
    out.mkdir(parents=True, exist_ok=resume)
    (out / "matches").mkdir(exist_ok=resume)
    old = json.loads((source / "raw.json").read_text())
    frozen = json.loads((source / "frozen.json").read_text())
    schedules = json.loads((source / "schedules.json").read_text())
    root, _, engine = verified_inputs(deps)
    assert engine == old["engine"]
    assert all(digest(HERE / f) == h for f, h in old["files"].items())
    rows = deepcopy(old["rows"])
    changed = []
    work = []
    for record, row in zip(frozen, rows, strict=True):
        for arm in p107.ARMS:
            chosen = winner(record[arm]["teams"], record[arm]["practice"], record["tag"] + "-tie")
            prior = record[arm]["winner"]
            row[arm]["winner"] = chosen
            if p101.fingerprint(record[arm]["teams"][chosen]) == p101.fingerprint(
                record[arm]["teams"][prior]
            ):
                continue
            changed.append(dict(run=row["run"], entry=row["entry"], arm=arm, old=prior, new=chosen))
            work.extend(
                (record[arm]["teams"][chosen], panel, "p70")
                for panel in schedules["test"][record["tag"]]
            )
    if len(work) > 16:
        raise ValueError("Amendment attempt cap exceeded")
    manifest = dict(
        revision=revision(HERE),
        source_sha256=digest(source / "raw.json"),
        code_sha256=digest(Path(__file__)),
        changed=changed,
        started=start,
    )
    if resume:
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["source_sha256"] == digest(source / "raw.json")
        assert manifest["changed"] == changed
        start = manifest["started"]
    else:
        atomic(out / "manifest.json", manifest)
    prior = [m for game in schedule(Streak(root), "P107-prior", 70, True) for m in game["rival"]]
    with ExitStack() as stack:
        judges = [Judge(deps, prior) for _ in range(6)]
        for judge in judges:
            stack.callback(judge.close)
        executor = stack.enter_context(ThreadPoolExecutor(6))
        guard = Guard([j.process for j in judges], out, 240 - (time.time() - start))
        stack.callback(guard.close)
        matches = ReplayMatches(
            out / "matches", guard, judges, executor, p101.fingerprint([old["files"], engine])
        )
        matches.source = source / "matches"
        matches.replay_only = resume
        values = iter(map(p101.streak, matches.batch(work)))
        by_pair = {(r["run"], r["entry"]): r for r in rows}
        for change in changed:
            by_pair[change["run"], change["entry"]][change["arm"]]["test"] = [
                next(values) for _ in range(4)
            ]
        assert next(values, None) is None
        actual = len(list((out / "matches").glob("*.json")))
        result = dict(
            plan="P107-unique",
            status="complete",
            exploratory=True,
            primary=p107.summarize(rows),
            original=p107.summarize(old["rows"]),
            rows=rows,
            recovery_revision=revision(HERE) if resume else None,
            requested=matches.requested,
            unique=len(matches.jobs),
            new_simulations=actual,
            cached_unique=len(matches.jobs) - actual,
            wall=time.time() - start,
            dollars=0,
            **manifest,
        )
        atomic(out / "raw.json", result)
        report(result)


def report(result):
    atomic(HERE / "results/p107-unique.json", result)
    p = result["primary"]
    text = f"""# P107: unique-team tie replay (exploratory)

Counting each distinct complete team once in practice ties changed four selected
teams across the two arms. Re-evaluating those teams on the original held-out
schedules gives expanded minus positional **{p["mean"]:.2f} wins** (95% original-run
cluster bootstrap **{p["interval"][0]:.2f} to {p["interval"][1]:.2f}**).
Original estimate: {result["original"]["mean"]:.2f}; original interval:
{result["original"]["interval"]}. The advancement gate {"passed" if p["advance"] else "did not pass"}.

All 264 pairs remain in the estimate, grouped by eight original runs. This is
exploratory because opponents were reused after inspecting the original result.
It is not an independent confirmation or an equivalence test. The correction
removes duplicate fallback positions; it does not change either mating pool.

Requested replay streaks: {result["requested"]}; unique inputs: {result["unique"]};
verified cached inputs: {result["cached_unique"]}; new simulations: {result["new_simulations"]}.
Runtime: {result["wall"]:.1f} seconds, six workers, $0. Full scores and changed
selections are in [p107-unique.json](p107-unique.json). The original study remains
unchanged. The reusable `pokemon.p107_unique.winner` checks duplicate scores
and returns the selected original position among unique complete teams.
"""
    (HERE / "results/p107-unique.md").write_text(text)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--resume", action="store_true", help="Recover a report from complete cached records only"
    )
    args = cli.parse_args()
    run(args.deps, args.source, args.out, resume=args.resume)
