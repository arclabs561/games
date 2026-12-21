"""P8. Exploratory blind entry and species-preview one-on-one battles."""

import argparse
import json
import random
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from pokemon.dome import SHOWDOWN_COMMIT, panels, revision, seed
from pokemon.tower import HERE, POLICIES, interval, opponents, streaks

BUDGETS = (32, 64, 128)
WIDTHS = (16, 64, 0)
N = 6


def field(details):
    rng = random.Random("duel-P8")
    from pokemon.tower_width import field as previous_field

    prior = {
        frozenset(t)
        for group in (*panels(), *opponents().values(), *previous_field(details).values())
        for t in group
    }
    names = sorted(n for n, x in details.items() if sum(x["base"].values()) >= 420)
    teams = []
    while len(teams) < 84:
        trio = rng.sample(names, 3)
        if frozenset(trio) not in prior:
            teams.append(trio)
            prior.add(frozenset(trio))
    return {"selection": teams[:28], "test": teams[28:]}


def plan(names, width, s):
    """Yield batches. Only earlier scores can affect a batch of proposals."""
    slots = 3
    budget = max(BUDGETS)
    rng = random.Random(s)
    seen = set()
    archive = []

    def draw():
        while True:
            item = (*rng.sample(names, slots), rng.choice(POLICIES))
            if item not in seen:
                return item

    while len(seen) < budget:
        batch = []
        parents = sorted(archive, key=lambda x: -x[1])[: width // 2]
        for j in range(width or budget):
            if not parents:
                candidate = draw()
            else:
                p = parents[j // 2][0]
                for _ in range(8):
                    team = list(p[:slots])
                    policy = p[slots]
                    op = rng.randrange(4)
                    if op < 2:
                        for k in rng.sample(range(slots), op + 1):
                            team[k] = rng.choice(
                                [n for n in names if n not in p[:slots] and n not in team]
                            )
                    elif op == 2:
                        a, b = rng.sample(range(slots), 2)
                        team[a], team[b] = team[b], team[a]
                    else:
                        policy = rng.choice([v for v in POLICIES if v != policy])
                    candidate = (*team, policy)
                    if candidate not in seen:
                        break
                else:
                    candidate = draw()
            seen.add(candidate)
            batch.append(candidate)
        scores = yield batch
        archive.extend(zip(batch, scores, strict=True))


def select(names, evaluate):
    trials = []
    for width in WIDTHS:
        for s in range(1, 6):
            search = plan(names, width, s)
            batch = next(search)
            records = []
            while True:
                scores = evaluate(batch, "selection")
                records.extend(zip(batch, scores, strict=True))
                try:
                    batch = search.send(scores)
                except StopIteration:
                    break
            checkpoints = []
            for size in BUDGETS:
                key, wins = max(records[:size], key=lambda x: x[1])
                checkpoints.append(dict(size=size, team=key[:-1], player=key[-1], wins=wins))
            trials.append(dict(width=width, seed=s, checkpoints=checkpoints, records=records))
            print(width, s, "complete", flush=True)
    return trials


def run(sim, out):
    launch = revision(HERE)
    namespace = "duel-P8"
    start = time.perf_counter()
    if revision(sim) != SHOWDOWN_COMMIT:
        raise ValueError("Unexpected simulator source")
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status"
    status.write_text("running")
    archived = json.loads((HERE / "results/width.json").read_text())
    data = {k: archived[k] for k in ("sets", "details", "routes", "provenance", "excluded")}
    if len(data["sets"]) != 209 or data["excluded"]:
        raise ValueError("Incomplete P6 catalog")
    panel = field(data["details"])
    names = sorted(data["sets"])
    cache = {}
    total = caps = 0
    with ExitStack() as stack:
        processes = [
            stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "dome.js"), str(sim.resolve())],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            for _ in range(N)
        ]
        workers = stack.enter_context(ThreadPoolExecutor(N))
        trace = stack.enter_context((out / "trace.jsonl").open("x"))

        def ask(proc, msg):
            assert proc.stdin and proc.stdout
            print(json.dumps(msg, separators=(",", ":")), file=proc.stdin, flush=True)
            return json.loads(proc.stdout.readline())

        for proc in processes:
            if ask(proc, dict(expanded=data["sets"])) != len(names):
                raise ValueError("Worker initialization failed")

        def evaluate(batch, split):
            nonlocal total, caps
            pending = list(dict.fromkeys(k for k in batch if (split, k) not in cache))
            fixtures = panel[split]
            if total + len(pending) * len(fixtures) > 73892:
                raise ValueError("Game cap")
            for offset in range(0, len(pending), N * 12):
                chunk = pending[offset : offset + N * 12]
                tasks = []
                for j, proc in enumerate(processes):
                    items = chunk[j::N]
                    if not items:
                        continue
                    jobs = [
                        dict(
                            duel=True,
                            team=k[:-1],
                            foe=t,
                            policy=k[-1],
                            flip=i % 2,
                            seed=seed(f"{namespace}-{split}-{i}"),
                        )
                        for k in items
                        for i, t in enumerate(fixtures)
                    ]
                    tasks.append((items, workers.submit(ask, proc, jobs)))
                for items, task in tasks:
                    outcomes = task.result()
                    if len(outcomes) != len(items) * len(fixtures):
                        raise ValueError("Incomplete batch")
                    total += len(outcomes)
                    caps += sum(b["capped"] for b in outcomes)
                    for j, k in enumerate(items):
                        games = outcomes[j * len(fixtures) : (j + 1) * len(fixtures)]
                        print(json.dumps([split, k, games], separators=(",", ":")), file=trace)
                        cache[split, k] = [b["win"] for b in games]
                status.write_text(f"running {total} games {time.perf_counter() - start:.1f} s")
            return [sum(cache[split, k]) for k in batch]

        blind_keys = [(name, policy) for name in names for policy in POLICIES]
        blind_scores = evaluate(blind_keys, "selection")
        blind_key, blind_wins = max(zip(blind_keys, blind_scores, strict=True), key=lambda x: x[1])
        blind = dict(team=blind_key[:-1], player=blind_key[-1], wins=blind_wins)
        trials = select(names, evaluate)
        (out / "frozen.json").write_text(json.dumps(dict(blind=blind, trials=trials)))
        finalists = [blind] + [c for t in trials for c in t["checkpoints"]]
        evaluate([(*c["team"], c["player"]) for c in finalists], "test")
        for c in finalists:
            c["test"] = streaks(cache["test", (*c["team"], c["player"])])
        for proc in processes:
            assert proc.stdin
            proc.stdin.close()
            if proc.wait(timeout=5):
                raise RuntimeError("Worker failed")
    narrow = [t["checkpoints"][-1] for t in trials if t["width"] == 16]
    wide = [t["checkpoints"][-1] for t in trials if t["width"] == 64]
    ci = interval(
        [
            dict(test=dict(selected_chosen=w["test"], founder_base=n["test"]))
            for w, n in zip(wide, narrow, strict=True)
        ]
    )
    for t in trials:
        del t["records"]
    result = dict(
        revision=launch,
        sim=SHOWDOWN_COMMIT,
        source=archived["source"],
        catalog_revision=archived["revision"],
        blind=blind,
        battles=total,
        capped=caps,
        panels=panel,
        trials=trials,
        interval=ci,
        seconds=time.perf_counter() - start,
        **data,
    )
    (out / "duel.json").write_text(json.dumps(result, indent=2) + "\n")
    status.write_text(f"completed {total} games")
    print(total, caps, result["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["--sim", "--out"]:
        p.add_argument(arg, type=Path, required=True)
    args = p.parse_args()
    signal.alarm(180)
    run(args.sim, args.out)
