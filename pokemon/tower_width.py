"""P6. Joint player and trio search under equal candidate budgets."""

import argparse
import json
import random
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from pokemon.dome import NATURES, SHOWDOWN_COMMIT, STATS, panels, revision, seed
from pokemon.emerald_pool import pool
from pokemon.tower import HERE, POLICIES, interval, opponents, streaks

BUDGETS = (128, 512, 1024, 2048)
WIDTHS = (16, 64, 256, 1024, 0)
N = 6
SIX_WIDTHS = (16, 64, 0)
SIX_BUDGETS = (32, 64, 128)


def catalog(sim, root):
    routes = pool(root, 50)
    mons = {}
    for name in sorted(routes):
        rng = random.Random("specimen-P6-" + name)
        ivs = {s: rng.randrange(32) for s in STATS}
        evs: dict[str, int] = {k: 0 for k in STATS}
        evs.update(hp=128, atk=128, spa=128, spe=124)
        mons[name] = dict(
            species=name, level=50, item="", nature=rng.choice(NATURES), ivs=ivs, evs=evs
        )
    data = json.loads(
        subprocess.check_output(
            ["node", str(HERE / "dome.js"), str(sim.resolve())],
            input=json.dumps(dict(emerald=mons, root=str(root.resolve()))) + "\n",
            text=True,
            timeout=20,
        )
    )
    for n in ("Cascoon", "Silcoon"):
        routes[n]["source"] = "Wurmple evolved at level 7 with retained moves"
        routes[n]["evolution_route"] = ["Wurmple", n]
        routes[n]["minimum_level"] = 7
    if len(routes) != 209 or set(routes) != set(data["sets"]):
        raise ValueError("Incomplete single-save set catalog", data["excluded"])
    if data["excluded"]:
        raise ValueError(data["excluded"])
    data["routes"] = routes
    return data


def field(details, singles=False):
    rng = random.Random("singles-P7" if singles else "tower-P6")
    prior = {frozenset(t) for group in (*panels(), *opponents().values()) for t in group}
    names = sorted(n for n, x in details.items() if sum(x["base"].values()) >= 420)
    teams = []
    size = 28 if singles else 14
    while len(teams) < size + 56:
        trio = rng.sample(names, 6 if singles else 3)
        if frozenset(trio) not in prior:
            teams.append(trio)
            prior.add(frozenset(trio))
    return {"selection": teams[:size], "test": teams[size:]}


def plan(names, width, s, singles=False):
    """Yield batches. Only earlier scores can affect a batch of proposals."""
    slots = 6 if singles else 3
    budget = max(SIX_BUDGETS if singles else BUDGETS)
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


def select(names, evaluate, singles=False):
    trials = []
    for width in SIX_WIDTHS if singles else WIDTHS:
        for s in range(1, 6):
            search = plan(names, width, s, singles)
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
            for size in SIX_BUDGETS if singles else BUDGETS:
                key, wins = max(records[:size], key=lambda x: x[1])
                checkpoints.append(dict(size=size, team=key[:-1], player=key[-1], wins=wins))
            trials.append(dict(width=width, seed=s, checkpoints=checkpoints, records=records))
            print(width, s, "complete", flush=True)
    return trials


def run(sim, root, out, singles=False):
    launch = revision(HERE)
    namespace = "singles-P7" if singles else "tower-P6"
    start = time.perf_counter()
    if (
        revision(sim) != SHOWDOWN_COMMIT
        or revision(root) != "6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516"
    ):
        raise ValueError("Unexpected source")
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status"
    status.write_text("running")
    data = catalog(sim, root)
    panel = field(data["details"], singles)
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
            if total + len(pending) * len(fixtures) > (56280 if singles else 722400):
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

        trials = select(names, evaluate, singles)
        (out / "frozen.json").write_text(json.dumps(trials))
        finalists = [c for t in trials for c in t["checkpoints"]]
        evaluate([(*c["team"], c["player"]) for c in finalists], "test")
        for c in finalists:
            c["test"] = streaks(cache["test", (*c["team"], c["player"])])
        for proc in processes:
            assert proc.stdin
            proc.stdin.close()
            if proc.wait(timeout=5):
                raise RuntimeError("Worker failed")
    narrow = [t["checkpoints"][-1] for t in trials if t["width"] == 16]
    wide = [t["checkpoints"][-1] for t in trials if t["width"] == (64 if singles else 1024)]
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
        source=revision(root),
        battles=total,
        capped=caps,
        panels=panel,
        trials=trials,
        interval=ci,
        seconds=time.perf_counter() - start,
        **data,
    )
    (out / "width.json").write_text(json.dumps(result, indent=2) + "\n")
    status.write_text(f"completed {total} games")
    print(total, caps, result["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["--sim", "--root", "--out"]:
        p.add_argument(arg, type=Path, required=True)
    p.add_argument("--singles", action="store_true")
    args = p.parse_args()
    signal.alarm(240 if args.singles else 600)
    run(args.sim, args.root, args.out, args.singles)
