"""P9. Budgeted, paired races for level 50 Tower singles on one local host."""

import argparse
import gzip
import json
import os
import random
import signal
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from pokemon.dome import SHOWDOWN_COMMIT, STATS, panels, revision, seed
from pokemon.overnight_view import publish
from pokemon.stat_goals import compile_goals
from pokemon.tower import HERE, POLICIES, opponents

ITEMS = ("", "Sitrus Berry", "Lum Berry", "Leftovers", "Choice Band", "Shell Bell")
ROUNDS = (15, 31, 62, 125)
CAP = 8182000
WORKERS = 12
TM = {
    "THUNDERBOLT": "Thunderbolt",
    "ICE_BEAM": "Ice Beam",
    "FLAMETHROWER": "Flamethrower",
    "PSYCHIC": "Psychic",
}
GOALS = [
    [("atk", None), ("spe", None), ("hp", None)],
    [("spa", None), ("spe", None), ("hp", None)],
    [("hp", None), ("def", None), ("spd", None)],
    [("hp", None), ("spd", None), ("def", None)],
    [("spe", 121), ("atk", None), ("hp", None)],
    [("spe", 121), ("spa", None), ("hp", None)],
    [("atk", None), ("hp", None), ("spd", None)],
    [("spa", None), ("hp", None), ("def", None)],
]


def dump(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def atomic(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(dump(value) + "\n")
    tmp.replace(path)


def stamp(epoch):
    return datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="seconds")


class Box:
    def __init__(self, root, ecology=False):
        self.policies = (*POLICIES, "tactical-safe", "tactical-bold") if ecology else POLICIES
        d = json.loads((HERE / "results/width.json").read_text())
        if revision(root) != d["source"]:
            raise ValueError("Wrong Emerald revision")
        self.stock = d["sets"]
        self.trained = lru_cache(maxsize=30000)(self.train)
        self.info = d["details"]
        self.names = sorted(self.stock)
        self.known = [
            (*r["checkpoints"][-1]["team"], r["checkpoints"][-1]["player"]) for r in d["trials"]
        ]
        self.available = {}
        source = (root / "src/data/pokemon/tmhm_learnsets.h").read_text()
        for n in self.names:
            table = source.split("[SPECIES_" + n.upper() + "]", 1)[1].split("} }", 1)[0]
            eligible = [
                v
                for k, v in TM.items()
                if f".{k} = TRUE" in table and v not in self.stock[n]["moves"]
            ]
            self.available[n] = ["", *eligible]
        self.leads = [n for n in self.names if sum(self.info[n]["base"].values()) >= 500]
        self.opps = [n for n in self.names if sum(self.info[n]["base"].values()) >= 420]
        old = json.loads((HERE / "results/duel.json").read_text())
        self.blocked = {
            frozenset(t)
            for group in (
                *panels(),
                *opponents().values(),
                *d["panels"].values(),
                *old["panels"].values(),
            )
            for t in group
        }

    def sample(self, rng, count):
        seen = set()
        while len(seen) < count:
            team = rng.sample(self.opps, 3)
            if len(seen) % 2 == 0 and team[0] not in self.leads:
                continue
            key = frozenset(team)
            if key not in self.blocked and key not in seen:
                seen.add(key)
                yield team

    def train(self, n, goal, block):
        s = self.stock[n]
        ivs = (
            s["ivs"]
            if block < 0
            else {k: random.Random(f"P9-iv-{block}-{n}-{k}").randrange(32) for k in STATS}
        )
        evs, stats, _ = compile_goals(self.info[n]["base"], ivs, 50, s["nature"], GOALS[goal])
        return ivs, evs, stats

    def materialize(self, gene, block=-1):
        n, goal, item, move = gene
        stock = self.stock[n]
        ivs, evs, stats = self.trained(n, goal, block)
        moves = stock["moves"][:]
        if move:
            moves[3:] = [move]
        return dict(stock, ivs=ivs, evs=evs, item=item, moves=moves), stats

    def member(self, n, rng):
        return (n, rng.randrange(len(GOALS)), rng.choice(ITEMS), rng.choice(self.available[n]))

    def draw(self, rng, known=False):
        names = (
            rng.choice(self.known)
            if known
            else (*rng.sample(self.names, 3), rng.choice(self.policies))
        )
        return repair([self.member(n, rng) for n in names[:3]], names[3])

    def mutate(self, parents, rng, record=None):
        p = rng.choice(parents)
        team = list(p[:3])
        i = rng.randrange(3)
        n, g, item, move = team[i]
        policy = p[3]
        op = rng.choice(("goals", "goals", "move", "item", "species", "player", "lead", "cross"))
        if record is not None:
            record.update(a=p, b=None, slot=i, mutation=op)
        if op == "goals":
            team[i] = (n, rng.randrange(len(GOALS)), item, move)
        elif op == "move":
            team[i] = (n, g, item, rng.choice(self.available[n]))
        elif op == "item":
            team[i] = (n, g, rng.choice(ITEMS), move)
        elif op == "player":
            policy = rng.choice(self.policies)
        elif op == "lead":
            j = rng.randrange(1, 3)
            team[0], team[j] = team[j], team[0]
            if record is not None:
                record["slot"] = j
        else:
            absent = set(x[0] for x in team)
            if op == "species":
                team[i] = self.member(rng.choice([x for x in self.names if x not in absent]), rng)
            else:
                donor = rng.choice(parents)
                if record is not None:
                    record["b"] = donor
                choices = [x for x in donor[:3] if x[0] not in absent]
                if not choices:
                    return p, op
                team[i] = rng.choice(choices)
        return repair(team, policy), op


def repair(team, player):
    used = set()
    out = []
    for n, g, item, m in team:
        out.append((n, g, "" if item in used else item, m))
        used.add(item)
    return (*out, player)


def features(team):
    result = {"player_" + team[3]: 1, "lead_" + team[0][0]: 1}
    for n, g, item, m in team[:3]:
        result["species_" + n] = 1
        result[f"training_{n}_{g}"] = 1
        result["item_" + item] = 1
        result["move_" + m] = 1
    return result


def proposals(box, parents, rng, history, arm):
    unique = set(parents)
    entries = []
    count = 200 if arm == "evolution" else 32
    while len(entries) < count:
        t, op = box.mutate(parents, rng) if arm == "evolution" else (box.draw(rng), "random")
        if t not in unique:
            unique.add(t)
            entries.append((t, op))
    if len(entries) == 32 or not history:
        return rng.sample(entries, 32)
    vectorizer = DictVectorizer()
    x = vectorizer.fit_transform([a for a, _ in history])
    model = Ridge(alpha=4, solver="lsqr").fit(x, [b for _, b in history])
    scores = model.predict(vectorizer.transform([features(t) for t, _ in entries]))
    order = sorted(range(len(entries)), key=lambda i: -scores[i])
    return [entries[i] for i in order[:27] + rng.sample(order[27:], 5)]


def ask(proc, msg):
    assert proc.stdin and proc.stdout
    print(dump(msg), file=proc.stdin, flush=True)
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Showdown worker closed")
    return json.loads(line)


class Runner:
    def __init__(self, args, stack):
        self.out = args.out
        self.art = args.portraits
        self.start = time.time()
        self.deadline = min(args.deadline, self.start + 17100)
        self.ecology = args.ecology
        self.prefix = (
            ("P10-fixture" if args.smoke else "P10")
            if self.ecology
            else ("fixture" if args.smoke else "P9")
        )
        self.n = 2 if args.smoke else WORKERS
        self.state: dict = dict(
            status="running",
            seed=0,
            generation=0,
            round=0,
            games=0,
            cap=CAP,
            workers=self.n,
            team=[],
            player="",
            wins=0,
            trials=0,
            history=[],
            deadline=stamp(self.deadline),
            phase="Preparing entrants",
            fresh="",
            capped=0,
        )
        self.update()
        if revision(args.sim) != SHOWDOWN_COMMIT:
            raise ValueError("Wrong simulator")
        self.box = Box(args.root, self.ecology)
        if self.ecology and not args.smoke:
            from pokemon.ecology_run import reserve_panel

            self.test = reserve_panel(self.box, args.after)
        else:
            self.test = list(self.box.sample(random.Random(self.prefix + "-test"), 4900))
        self.box.blocked.update(frozenset(t) for t in self.test)
        self.procs = [
            stack.enter_context(
                subprocess.Popen(
                    [
                        "node",
                        str(HERE / "dome.js"),
                        str(args.sim.resolve()),
                        *(["--p10"] if self.ecology else []),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            for _ in range(self.n)
        ]
        self.work = stack.enter_context(ThreadPoolExecutor(self.n))
        stack.callback(self.abort_workers)
        opposition = {}
        self.checked = set()
        for n in self.box.names:
            base = self.box.info[n]["base"]
            g = int(base["spa"] > base["atk"])
            moves = self.box.available[n]
            gene = (n, g, "", moves[1] if len(moves) > 1 else "")
            opposition[n] = self.box.materialize(gene)[0]
        expected = [
            self.box.materialize(
                (n, int(self.box.info[n]["base"]["spa"] > self.box.info[n]["base"]["atk"]), "", m),
                -1,
            )
            for n in self.box.names
            for m in self.box.available[n]
        ]
        if ask(self.procs[0], dict(check=[x[0] for x in expected])) != [x[1] for x in expected]:
            raise ValueError("Opponent validation mismatch")
        for proc in self.procs:
            if ask(proc, dict(expanded=opposition)) != 209:
                raise ValueError("Box registration failed")
        self.log = stack.enter_context(
            gzip.open(self.out / "games.jsonl.gz", "xt", compresslevel=1)
        )
        self.journal = stack.enter_context((self.out / "races.jsonl").open("x"))
        self.frozen = []
        atomic(
            self.out / "manifest.json",
            dict(
                revision=revision(HERE),
                engine=SHOWDOWN_COMMIT,
                start=stamp(self.start),
                pid=os.getpid(),
                workers=self.n,
                deadline=stamp(self.deadline),
                command={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
                | dict(
                    sim=str(args.sim),
                    root=str(args.root),
                    portraits=str(args.portraits),
                    out=str(args.out),
                ),
                test=self.test,
                goals=GOALS,
            ),
        )

    def abort_workers(self):
        for proc in self.procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in self.procs:
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

    def update(self):
        s = self.state
        elapsed = max(0.001, time.time() - self.start)
        s.update(updated=stamp(time.time()), seconds=elapsed, rate=s["games"] / elapsed)
        atomic(self.out / "progress.json", s)
        publish(self.out, s, self.art)
        if s["status"] == "running" and (
            (self.out / "STOP").exists() or time.time() >= self.deadline
        ):
            raise TimeoutError("Stopped by deadline or STOP file")

    def check(self, teams, block):
        pending = {}
        for team in teams:
            if len({x[0] for x in team[:3]}) != 3 or len([x for x in team[:3] if x[2]]) != len(
                {x[2] for x in team[:3] if x[2]}
            ):
                raise ValueError("Species or item clause")
            for g in team[:3]:
                if (g, block) not in self.checked:
                    pending[g, block] = self.box.materialize(g, block)
        if pending:
            stats = ask(self.procs[0], dict(check=[m for m, _ in pending.values()]))
            if stats != [v for _, v in pending.values()]:
                raise ValueError("EV compiler and simulator disagree")
            self.checked.update(pending)

    def play(self, teams, opps, label, block=-1):
        self.check(teams, block)
        count = len(teams) * len(opps)
        if count + self.state["games"] > CAP:
            raise ValueError("Battle cap exceeded")
        games = [
            dict(
                foe=t,
                flip=(i // 2 + int(label.split("-")[-1]) // 2) % 2 if self.ecology else i % 2,
                seed=seed(f"{self.prefix}-{label}-{i}"),
            )
            for i, t in enumerate(opps)
        ]
        from pokemon.race_schedule import assignments

        futures = []
        builds = [[self.box.materialize(g, block)[0] for g in t[:3]] for t in teams]
        for proc, entries in zip(
            self.procs, assignments(len(teams), len(games), self.n), strict=True
        ):
            if not entries:
                continue
            subset = {}
            payload = []
            for i, indices in entries:
                local = [subset.setdefault(j, len(subset)) for j in indices]
                payload.append(dict(custom=builds[i], policy=teams[i][3], indices=local))
            msg = dict(games=[games[j] for j in subset], race=payload)
            futures.append((entries, self.work.submit(ask, proc, msg)))
        results: list[list] = [[None] * len(games) for _ in teams]
        for entries, f in futures:
            for (i, indices), rows in zip(entries, f.result(), strict=True):
                for j, b in zip(indices, rows, strict=True):
                    results[i][j] = b
        if any(b is None for row in results for b in row):
            raise RuntimeError("Missing simulation")
        self.state["games"] += count
        self.state["capped"] += sum(b[1] for row in results for b in row)
        print(dump([label, block, teams, opps, results]), file=self.log)
        return [[b[0] for b in row] for row in results]

    def show(self, t, wins, trials):
        team = []
        for g in t[:3]:
            mon, stats = self.box.materialize(g)
            team.append(dict(mon, stats=stats, num=self.box.info[g[0]]["num"]))
        self.state.update(
            player=t[3],
            team=team,
            wins=wins,
            trials=trials,
            missed=[
                g[0]
                for g, m in zip(t[:3], team, strict=True)
                if g[1] in (4, 5) and m["stats"]["spe"] < 121
            ],
        )
        self.update()

    def race(self, entrants, history, arm, s, gen):
        rng = random.Random(f"{self.prefix}-{s}-{gen}")
        opps = list(self.box.sample(rng, sum(ROUNDS)))
        totals = dict.fromkeys(entrants, 0)
        active = entrants[:]
        spent = 0
        reserve = []
        for i, n in enumerate(ROUNDS):
            self.state.update(phase=arm, seed=s, generation=gen, round=i + 1)
            rows = self.play(active, opps[spent : spent + n], f"{s}-{gen}-{i}")
            spent += n
            for t, values in zip(active, rows, strict=True):
                totals[t] += sum(values)
                if i == 0 and arm == "evolution":
                    history.append((features(t), sum(values)))
            active.sort(key=lambda t: -totals[t])
            if 0 < i < len(ROUNDS) - 1:
                reserve = active[len(active) // 2 :] + reserve
            self.show(active[0], totals[active[0]], spent)
            if i < 3:
                active = active[: len(active) // 2]
        survivors = active + reserve
        if len(survivors) != 32 or len(set(survivors)) != 32:
            raise ValueError("Wrong survivor count")
        leader = survivors[0]
        print(
            dump(
                dict(
                    seed=s,
                    generation=gen,
                    arm=arm,
                    champion=leader,
                    wins=totals[leader],
                    entrants=entrants,
                    totals=[totals[x] for x in entrants],
                )
            ),
            file=self.journal,
            flush=True,
        )
        self.log.flush()
        if arm == "evolution":
            self.state["history"].append(
                dict(seed=s, generation=gen, wins=totals[leader], games=spent)
            )
        return survivors

    def train(self, seeds, gens):
        for s in range(1, seeds + 1):
            init = random.Random(f"{self.prefix}-initial-{s}")
            founders = []
            while len(founders) < 32:
                n = len(founders)
                t = self.box.draw(init, n < 26)
                if 16 <= n < 26:
                    before = t
                    while t == before:
                        t, _ = self.box.mutate([before], init)
                if t not in founders:
                    founders.append(t)
            arms = ("evolution", "random")
            banks = dict.fromkeys(arms, founders)
            rng = {arm: random.Random(f"{self.prefix}-{arm}-{s}") for arm in arms}
            history = deque(maxlen=1024)
            for gen in range(1, gens + 1):
                for arm in arms:
                    children = proposals(self.box, banks[arm], rng[arm], history, arm)
                    print(
                        dump(
                            dict(
                                operators=[op for _, op in children],
                                seed=s,
                                generation=gen,
                                arm=arm,
                            )
                        ),
                        file=self.journal,
                    )
                    entrants = banks[arm] + [c for c, _ in children]
                    banks[arm] = self.race(entrants, history, arm, s, gen)
                atomic(self.out / "checkpoint.json", dict(seed=s, generation=gen, banks=banks))
                print(stamp(time.time()), s, gen, self.state["games"], flush=True)
            self.frozen.append([banks[a][0] for a in arms])
            atomic(self.out / "finalists.json", self.frozen)

    def retest(self, smoke):
        records = []
        for s, pair in enumerate(self.frozen, 1):
            self.state.update(
                seed=s,
                phase="Fresh evaluation",
                round=0,
                team=[],
                missed=[],
                wins=0,
                trials=0,
                player="frozen pair",
            )
            results = {}
            for condition in ("selected", "damage", "independent_ivs"):
                teams = pair if condition != "damage" else [(*t[:3], "damage") for t in pair]
                values = [[], []]
                for b in range(5):
                    self.state["phase"] = f"Fresh evaluation · {condition} · block {b + 1}/5"
                    group = self.test[980 * b : 980 * (b + 1)]
                    if smoke:
                        group = group[:7]
                    for i in range(0, len(group), 196):
                        obs = self.play(
                            teams,
                            group[i : i + 196],
                            f"fresh-{b}-{i}",
                            b if condition == "independent_ivs" else -1,
                        )
                        for v, o in zip(values, obs, strict=True):
                            v.extend(o)
                        self.update()
                results[condition] = [
                    np.array(v).reshape(-1, 7).sum(axis=1).tolist() for v in values
                ]
            records.append(results)
        delta = np.array([r["selected"] for r in records])
        delta = delta[:, 0, :] - delta[:, 1, :]
        rng = np.random.default_rng(0)
        averages = []
        for _ in range(100):
            ss = rng.integers(0, len(records), (100, len(records), 1))
            bb = rng.integers(0, delta.shape[1], (100, 1, delta.shape[1]))
            averages.extend(delta[ss, bb].mean(axis=(1, 2)) / 7)
        limits = np.percentile(averages, [2.5, 97.5]).tolist()
        stats = {}
        for condition in records[0]:
            a = np.array([r[condition] for r in records])
            stats[condition] = dict(
                per_seed=a.sum(axis=2).tolist(),
                perfect=(a == 7).sum(axis=(0, 2)).tolist(),
                rates=(a.mean(axis=(0, 2)) / 7).tolist(),
            )
        atomic(
            self.out / "results.json",
            dict(
                interval=limits,
                stats=stats,
                records=records,
                games=self.state["games"],
                finalists=self.frozen,
                siblings=getattr(self, "siblings", {}),
            ),
        )
        ev, base = stats["selected"]["rates"]
        self.state["fresh"] = (
            f"Evolution {ev:.1%} vs {'control' if self.ecology else 'random'} {base:.1%}. Paired 95% interval for the difference {limits[0]:+.1%} to {limits[1]:+.1%}."
        )
        if not smoke and self.state["games"] != CAP:
            raise ValueError("Incomplete run")


def interrupted(*_):
    raise TimeoutError("Deadline or interruption")


def wait_for_prior(args):
    while True:
        if (
            time.time() >= args.deadline
            or (args.after / "STOP").exists()
            or args.out.with_suffix(".stop").exists()
        ):
            raise SystemExit("Queue expired or stopped")
        state = json.loads((args.after / "progress.json").read_text())
        if state["status"] == "completed":
            if revision(HERE) != args.expected:
                raise RuntimeError("Queued runner revision changed")
            if state["games"] != CAP:
                raise SystemExit("Predecessor did not finish")
            return
        if state["status"] != "running":
            raise SystemExit("Predecessor stopped")
        time.sleep(15)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sim", "root", "out", "portraits"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--deadline", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--ecology", action="store_true")
    p.add_argument("--after", type=Path)
    p.add_argument("--expected")
    args = p.parse_args()
    if args.ecology and (args.after or not args.smoke):
        if not args.after:
            p.error("Supply the P9 output directory")
        wait_for_prior(args)

    args.out.mkdir(parents=True, exist_ok=False)
    if args.deadline <= time.time():
        p.error("Deadline already passed")
    signal.signal(signal.SIGALRM, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    signal.alarm(max(1, min(17100, int(args.deadline - time.time()))))
    job = None
    try:
        with ExitStack() as stack:
            if args.ecology:
                from pokemon.ecology_run import Evolution

                job = Evolution(args, stack)
            else:
                job = Runner(args, stack)
            job.train(1 if args.smoke else 10, 2 if args.smoke else 100)
            job.retest(args.smoke)
            for proc in job.procs:
                assert proc.stdin
                proc.stdin.close()
                if proc.wait(timeout=10):
                    raise RuntimeError("Showdown worker failed")
        job.state.update(status="completed", phase="Fixture complete" if args.smoke else "Complete")
        job.update()
    except (Exception, KeyboardInterrupt) as exc:
        status = "stopped" if isinstance(exc, (TimeoutError, KeyboardInterrupt)) else "failed"
        if job:
            job.state.update(status=status, phase=str(exc)[:150])
            job.update()
        else:
            atomic(args.out / "progress.json", dict(status=status, reason=str(exc)[:150]))
        raise
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
