"""P60 action-return regression and frozen policy reranking."""

import argparse
import hashlib
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPRegressor

from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.p41 import Guard
from pokemon.p46 import trio
from pokemon.p49 import lineup
from pokemon.teams_showdown import seed
from pokemon.universal_net import REWARD


def combine(original, model):
    # The output intercept is constant across actions and cancels in argmax.
    return dict(
        w=original["w"] + model.coefs_[0].T.tolist(),
        b=original["b"] + model.intercepts_[0].tolist(),
        v=original["v"] + model.coefs_[1][:, 0].tolist(),
    )


def panel(proc, phase):
    pools = [ask(proc, dict(pool=True, gen=3, seed=60100, phase=phase + j)) for j in range(2)]
    rng = random.Random(f"P60b-{phase}")
    pairs = [
        dict(
            gen=3,
            team=lineup(pools[0], trio(rng, pools[0])),
            rival=lineup(pools[1], trio(rng, pools[1])),
            seed=seed(f"P60b-{phase}-{i}"),
            randomSeed=i + phase * 10000,
        )
        for i in range(256)
    ]
    return [dict(q, reverse=rev) for q in pairs for rev in [False, True]]


def summarize(rows):
    rates = {
        k: np.array([REWARD[r["outcome"]] for r in v]).reshape(256, 2).mean(axis=1)
        for k, v in rows.items()
    }
    gaps = np.array([rates[f"value{i}"] - rates["original"] for i in range(5)])
    rng = np.random.default_rng(60)
    boot = np.array(
        [gaps[rng.integers(5, size=5)][:, rng.integers(256, size=256)].mean() for _ in range(10000)]
    )
    return dict(
        means={k: float(v.mean()) for k, v in rates.items()},
        difference=float(gaps.mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def run(sim, out):
    out.mkdir()
    start = time.monotonic()
    try:
        original = json.loads((HERE / "results/p58-player.json").read_bytes())
        with ExitStack() as stack:
            procs = [
                stack.enter_context(
                    subprocess.Popen(
                        ["node", str(HERE / "universal_worker.js"), str(sim)],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                for _ in range(4)
            ]
            guard = Guard(procs, out, 240)
            stack.callback(guard.close)
            executor = stack.enter_context(ThreadPoolExecutor(3))

            def play(games, model, mode):
                def chunk(i):
                    guard.check()
                    q = games[i::3]
                    reply = ask(procs[i], dict(model=model, games=[dict(g, mode=mode) for g in q]))
                    if len(reply) != len(q):
                        raise ValueError("Truncated batch")
                    return reply

                chunks = list(executor.map(chunk, range(3)))
                return [chunks[i % 3][i // 3] for i in range(len(games))]

            train = panel(procs[3], 10)
            atomic(out / "train-panel.json", train)
            episodes = play(train, original, "sample")
            atomic(out / "trajectories.json", episodes)
            x = []
            y = []
            for e in episodes:
                for s in e["steps"]:
                    x.append(s["state"] + s["actions"][s["pick"]])
                    y.append(REWARD[e["outcome"]])
            x = np.array(x)
            y = np.array(y)
            models = []
            for i in range(5):
                guard.check()
                m = MLPRegressor(
                    hidden_layer_sizes=(32,),
                    activation="tanh",
                    max_iter=40,
                    batch_size=256,
                    random_state=i,
                    early_stopping=False,
                    tol=0,
                    n_iter_no_change=41,
                ).fit(x, y)
                models.append(combine(original, m))
                atomic(out / f"model-{i}.json", models[-1])
            test = panel(procs[3], 20)
            atomic(out / "test-panel.json", test)
            rows = {}
            for label, mode, model in [
                ("original", "greedy", original),
                ("baseline", "baseline", None),
                ("revised", "revised", None),
            ] + [(f"value{i}", "greedy", m) for i, m in enumerate(models)]:
                rows[label] = play(test, model, mode)
                atomic(out / f"{label}.json", rows[label])
                print(label, flush=True)
            result = dict(
                revision=revision(HERE),
                model_sha=hashlib.sha256(
                    (HERE / "results/p58-player.json").read_bytes()
                ).hexdigest(),
                train_games=512,
                test_pairs=256,
                fit_seeds=list(range(5)),
                training=dict(decisions=len(x)),
                rows=rows,
                summary=summarize(rows),
                seconds=time.monotonic() - start,
                games=4608,
            )
            atomic(out / "results.json", result)
            atomic(out / "status.json", dict(phase="complete"))
    except BaseException as e:
        atomic(out / "status.json", dict(phase="failed", reason=str(e)))
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.sim, a.out)
