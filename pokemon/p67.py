"""Rank native level-50 teams and confirm tiers on fresh Tower schedules."""

import argparse
import hashlib
import random
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from pokemon.emerald_builds import options
from pokemon.emerald_eligibility import validate
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, Box, ask, atomic, revision
from pokemon.p20 import streak

VALIDATOR = """
const {Dex,TeamValidator}=require(process.argv[1]);const dex=Dex.mod('gen3');
const validator=new TeamValidator({...Dex.formats.get('gen3customgame'),ruleset:['Obtainable','Max Level = 50']});
require('readline').createInterface({input:process.stdin}).on('line',line=>{const q=JSON.parse(line);console.log(JSON.stringify(q.names?q.names.filter(n=>!dex.species.get(n).evos.some(e=>dex.species.get(e).gen<=3)):q.teams.map(t=>validator.validateTeam(structuredClone(t))||[])))});
"""


def analyze(rows):
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["rank_mean"], i))
    groups = np.array_split(order, 3)
    tiers = {}
    for name, ids in zip(("low", "middle", "high"), groups, strict=True):
        for i in ids:
            rows[i]["tier"] = name
        values = np.array([rows[i]["test_lengths"] for i in ids])
        tiers[name] = dict(
            teams=len(ids),
            rank_mean=float(np.mean([rows[i]["rank_mean"] for i in ids])),
            test_mean=float(values.mean()),
            clear35=int((values >= 35).sum()),
            clear70=int((values >= 70).sum()),
        )
    delta = np.mean([rows[i]["test_lengths"] for i in groups[2]], axis=0) - np.mean(
        [rows[i]["test_lengths"] for i in groups[0]], axis=0
    )
    boot = np.random.default_rng(67).choice(delta, (10000, len(delta))).mean(axis=1)
    return dict(
        tiers=tiers,
        difference=float(delta.mean()),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        spearman=float(
            spearmanr([r["rank_mean"] for r in rows], [r["test_mean"] for r in rows]).statistic
        ),
    )


def run(deps, out):
    started = time.monotonic()
    root, sim, engine = verified_inputs(deps)
    box = Box(root)
    with subprocess.Popen(
        ["node", "-e", VALIDATOR, str(sim)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as verifier:
        names = ask(verifier, dict(names=box.names))
        rng = random.Random("P67-candidates")
        seen = set()
        teams = []
        rejected = 0
        while len(teams) < 210:
            trio = tuple(rng.sample(names, 3))
            if trio in seen:
                continue
            seen.add(trio)
            team = []
            for name, item in zip(trio, ("Lum Berry", "Leftovers", "Sitrus Berry"), strict=True):
                base = box.info[name]["base"]
                mon = box.materialize((name, int(base["spa"] > base["atk"]), item, ""))[0]
                mon["happiness"] = 255
                if name in ("Salamence", "Metagross"):
                    mon["moves"] = options(root, name)[0]["moves"]
                team.append(mon)
            validate(team)
            if ask(verifier, dict(teams=[team]))[0]:
                rejected += 1
                continue
            teams.append(team)
        assert verifier.stdin is not None
        verifier.stdin.close()
        verifier.wait(timeout=10)
    tower = Streak(root)
    panels = [
        schedule(tower, f"P67-{phase}-{i}", 70, True)
        for phase in ("ranking", "confirmation")
        for i in range(16)
    ]
    rows = []
    with ExitStack() as stack:
        workers = [
            stack.enter_context(
                subprocess.Popen(
                    ["node", str(HERE / "emerald_worker.js"), str(sim), str(root)],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )
            for _ in range(8)
        ]
        pool = stack.enter_context(ThreadPoolExecutor(8))

        def stop():
            for p in workers:
                if p.poll() is None:
                    p.terminate()

        stack.callback(stop)

        def lane(i):
            result = []
            for j in range(i, len(teams), 8):
                paths = [ask(workers[i], dict(team=teams[j], streak=panel)) for panel in panels]
                lengths = [streak(p) for p in paths]
                result.append(
                    dict(
                        id=j,
                        team=teams[j],
                        rank_lengths=lengths[:16],
                        test_lengths=lengths[16:],
                        rank_mean=float(np.mean(lengths[:16])),
                        test_mean=float(np.mean(lengths[16:])),
                        games=sum(map(len, paths)),
                        caps=sum(b["capped"] for p in paths for b in p),
                    )
                )
            return result

        for lane_rows in pool.map(lane, range(8)):
            rows.extend(lane_rows)
    rows.sort(key=lambda r: r["id"])
    result = dict(
        study="P67",
        teams=rows,
        summary=analyze(rows),
        species_pool=names,
        rejected=rejected,
        games=sum(r["games"] for r in rows),
        seconds=time.monotonic() - started,
        engine=engine,
        revision=revision(HERE),
        source_hashes={
            n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()
            for n in (
                "p67.py",
                "emerald_worker.js",
                "emerald_player.js",
                "emerald_script.js",
                "emerald_streak.py",
            )
        },
    )
    atomic(out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("deps", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()

    def timeout(*_):
        raise TimeoutError("P67 exceeded 420 seconds")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(420)
    run(a.deps, a.out)
