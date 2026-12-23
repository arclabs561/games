"""Seeded, single-player Emerald facility demonstrations with explicit approximations."""

import argparse
import json
import random
import subprocess
from pathlib import Path

from pokemon import facility_dome, facility_factory, facility_pike, facility_pyramid
from pokemon.emerald_pool import PRET_COMMIT
from pokemon.emerald_probe import WORKER, schedule
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, atomic, revision
from pokemon.sources import SHOWDOWN_COMMIT
from pokemon.submission import emerald, fields

SPECIAL = {
    "dome": facility_dome,
    "factory": facility_factory,
    "pike": facility_pike,
    "pyramid": facility_pyramid,
}
NAMES = ("tower", "dome", "arena", "palace", "factory", "pike", "pyramid")
DEFAULT = HERE / "submissions/emerald.json"


def visit(root, proc, name, team, seed):
    label = f"island-v1-{seed}-{name}"
    rng = random.Random(label)
    games = []

    def battle(left, right, *, trainer=None, mode="singles", **kwargs):
        if mode != "singles":
            raise ValueError("Only singles supported")
        kind = (
            "endurance"
            if name in ("pike", "pyramid")
            else name
            if name in ("arena", "palace")
            else None
        )
        words = kwargs.pop("seed", None)
        if words is None:
            words = [rng.getrandbits(16) for _ in range(4)]
        if "aiSeed" not in kwargs:
            kwargs["aiSeed"] = rng.getrandbits(32)
        game = dict(
            team=left,
            rival=right,
            trainer=trainer,
            seed=words if isinstance(words, str) else [w & 65535 for w in words],
            frontier=True,
            facility=kind,
            remember=True,
            dynamicMoves=True,
            **kwargs,
        )
        (result,) = ask(proc, dict(games=[game]))
        games.append(dict(inputs=game, result=result))
        return result

    if name in SPECIAL:
        report = SPECIAL[name].run(root, team, rng, battle)
        if name == "pike":
            report["summary"] = {k: report[k] for k in ("rooms", "battles", "completed")}
    else:
        n = 70 if name == "tower" else 7
        wins = 0
        for game in schedule(Streak(root), label, n, True):
            result = battle(
                team,
                game["rival"],
                trainer=game["trainer"],
                seed=game["seed"],
                aiSeed=game["aiSeed"],
            )
            if result["capped"] or result["winner"] != "p1":
                break
            wins += 1
        limits = [
            "Tower trainer draws without apprentices or record mixing. Independent battle and trainer random streams."
        ]
        if name != "tower":
            limits.append("First seven matches against Tower proxies. No facility boss.")
            limits.extend(result.get("limits", [result.get("fidelity", "")]))
        else:
            limits.append(
                "Stops at Gold or first non-win. The trainer interpreter approximates items and revealed information."
            )
        report = dict(
            facility=name, summary=dict(wins=wins, completed=wins == n), limitations=limits
        )
    report["games"] = games
    return report


def simulate(deps, seed, names=NAMES, recipe=DEFAULT):
    if not names or any(k not in NAMES for k in names) or len(set(names)) != len(names):
        raise ValueError("Select distinct facilities")
    root, sim, compiled = verified_inputs(deps)
    data = None
    team = []
    if set(names) != {"factory"}:
        data = json.loads(recipe.read_bytes())
        fields(data, "version game format team")
        if (data["game"], data["format"], data["version"]) != (
            "emerald",
            "tower-singles-50",
            1,
        ) or type(data["version"]) is not int:
            raise ValueError("Expected Emerald level-50 recipe")
        team = emerald(root, data["team"])["team"]
    with subprocess.Popen(
        ["node", str(WORKER), str(sim), str(root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        if team and ask(proc, dict(check=[team])) != 1:
            raise ValueError("Team rejected")
        reports = {name: visit(root, proc, name, team, seed) for name in names}
    if proc.returncode:
        raise RuntimeError("Worker failed")
    return dict(
        seed=seed,
        revision=revision(HERE),
        compiled=compiled,
        emerald=PRET_COMMIT,
        showdown=SHOWDOWN_COMMIT,
        recipe=data,
        facilities=reports,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deps", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--facilities", nargs="+", choices=NAMES, default=NAMES)
    p.add_argument("--recipe", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output path")
    report = simulate(args.deps, args.seed, args.facilities, args.recipe)
    atomic(args.out, report)
    for name, row in report["facilities"].items():
        print(name, row["summary"])
