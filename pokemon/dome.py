"""Exploratory Dome selection with a fixed box of imperfect specimens."""

import argparse
import json
import random
import signal
import subprocess
from itertools import combinations
from pathlib import Path

from pokemon.teams_showdown import SHOWDOWN_COMMIT, seed

# One-use Earthquake goes only to Flygon. Camerupt learns it naturally.
POOL = {
    "Gyarados": "Intimidate Strength Surf IceBeam Bite",
    "Manectric": "Static Thunderbolt Bite QuickAttack Spark",
    "Swellow": "Guts AerialAce QuickAttack WingAttack Peck",
    "Breloom": "EffectSpore SkyUppercut MachPunch MegaDrain Headbutt",
    "Hariyama": "ThickFat VitalThrow Strength KnockOff Surf",
    "Sharpedo": "RoughSkin Crunch Slash Surf IceBeam",
    "Tentacruel": "ClearBody Surf IceBeam Acid BubbleBeam",
    "Camerupt": "MagmaArmor Earthquake Flamethrower RockSlide Strength",
    "Flygon": "Levitate Earthquake DragonBreath Crunch Flamethrower",
    "Walrein": "ThickFat Surf IceBeam BodySlam AuroraBeam",
    "Magneton": "MagnetPull Thunderbolt TriAttack Spark ThunderShock",
    "Pelipper": "KeenEye Surf IceBeam WingAttack WaterGun",
    "Torkoal": "WhiteSmoke Flamethrower BodySlam Strength Smog",
    "Absol": "Pressure Slash Bite QuickAttack IceBeam",
    "Gardevoir": "Synchronize Psychic Thunderbolt Confusion CalmMind",
    "Linoone": "Pickup Strength Surf Headbutt Slash",
}
NATURES = """Hardy Lonely Brave Adamant Naughty Bold Docile Relaxed Impish Lax
Timid Hasty Serious Jolly Naive Modest Mild Quiet Bashful Rash Calm Gentle
Sassy Careful Quirky""".split()
STATS = "hp atk def spa spd spe".split()


def box():
    rng = random.Random("dome-demo-box")
    sets = {}
    for name, spec in POOL.items():
        ability, *moves = spec.split()
        ivs = {s: rng.randrange(32) for s in STATS}
        evs = dict.fromkeys(STATS, 0)
        attack = (
            "atk"
            if name in "Gyarados Swellow Breloom Hariyama Camerupt Flygon Absol Linoone".split()
            else "spa"
        )
        evs[attack] = 252
        # Reach the same pre-nature Speed as a 31 IV with 128 EVs.
        evs["spe"] = 4 * (63 - ivs["spe"])
        evs["hp"] = 257 - evs["spe"]
        sets[name] = dict(
            species=name,
            level=50,
            moves=moves,
            ability=ability,
            nature=rng.choice(NATURES),
            ivs=ivs,
            evs=evs,
            item="Sitrus Berry" if name == "Walrein" else "",
        )
    return sets


def panels():
    rng = random.Random("dome-demo-scout")
    triples = rng.sample(list(combinations(POOL, 3)), 72)
    opponents = [rng.sample(t, 3) for t in triples]
    return opponents[:24], opponents[24:]


def jobs(team, opponents, label):
    return [
        dict(team=trio, foe=foe, seed=seed(f"dome-demo-{label}-{half}-{i}"), flip=i % 2)
        for half, trio in enumerate((team[:3], team[3:]))
        for i, foe in enumerate(opponents)
    ]


def search(score, progress=None):
    rng = random.Random(0)
    control = random.Random("dome-demo-random")
    candidates = []
    history = []

    def add(team, generation, arm, parent=None):
        row = dict(
            id=f"T{len(candidates) + 1:02}",
            team=team,
            generation=generation,
            parent=parent,
            arm=arm,
            wins=score(team),
        )
        candidates.append(row)
        return row

    founders = [add(rng.sample(list(POOL), 6), 0, "initial") for _ in range(4)]

    def best(rows):
        return sorted(rows, key=lambda row: -row["wins"])[:2]

    elite = baseline = best(founders)
    seen = {tuple(r["team"]) for r in founders}
    drawn = seen.copy()
    for gen in range(7):
        history.append(dict(generation=gen, evo=elite[0]["id"], random=baseline[0]["id"]))
        if progress:
            progress(candidates, history)
        if gen == 6:
            break
        children = []
        controls = []
        for parent in elite:
            for _ in range(2):
                while True:
                    team = parent["team"].copy()
                    slot = rng.randrange(6)
                    team[slot] = rng.choice([n for n in POOL if n not in team])
                    if tuple(team) not in seen:
                        break
                seen.add(tuple(team))
                children.append(add(team, gen + 1, "evo", parent["id"]))
                while True:
                    other = control.sample(list(POOL), 6)
                    if tuple(other) not in drawn:
                        break
                drawn.add(tuple(other))
                controls.append(add(other, gen + 1, "random"))
        elite = best(elite + children)
        baseline = best(baseline + controls)
    return candidates, history


def revision(root):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def run(sim, rev, live=None, portraits=None):
    if revision(sim) != SHOWDOWN_COMMIT:
        raise ValueError("Wrong Showdown revision")
    train, test = panels()
    sets = box()
    records = []
    with subprocess.Popen(
        ["node", str(Path(__file__).with_suffix(".js")), str(sim.resolve())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        assert proc.stdin and proc.stdout

        def query(data):
            assert proc.stdin and proc.stdout
            print(json.dumps(data), file=proc.stdin, flush=True)
            return json.loads(proc.stdout.readline())

        details = query({"sets": sets})
        if details.keys() != sets.keys():
            raise ValueError("Invalid box")

        def evaluate(team, opponents, label):
            batch = jobs(team, opponents, label)
            outcomes = query(batch)
            if len(batch) != len(outcomes):
                raise ValueError("Incomplete batch")
            records.append(outcomes)
            return [r["win"] for r in outcomes]

        def update(rows, steps):
            if live:
                from pokemon.dome_view import publish

                publish(
                    dict(sets=sets, details=details, candidates=rows, history=steps, test={}),
                    live,
                    portraits,
                )

        candidates, history = search(lambda team: sum(evaluate(team, train, "train")), update)
        ids = {history[0]["evo"], history[-1]["evo"], history[-1]["random"]}
        held = {r["id"]: evaluate(r["team"], test, "test") for r in candidates if r["id"] in ids}
        proc.stdin.close()
    if proc.returncode:
        raise RuntimeError("Simulator failed")
    return dict(
        revision=rev,
        showdown=SHOWDOWN_COMMIT,
        sets=sets,
        details=details,
        train=train,
        held=test,
        candidates=candidates,
        history=history,
        test=held,
        records=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--live", type=Path)
    parser.add_argument("--portraits", type=Path)
    args = parser.parse_args()
    signal.alarm(180)
    head = revision(Path(__file__).parent)
    if args.revision and args.revision != head:
        raise ValueError("Check out the requested revision first")
    if args.out.exists() or (args.live and args.live.exists()):
        parser.error("Use new output paths")
    result = run(args.sim, head, args.live, args.portraits)
    with args.out.open("x") as out:
        json.dump(result, out, separators=(",", ":"))
    if args.live:
        from pokemon.dome_view import publish

        publish(result, args.live, args.portraits)
