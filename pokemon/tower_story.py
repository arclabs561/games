"""Extract two opposite Silver results and verify every recorded battle command."""

import argparse
import gzip
import json
import subprocess
from pathlib import Path

from pokemon.emerald_probe import WORKER
from pokemon.overnight import HERE, atomic
from pokemon.p20 import streak
from pokemon.scale_audit import verify


def read(name):
    return json.loads((HERE / "results" / (name + ".json")).read_bytes())


def extract(folder, sim):
    first = read("p24")
    left, right = first["lengths"][:2]
    examples = [
        next(i for i, (a, b) in enumerate(zip(x, y, strict=True)) if a == 34 and b >= 35)
        for x, y in [(left, right), (right, left)]
    ]
    with gzip.open(folder / "test.jsonl.gz") as f:
        header = json.loads(next(f))
        verify(header["teams"] == first["teams"], "changed teams")
        paths = {(i, j): path for i, j, path in map(json.loads, f) if i in (0, 1) and j in examples}
    pairs = []
    for j in examples:
        game = header["panels"][j][34]
        jobs = [dict(game, team=t, trace=True, ladder=True) for t in first["teams"][:2]]
        raw = subprocess.run(
            ["node", "--require", str(HERE / "story_trace.js"), str(WORKER), str(sim.resolve())],
            input=json.dumps(dict(games=jobs)) + "\n",
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        battles = []
        decisions = list(map(json.loads, raw.stderr.splitlines()))
        verify(len(decisions) == 4, "missing turn one")
        for i, result in enumerate(json.loads(raw.stdout)):
            opening = decisions[2 * i]
            trainer = decisions[2 * i + 1]
            verify(trainer["choice"] == result["commands"][0][1], "wrong trainer choice")
            best = max(opening["moves"], key=lambda m: m["estimate"])
            verify(
                opening["choice"] == result["commands"][0][0] == f"move {best['slot']}"
                and opening["risk"] < opening["hp"],
                "unexpected decision",
            )
            path = paths[i, j]
            verify(streak(path) == first["lengths"][i][j], "streak mismatch")
            verify(all(result[k] == v for k, v in path[34].items()), "replay diverged")
            damage = [
                line.split("|")[3]
                for line in result["log"]
                if line.startswith("|-damage|p1a: Latios|")
            ]
            if j == examples[0] and i == 1:
                verify(damage[0] == "164/342", "first hit")
            events = []
            turn = 0
            for line in result["log"]:
                parts = line.split("|")
                if len(parts) < 3:
                    continue
                if parts[1] == "turn":
                    turn = int(parts[2])
                if parts[1] in ("move", "faint"):
                    events.append(
                        dict(
                            turn=turn,
                            who=parts[2].split(": ")[-1],
                            move=parts[3] if parts[1] == "move" else None,
                            miss="[miss]" in parts,
                        )
                    )
            battles.append(
                dict(
                    opening=opening,
                    trainer=trainer,
                    events=events,
                    commands=result["commands"],
                    winner=result["winner"],
                    log=result["log"],
                )
            )
        pairs.append(dict(index=j, game=game, battles=battles))
    return pairs


def example(folder):
    raw = json.loads((folder / "frozen.json").read_bytes())
    audit = read("p40")["scout"]
    i, j, a, b, margin, changed = raw["cases"][0]
    verify(audit["positions"][0] == [i, j] and audit["margin"][0] == margin, "wrong scouting case")
    with gzip.open(folder / "scout-0.gz") as f:
        k, battles = json.loads(next(f))
    wins = [int(x["winner"] == "p1" and not x["capped"]) for x in battles]
    verify(
        k == 0
        and len(wins) == 16
        and [y - x for x, y in zip(wins[::2], wins[1::2], strict=True)] == audit["rolls"][0],
        "wrong rolls",
    )
    return dict(
        teams=raw["teams"][4 * i : 4 * i + 4],
        opponent=raw["foes"][j]["rival"],
        before=[raw["practice"][i][t][j // 64] for t in range(4)],
        after=[raw["scores"][i][t][j] for t in range(4)],
        original=a,
        favorite=b,
        changed=changed,
        wins=wins,
    )


def story():
    a, b = read("p24"), read("p28")
    clips = read("silver-replays")
    verify(
        a["nominee"] == 1
        and a["teams"][0] == a["teams"][1][::-1]
        and a["teams"][:2] == b["teams"][:2],
        "orders",
    )
    for c in clips:
        for i, r in enumerate(c["battles"]):
            length = a["lengths"][i][c["index"]]
            verify(length >= 34 and (r["winner"] == "p1") == (length >= 35), "Silver outcome")
    player = (HERE / "emerald_player.js").read_text()
    trainer = (HERE / "p20_ai.js").read_text()
    fallback = (
        player[
            player.index("const seen = foe.lastMove") : player.index(
                "        category: [", player.index("const seen = foe.lastMove")
            )
        ].rstrip()
        + "\n        …"
    )
    gate = "risk >= switchRisk * me.hp"
    verify(gate in player, "switch rule")
    tie = trainer[
        trainer.index("const rows=scores(side,rng);") : trainer.index(
            "\n}", trainer.index("const rows=scores(side,rng);")
        )
    ]
    return dict(
        code=dict(fallback=fallback, gate=gate, tie=tie),
        orders=a["teams"][:2],
        attempts=a["lengths"][:2],
        repeat=b["lengths"][:2],
        clips=clips,
        primary=a["primary"],
        runs=sum(t == a["teams"][1] for t in a["teams"][1:]),
    )


def replay(sim):
    """Recompute the four committed Silver battles and compare their evidence."""
    data = story()
    checked = 0
    for clip in data["clips"]:
        jobs = [dict(clip["game"], team=team, trace=True, ladder=True) for team in data["orders"]]
        raw = subprocess.run(
            ["node", "--require", str(HERE / "story_trace.js"), str(WORKER), str(sim.resolve())],
            input=json.dumps(dict(games=jobs)) + "\n",
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        results = json.loads(raw.stdout)
        decisions = list(map(json.loads, raw.stderr.splitlines()))
        verify(len(results) == len(jobs) and len(decisions) == 2 * len(jobs), "replay count")
        for i, (actual, recorded) in enumerate(zip(results, clip["battles"], strict=True)):
            for key in ("winner", "commands", "log"):
                verify(actual[key] == recorded[key], f"replay {clip['index']} {i} {key}")
            verify(not actual["capped"], "capped replay")
            verify(decisions[2 * i] == recorded["opening"], "player decision metadata")
            verify(decisions[2 * i + 1] == recorded["trainer"], "trainer decision metadata")
            checked += 1
    return dict(verified=checked)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?")
    cli.add_argument("sim", type=Path, nargs="?")
    cli.add_argument("--sim", dest="replay_sim", type=Path, help="Verify committed battle replays")
    cli.add_argument("--scout", type=Path)
    args = cli.parse_args()
    if args.replay_sim:
        if args.folder or args.sim or args.scout:
            cli.error("--sim cannot be combined with extraction arguments")
        print(json.dumps(replay(args.replay_sim)))
        return
    if args.folder is None or args.sim is None:
        cli.error("Extraction requires folder and sim, or use --sim for verification")
    if args.scout:
        atomic(HERE / "results/scout-example.json", example(args.scout))
    atomic(HERE / "results/silver-replays.json", extract(args.folder, args.sim))


if __name__ == "__main__":
    main()
