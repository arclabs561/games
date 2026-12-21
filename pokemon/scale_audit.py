"""Recount P11 selection races and bound the effect of unresolved games."""

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ARMS = ("evolution", "control")
SIZES = (15, 31, 62, 125)


def verify(ok, label):
    if not ok:
        raise ValueError(label)


def read_step(root, step):
    folder = root / f"{step:012}"
    receipt = json.loads((folder / "receipt.json").read_bytes())
    verify(receipt["step"] == step and receipt["version"] == 1, "receipt")
    for key in ("state", "payload"):
        data = (folder / f"{key}.json.gz").read_bytes()
        verify(hashlib.sha256(data).hexdigest() == receipt[key], key)
    return json.loads(gzip.decompress(data))


def sensitive(ranked, wins, caps, k):
    """Could any excluded entrant cross this cutoff if it won its capped games?"""
    last = ranked[k - 1]
    return any((wins[j] + caps[j], -j) > (wins[last], -last) for j in ranked[k:])


def recount(race, batches, step, arm, panel):
    s, g = divmod(step - 1, 1000)
    verify((race["seed"], race["generation"], race["arm"]) == (s + 1, g + 1, arm), "race id")
    entrants = race["entrants"]
    verify(len(set(map(str, entrants))) == 64, "entrants")
    active = list(range(64))
    wins = [0] * 64
    caps = [0] * 64
    activity = Counter()
    foes = Counter()
    at_risk = []
    start = 0
    for r, (batch, size) in enumerate(zip(batches, SIZES, strict=True)):
        opponents = panel[start : start + size]
        verify(
            batch["block"] == -1
            and batch["label"] == f"P11-{s + 1}-{g + 1}-{r}"
            and batch["opponents"] == opponents,
            "panel",
        )
        verify(batch["teams"] == [entrants[i] for i in active], "survival")
        verify(sum(batch["loads"]) == len(active) * size, "worker count")
        for i, row in zip(active, batch["results"], strict=True):
            verify(len(row) == size, "panel length")
            for j, (win, cap, winner, actions, weather) in enumerate(row):
                if (
                    winner not in ("p1", "p2", "")
                    or win != int(winner == ("p1" if j % 4 < 2 else "p2"))
                    or (cap and winner)
                ):
                    raise ValueError("winner or side")
                wins[i] += win
                if cap:
                    caps[i] += 1
                    foes[opponents[j]] += 1
                elif not winner:
                    activity["draws"] += 1
                activity["decisions"] += actions.count(",") + 1
                if weather:
                    activity["weather_games"] += 1
        start += size
        active.sort(key=lambda i: (-wins[i], i))
        keep = len(active) // 2 if r < 3 else 1
        at_risk.append(sensitive(active, wins, caps, keep))
        active = active[:keep]
    champion = active[0]
    verify(
        wins == race["totals"]
        and race["wins"] == wins[champion]
        and entrants[champion] == race["champion"],
        "standings",
    )
    return dict(
        games=3944,
        caps=sum(caps),
        champion_caps=caps[champion],
        champion_wins=wins[champion],
        cap_opponents=foes,
        possible_cutoffs=at_risk,
        **activity,
    )


def audit_step(payload, step):
    seed, g = divmod(step - 1, 1000)
    rng = random.Random(f"P11-{seed + 1}-{g + 1}")
    panel = sum((rng.sample(range(64), size) for size in (64, 64, 64, 41)), [])
    verify(len(payload["batches"]) == 8 and len(payload["races"]) == 2, "paired races")
    return {
        arm: recount(payload["races"][i], payload["batches"][4 * i : 4 * i + 4], step, arm, panel)
        for i, arm in enumerate(ARMS)
    }


def summarize(rows):
    report = {}
    for arm in ARMS:
        entries = [row[arm] for row in rows]
        foes = Counter()
        for entry in entries:
            foes.update(entry["cap_opponents"])
        totals = {
            key: sum(v.get(key, 0) for v in entries)
            for key in (
                "caps",
                "draws",
                "games",
                "decisions",
                "weather_games",
                "champion_caps",
                "champion_wins",
            )
        }
        report[arm] = dict(
            **totals,
            cap_opponents=foes,
            any_sensitive=sum(any(v["possible_cutoffs"]) for v in entries),
            sensitive_by_round=[sum(v["possible_cutoffs"][i] for v in entries) for i in range(4)],
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    root = args.run / "checkpoints"
    manifest = json.loads((args.run / "manifest.json").read_bytes())
    pointer = json.loads((root / "latest.json").read_bytes())
    verify(
        manifest["config"]["prefix"] == "P11" and 0 < args.steps <= min(20000, pointer["step"]),
        "selection range",
    )
    verify(
        hashlib.sha256((root / f"{pointer['step']:012}" / "receipt.json").read_bytes()).hexdigest()
        == pointer["receipt_sha256"],
        "latest",
    )
    rows = []
    for step in range(1, args.steps + 1):
        try:
            rows.append(audit_step(read_step(root, step), step))
        except Exception as e:
            raise ValueError(f"Failed at {step}") from e
    progress = json.loads(
        gzip.decompress((root / f"{args.steps:012}" / "state.json.gz").read_bytes())
    )["progress"]
    totals = summarize(rows)
    for key in ("games", "caps"):
        verify(
            sum(totals[a][key] for a in ARMS) == progress["games" if key == "games" else "capped"],
            "progress",
        )
    result = dict(
        producer=manifest["revision"],
        steps=args.steps,
        totals=totals,
        windows=[
            dict(start=i + 1, end=min(i + 100, args.steps), arms=summarize(rows[i : i + 100]))
            for i in range(0, args.steps, 100)
        ],
    )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
