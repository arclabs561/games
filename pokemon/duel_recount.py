"""Audit P8 retained outcomes without playing battles."""

import argparse
import json
from collections import Counter
from pathlib import Path


def recount(result, rows):
    """Check sides, scores, participants, trace uniqueness and finalist usage."""
    cache = {}
    total = caps = 0
    fresh_started = False
    for split, key, games in rows:
        if split not in {"selection", "test"}:
            raise ValueError("Unknown split")
        if split == "test":
            fresh_started = True
        elif fresh_started:
            raise ValueError("Selection after fresh evaluation")
        key = tuple(key)
        identity = (split, key)
        if identity in cache:
            raise ValueError("Duplicate evaluation")
        panel = result["panels"][split]
        if len(games) != len(panel):
            raise ValueError("Incomplete evaluation")
        values = []
        picks = Counter()
        for i, (game, opponent) in enumerate(zip(games, panel, strict=True)):
            pairs = game["pairs"]
            if len(pairs) != 2 or any(len(p) != 1 for p in pairs):
                raise ValueError("Not a one-on-one battle")
            if pairs[0][0] not in key[:-1] or pairs[1][0] not in opponent:
                raise ValueError("Unregistered participant")
            if len(key) == 2 and pairs[1][0] != opponent[0]:
                raise ValueError("Blind opponent selection changed")
            if any(choice.startswith("switch") for turn in game["actions"] for choice in turn):
                raise ValueError("Switch in a duel")
            winner = game["winner"]
            if winner not in {"p1", "p2", ""}:
                raise ValueError("Unknown winner")
            win = int(winner == ("p2" if i % 2 else "p1"))
            if game["capped"] and win:
                raise ValueError("Cap counted as win")
            if win != game["win"]:
                raise ValueError("Side or outcome mismatch")
            values.append(win)
            picks[pairs[0][0]] += 1
            caps += int(game["capped"])
        total += len(games)
        cache[identity] = (values, dict(sorted(picks.items())))
    if total != result["battles"] or caps != result["capped"]:
        raise ValueError("Aggregate battle counts differ")
    audited = []
    for label, row in [("blind", result["blind"])] + [
        (f"width-{t['width']}-seed-{t['seed']}-budget-{c['size']}", c)
        for t in result["trials"]
        for c in t["checkpoints"]
    ]:
        key = (*row["team"], row["player"])
        selection, _ = cache["selection", key]
        fresh, picks = cache["test", key]
        if sum(selection) != row["wins"] or sum(fresh) != row["test"]["wins"]:
            raise ValueError("Finalist score differs")
        blocks = [sum(fresh[i : i + 7]) for i in range(0, len(fresh), 7)]
        run = longest = 0
        for win in fresh:
            run = run + 1 if win else 0
            longest = max(longest, run)
        if row["test"] != dict(
            wins=sum(fresh), blocks=blocks, clears=blocks.count(7), longest=longest
        ):
            raise ValueError("Fresh summary differs")
        audited.append(
            dict(
                label=label,
                team=row["team"],
                player=row["player"],
                selection_wins=sum(selection),
                fresh_wins=sum(fresh),
                fresh_games=len(fresh),
                picks=picks,
            )
        )
    return dict(
        battles=total,
        capped=caps,
        unique_evaluations=len(cache),
        finalists=audited,
        limitation="Verifies retained winners and score aggregation; does not replay engine state or prove species pick optimality",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.run / "duel.json").read_text())
    with (args.run / "trace.jsonl").open() as trace:
        check = recount(result, (json.loads(line) for line in trace))
    args.out.write_text(json.dumps(check, indent=2) + "\n")


if __name__ == "__main__":
    main()
