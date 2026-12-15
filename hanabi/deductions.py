"""Which plays become safe only when we count several hidden slots together?

uv run python -m hanabi.deductions PATH_TO_AH2AC2

Use the four files from hanabi.matched. Count turns before the recorded
moves. Use no convention.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from hanabi.humans_data import REVISION, decode, load
from hanabi.llm import possible_values, slot_candidates
from hanabi.rules import Rules, State, card_name, copies, new_game, playable, step

OUT = Path(__file__).parent / "results"


def singles(state: State, player: int) -> list[list[int]]:
    """Use every deduction from a single known card, repeating until nothing changes."""
    choices, seen = slot_candidates(state, player)
    while True:
        fixed = Counter(c[0] for c in choices if len(c) == 1)
        exhausted = {t for t, n in fixed.items() if n + seen[t] == copies(t, state.rules)}
        reduced = [c if len(c) == 1 else [t for t in c if t not in exhausted] for c in choices]
        if reduced == choices:
            return choices
        choices = reduced


def safe_slots(state: State, choices: list[list[int]]) -> set[int]:
    """Slots whose every remaining card can be played now."""
    assert all(choices)
    return {
        i
        for i, cards in enumerate(choices)
        if all(playable(t, state.board, state.rules) for t in cards)
    }


def new_plays(state: State) -> tuple[bool, list[int]]:
    """Did any list shrink? Which slots then became certain to play safely?"""
    before = singles(state, state.current)
    after = possible_values(state, state.current)

    for old, new in zip(before, after, strict=True):
        assert new and set(new) <= set(old)
    return before != after, sorted(safe_slots(state, after) - safe_slots(state, before))


def labels(slots: list[list[int]], rules: Rules) -> list[list[str]]:
    return [[card_name(t, rules) for t in slots[i]] for i in (0, 1, 3)]


def survey(folder: Path) -> dict:
    source = json.loads((OUT / "matched.json").read_text())
    assert source["revision"] == REVISION
    for name, digest in source["sha256"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    result = {"revision": REVISION, "players": {}}
    for n in (2, 3):
        rules = Rules(players=n)
        rows = load(folder, n)
        counts = Counter()
        for game in rows:
            state = new_game(rules, list(game.deck))
            game_new_safe = False
            game_first_safe = False
            for turn, code in enumerate(game.actions, 1):
                assert not state.over
                player = state.current
                refined, safe = new_plays(state)
                action = decode(code, player, rules)
                used = action.kind == "play" and action.index in safe
                counts["turns"] += 1
                counts["refined"] += refined
                counts["newly_safe"] += bool(safe)
                first_safe = bool(safe) and not safe_slots(state, singles(state, player))
                counts["first_safe"] += first_safe
                game_new_safe |= bool(safe)
                game_first_safe |= first_safe
                counts["played"] += used
                if n == 2 and game.game_id == 7811 and turn == 54:
                    result["example"] = {
                        "game": game.game_id,
                        "turn": turn,
                        "slots": [1, 2, 4],
                        "singles": labels(singles(state, player), rules),
                        "joint": labels(possible_values(state, player), rules),
                        "piles": state.board.copy(),
                        "deck_left": state.deck_left,
                        "played_newly_safe_slot": used and action.index == 3,
                    }
                event = step(state, action)
                if used:
                    assert event.success
            assert state.score == game.score
            counts["games_with_new_safe"] += game_new_safe
            counts["games_with_first_safe"] += game_first_safe
        result["players"][str(n)] = {"games": len(rows), **counts}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    data = survey(parser.parse_args().folder)
    (OUT / "deductions.json").write_text(json.dumps(data, indent=2) + "\n")
