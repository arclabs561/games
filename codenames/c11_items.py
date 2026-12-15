"""Replay the original C11 Part B model calls; retain only aggregate results.

Usage: python -m codenames.c11_items LOG_GPT LOG_LLAMA
The logs stay outside the repository. No human responses are read here.
"""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from codenames import c4, c11
from codenames.c4score import bootstrap, rounded
from codenames.human_pilot import OUT, PLAY_ORDER_SEED, materials, rebuild
from codenames.llm import guesser_prompt

REPLAY = OUT / "model-replay.json"
# Pin the reviewed aggregate, not a caller-supplied status label.
VERIFIED_SHA256 = "42d9bccc45a20085c3ed00f712856e1998d47389384941eac9aad0c9a7670516"


def digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def replay(logs: dict[str, Path], boards: dict, key: dict, guesses: dict) -> dict:
    """Require the original item identities, retry policy and all padded scores."""
    if set(logs) != set(c11.GUESSERS):
        raise ValueError("both preregistered model logs are required")
    targets = c11.item_targets()["items"]
    committed = json.loads((OUT / "boards.json").read_text())
    if boards != committed or key != json.loads((OUT / "key.json").read_text()):
        raise ValueError("Part B item edition differs from the committed materials")
    expected = {k: b for k, b in targets}
    if len(expected) != 80 or len(targets) != 80:
        raise ValueError("Part B requires 80 distinct item identities")
    models: dict = {}
    sources = {}
    for model in c11.GUESSERS:
        records = defaultdict(list)
        raw = logs[model].read_bytes()
        sources[model] = hashlib.sha256(raw).hexdigest()
        for line in raw.splitlines():
            rec = json.loads(line)
            tag = rec["tag"]
            if tag["part"] == "items":
                identity = tag["seed"], tag["board"], tag["clue"], tag["count"]
                if identity not in expected:
                    raise ValueError("unexpected Part B item identity")
                if rec.get("model") != c4.MODELS[model].repo:
                    raise ValueError("Part B model identity differs from the requested model")
                if rec.get("prompt") != guesser_prompt(
                    identity[2], identity[3], expected[identity].unrevealed()
                ):
                    raise ValueError("Part B prompt differs from the tagged item")
                records[identity].append(rec)
        if set(records) != set(expected):
            raise ValueError("Part B log is missing an item")
        values, counts = {}, Counter()
        for j, ((identity, board), item) in enumerate(zip(targets, boards["items"], strict=True)):
            calls = records[identity]
            first = c11.status_of(calls[0], board.unrevealed())
            if len(calls) != 1 + (first in c11.RESENT):
                raise ValueError("Part B retry count violates send_all policy")
            rec = calls[-1]
            status = c11.status_of(rec, board.unrevealed())
            if status not in c11.ANSWERED:
                raise ValueError("Part B final reply is not scoreable")
            parsed = c4.read_ranking(rec["reply"], board.unrevealed())
            padded = c4.play_turn(board, parsed["ranking"], identity[3])
            historic = c11.read_cell(guesses["items", model, c11.ITEM_SEED, 0][j])
            if historic != (*padded, status == "cut"):
                raise ValueError("Part B replay differs from a historical padded score")
            prefix = c4.play_turn(board, parsed["ranking"][: parsed["named"]], identity[3])
            counts["answered"] += 1
            counts["retried"] += len(calls) - 1
            counts["score_changed"] += prefix != padded
            counts["reached_appended_word"] += (
                parsed["named"] < identity[3] and prefix[0] == parsed["named"]
            )
            values[item["board"], key["items"][item["item"]]] = prefix[1]
        diffs = [values[i, "P"] - values[i, "F"] for i in range(40)]
        models[model] = {
            "status": "verified_named_only_replay",
            "board_differences": diffs,
            "estimate": bootstrap(diffs),
            "counts": dict(counts),
        }
    pooled = [sum(models[m]["board_differences"][i] for m in c11.GUESSERS) / 2 for i in range(40)]
    return rounded(
        {
            "schema": 1,
            "boards_sha256": digest(boards),
            "key_sha256": digest(key),
            "source_sha256": sources,
            "scoring": "named-only; final permitted retry; all 160 padded scores matched",
            "models": models,
            "pooled": {"board_differences": pooled, "estimate": bootstrap(pooled)},
        },
        8,
    )


def verified(boards: dict, key: dict, path: Path = REPLAY) -> dict | None:
    """Withhold comparisons if the reviewed replay or material edition is absent."""
    if not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != VERIFIED_SHA256:
        return None
    data = json.loads(raw)
    if data["boards_sha256"] == digest(boards) and data["key_sha256"] == digest(key):
        return data
    # prepare changes the IDs and presentation order. Scores are paired by
    # board number and policy, so require the exact reissue of the pinned game.
    if boards.get("order_seed") != PLAY_ORDER_SEED:
        return None
    original = json.loads((OUT / "key.json").read_text())
    if data["key_sha256"] != digest(original):
        return None
    archived = json.loads((OUT / "boards.json").read_text())
    if data["boards_sha256"] != digest(archived) or boards["boards"] != archived["boards"]:
        return None
    issued, issued_key, _ = materials(*rebuild(original), order_seed=PLAY_ORDER_SEED)
    if boards != json.loads(issued) or key != json.loads(issued_key):
        return None
    return data


if __name__ == "__main__":
    paths = dict(zip(c11.GUESSERS, map(Path, sys.argv[1:]), strict=True))
    result = replay(
        paths,
        json.loads((OUT / "boards.json").read_text()),
        json.loads((OUT / "key.json").read_text()),
        c11.read_guesses(c11.GUESSES.read_text()),
    )
    REPLAY.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({m: v["estimate"] for m, v in result["models"].items()}))
