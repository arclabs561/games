"""C11 Part B replay: named answers, provenance, and refusal of mismatched evidence."""

import json

import pytest

from codenames import c4, c11, c11_items
from codenames import human_pilot as hp
from codenames.human_pilot import OUT
from codenames.llm import guesser_prompt


def materials():
    return tuple(json.loads((OUT / p).read_text()) for p in ("boards.json", "key.json"))


def test_reviewed_aggregate_and_material_binding(tmp_path):
    boards, key = materials()
    result = c11_items.verified(boards, key)
    assert result is not None
    assert result["models"]["gpt-oss-120b"]["estimate"]["mean"] == -0.225
    assert result["models"]["llama-3.3-70b"]["estimate"]["mean"] == -0.175
    assert result["pooled"]["estimate"]["mean"] == -0.2
    for row in [*result["models"].values(), result["pooled"]]:
        assert sum(row["board_differences"]) / 40 == pytest.approx(row["estimate"]["mean"])
    assert c11_items.verified(boards | {"board_seed": 1}, key) is None
    assert c11_items.verified(boards, key | {"plan": "wrong"}) is None
    missing = tmp_path / "missing.json"
    assert c11_items.verified(boards, key, missing) is None
    missing.write_text(json.dumps(result | {"schema": 2}))
    assert c11_items.verified(boards, key, missing) is None
    missing.write_text((OUT / "benchmark.json").read_text())
    assert c11_items.verified(boards, key, missing) is None


def test_reissued_ids_require_the_same_deals_and_clues():
    historical, key = materials()
    texts = hp.materials(*hp.rebuild(key), order_seed=hp.PLAY_ORDER_SEED)
    boards, live_key = map(json.loads, texts[:2])
    assert historical["items"] != boards["items"]
    assert c11_items.verified(boards, live_key) == c11_items.verified(historical, key)
    assert c11_items.verified(boards, key) is None
    boards["items"][0]["count"] += 1
    assert c11_items.verified(boards, live_key) is None


def test_replay_stops_after_named_team_word_and_validates_logs(tmp_path):
    boards, key = materials()
    records, cells = [], []
    for identity, board in c11.item_targets()["items"]:
        word = next(w for w, k in zip(board.words, board.kinds, strict=True) if k == "T")
        seed, index, clue, count = identity
        record = {
            "tag": {"part": "items", "seed": seed, "board": index, "clue": clue, "count": count},
            "usage": {},
            "reply": word,
        }
        record["prompt"] = guesser_prompt(clue, count, board.unrevealed())
        records.append(record)
        found, value = c4.play_turn(
            board, c4.read_ranking(word, board.unrevealed())["ranking"], count
        )
        cells.append(f"{found}/{value:g}")
    logs = {m: tmp_path / f"{m}.jsonl" for m in c11.GUESSERS}
    guesses = {("items", m, c11.ITEM_SEED, 0): cells for m in c11.GUESSERS}

    def write(rows):
        for model, path in logs.items():
            path.write_text(
                "\n".join(json.dumps(r | {"model": c4.MODELS[model].repo}) for r in rows) + "\n"
            )

    write(records)
    result = c11_items.replay(logs, boards, key, guesses)
    # Every named prefix is exactly one team word: both arms score 1 on every board.
    for row in result["models"].values():
        assert row["board_differences"] == [0] * 40
        assert row["counts"]["score_changed"] > 0
    write(records + [records[0]])
    with pytest.raises(ValueError, match="retry"):
        c11_items.replay(logs, boards, key, guesses)
    write(records[:-1])
    with pytest.raises(ValueError, match="missing"):
        c11_items.replay(logs, boards, key, guesses)
    write(records)
    wrong = {**guesses, ("items", c11.GUESSERS[0], c11.ITEM_SEED, 0): ["99/99"] + cells[1:]}
    with pytest.raises(ValueError, match="historical"):
        c11_items.replay(logs, boards, key, wrong)
    failed = {
        "tag": records[0]["tag"],
        "errors": ["synthetic failure"],
        "prompt": records[0]["prompt"],
    }
    write([failed, *records])
    assert (
        c11_items.replay(logs, boards, key, guesses)["models"][c11.GUESSERS[0]]["counts"]["retried"]
        == 1
    )
