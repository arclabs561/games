import hashlib

import pytest

from pokemon.scale_publish import prefix_digest, receipt_chain


def test_prefix_is_independent_of_live_appends(tmp_path):
    journal = tmp_path / "races.jsonl"
    journal.write_bytes(b"a\nb\nc")
    assert prefix_digest(journal, 2) == hashlib.sha256(b"a\nb\n").hexdigest()
    with pytest.raises(ValueError, match="incomplete"):
        prefix_digest(journal, 3)
    journal.write_bytes(b"a\nb\nc\n")
    assert prefix_digest(journal, 2) == hashlib.sha256(b"a\nb\n").hexdigest()


def test_receipt_chain_rejects_step_mismatch_and_changes_on_edit(tmp_path):
    folder = tmp_path / "checkpoints" / "000000000001"
    folder.mkdir(parents=True)
    path = folder / "receipt.json"
    path.write_text('{"step":1,"payload":"abc"}')
    before = receipt_chain(tmp_path, 1)
    path.write_text('{"step":1,"payload":"def"}')
    assert receipt_chain(tmp_path, 1) != before
    path.write_text('{"step":2}')
    with pytest.raises(ValueError, match="sequence"):
        receipt_chain(tmp_path, 1)


def test_refinement_embeds_compact_styles_and_opponent_route(tmp_path):
    from pokemon.scale_publish import render_studies

    study = {"opponents": [[[53, ["Bellsprout", "Nincada", "Ariados"]]]]}
    render_studies(tmp_path, {"refinement": study}, {})
    html = (tmp_path / "refinement.html").read_text()
    assert html.count(".delta-chart { max-width: 540px") == 1
    assert 'id="route"' in html
    assert '"opponents":[[[53,["Bellsprout","Nincada","Ariados"]]]]' in html


def test_streak_gallery_keeps_the_200_scores_with_the_correct_trio():
    import json
    from pathlib import Path

    from pokemon.scale_review import streak_gallery

    results = Path(__file__).parents[1] / "pokemon/results"
    finalists = json.loads((results / "p76.json").read_bytes())["finalists"]
    repeat = json.loads((results / "p78.json").read_bytes())
    names = {m["species"] for f in finalists for m in f["team"]}
    images = dict.fromkeys(names, "portrait")
    teams = streak_gallery(finalists, repeat, images)["teams"]
    first = min(teams, key=lambda t: t["rank"])
    other = max(teams, key=lambda t: t["silver"])
    assert [m["species"] for m in first["team"]] == ["Metagross", "Latios", "Dodrio"]
    assert (sum(first["scores"]), first["silver"], other["silver"]) == (5905, 49, 53)
    assert sum(x > y for x, y in zip(first["scores"], other["scores"], strict=True)) == 95
    finalists[1], finalists[2] = finalists[2], finalists[1]
    with pytest.raises(ValueError, match="team order"):
        streak_gallery(finalists, repeat, images)


def small_streak_field():
    from copy import deepcopy

    team = [{"species": name, "level": 50} for name in ("Abra", "Ditto", "Pikachu")]
    finalists = [dict(seed=i, arm="mate", team=deepcopy(team)) for i in range(3)]
    repeat = dict(
        summary=dict(
            teams=[
                dict(index=i, seed=i, arm="mate", mean=999, rank=99, silver={"wins": 999})
                for i in range(3)
            ]
        ),
        rows=[dict(i=10, scores=[35, 30, 1]), dict(i=20, scores=[5, 10, 0])],
    )
    return finalists, repeat, dict.fromkeys(("Abra", "Ditto", "Pikachu"), "sprite")


def test_streak_gallery_derives_tied_ranks_and_changed_results():
    from pokemon.scale_review import streak_gallery

    args = small_streak_field()
    result = streak_gallery(*args)
    assert result["level"] == 50
    assert [t["rank"] for t in result["teams"]] == [1, 1, 3]
    assert [t["silver"] for t in result["teams"]] == [1, 0, 0]
    assert [t["mean"] for t in result["teams"]] == [20, 20, 0.5]
    args[1]["rows"][1]["scores"][2] = 70
    changed = streak_gallery(*args)
    assert [t["rank"] for t in changed["teams"]] == [2, 2, 1]
    assert changed["teams"][2]["mean"] == 35.5


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 71, True, 1.5])
def test_streak_gallery_rejects_invalid_scores(bad):
    from pokemon.scale_review import streak_gallery

    args = small_streak_field()
    args[1]["rows"][0]["scores"][0] = bad
    with pytest.raises(ValueError, match="Invalid streak score"):
        streak_gallery(*args)


def test_streak_gallery_rejects_partial_rows_and_mixed_levels():
    from pokemon.scale_review import streak_gallery

    args = small_streak_field()
    args[1]["rows"][0]["scores"].pop()
    with pytest.raises(ValueError, match="Incomplete score row"):
        streak_gallery(*args)
    args = small_streak_field()
    args[0][1]["team"][1]["level"] = 100
    with pytest.raises(ValueError, match="Mixed levels"):
        streak_gallery(*args)
    args = small_streak_field()
    args[1]["rows"][1]["i"] = 10
    with pytest.raises(ValueError, match="Invalid route ID"):
        streak_gallery(*args)
