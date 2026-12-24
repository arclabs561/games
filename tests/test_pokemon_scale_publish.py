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
