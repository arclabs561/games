from pokemon.race_snapshot import paired


def test_running_snapshot_requires_both_arms(tmp_path):
    path = tmp_path / "races.jsonl"
    path.write_text(
        '{"seed":1,"generation":1,"arm":"evolution","champion":[]}\n'
        '{"seed":1,"generation":1,"arm":"random","champion":[]}\n'
        '{"seed":1,"generation":2,"arm":"evolution","champion":[]}\n'
        '{"seed":1,"generation":2,"arm":"random"'
    )
    assert list(paired(path)) == [(1, 1)]
