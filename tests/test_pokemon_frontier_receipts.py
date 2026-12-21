import json

from pokemon.frontier_receipts import collect


def test_receipt_excludes_host_data_and_active_counts(tmp_path):
    for folder in ("tower-night", "tower-ecology", "scale-run"):
        run = tmp_path / folder
        run.mkdir()
        config = dict(
            engine="engine",
            workers=14,
            emerald="emerald",
            source={},
            archive="archive",
            python="python",
            schedule="16",
            deadline=10,
            pool={},
        )
        manifest = dict(
            revision="revision", host="secret-host", pid=999, command="/secret/path", **config
        )
        if folder == "scale-run":
            manifest["config"] = config
        (run / "manifest.json").write_text(json.dumps(manifest))
        (run / "progress.json").write_text('{"games":999999}')
        (run / "results.json").write_text(
            json.dumps(
                dict(
                    games=100,
                    stats=dict(selected=dict(rates=[0.5, 0.4], perfect=[1, 0])),
                    interval=[-0.1, 0.2],
                )
            )
        )
        (run / "races.jsonl").write_text("trace")
    result = collect(tmp_path)
    text = json.dumps(result)
    assert "secret" not in text and "999999" not in text
    assert result["runs"][2]["status"] == "in_progress_at_receipt"
    assert "games" not in result["runs"][2]
    assert result["runs"][0]["games"] == 100
    before = result["runs"][0]["races_sha256"]
    (tmp_path / "tower-night/races.jsonl").write_text("changed")
    assert collect(tmp_path)["runs"][0]["races_sha256"] != before
