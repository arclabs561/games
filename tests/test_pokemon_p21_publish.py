import json

import pytest

from pokemon import p21_publish
from pokemon.gallery_server import digest, snapshot


def test_checkpoint_preserves_verified_outputs(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    out = base / "plot-review"
    out.mkdir()
    files = {"index.html": b"existing", "p18.html": b"old", "image.png": b"image"}
    for name, body in files.items():
        (out / name).write_bytes(body)
    receipt = dict(outputs={"plot-review/" + n: digest(b) for n, b in files.items()})
    (out / "source.json").write_text(json.dumps(receipt))
    monkeypatch.setattr(p21_publish, "render", lambda r, _: (json.dumps(r), "training"))
    monkeypatch.setattr(p21_publish.p18_results, "render", lambda _: ("unused", "new"))
    synced = []
    monkeypatch.setattr(p21_publish.gallery_login, "sync", lambda b: synced.append(b))
    report = dict(status="training", games=0, samples=0, teams=[], checkpoints=[])
    p21_publish.publish(base, base, report)
    current = (out / "source.json").read_bytes()
    _, served = snapshot(base, current)
    assert served["index.html"][1].startswith(b"existing")
    assert served["p18.html"][1].startswith(b"new")
    assert served["image.png"][1] == b"image"
    assert set(served) == {
        "index.html",
        "p18.html",
        "image.png",
        "training.json",
        "training.html",
        "source.json",
        "version",
    }
    assert json.loads((out / "training.json").read_bytes()) == report
    assert synced == [base]
    (out / "image.png").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Partial"):
        p21_publish.publish(base, base, dict(report, games=1))
    assert (out / "source.json").read_bytes() == current


def test_available_keeps_published_checkpoint(tmp_path):
    (tmp_path / "plot-review").mkdir()
    (tmp_path / "p21-run").mkdir()
    (tmp_path / "plot-review/training.json").write_text('{"games":1}')
    (tmp_path / "p21-run/report.json").write_text('{"games":2}')
    assert p21_publish.available(tmp_path) == {"games": 1}
