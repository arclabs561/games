import json

import pytest

from pokemon.gallery_server import Gallery, digest, snapshot


def test_verified_reload(tmp_path):
    base = tmp_path.resolve()
    out = base / "plot-review"
    out.mkdir()

    def publish(data):
        source = out / "source.json"
        source.write_text(json.dumps({"outputs": {"plot-review/index.html": digest(data)}}))

    file = out / "index.html"
    file.write_bytes(b"<head></head>../coverage/coverage.png")
    publish(file.read_bytes())
    gallery = Gallery(base)
    old, files = gallery.get()
    assert set(files) == {"version", "index.html", "source.json"}
    assert b"../coverage" not in files["index.html"][1]
    assert old.encode() in files["index.html"][1]
    file.write_bytes(b"new")
    publish(b"unfinished")
    assert gallery.get()[0] == old
    publish(b"new")
    assert gallery.get()[0] != old


def test_no_escape_or_unlisted_files(tmp_path):
    base = tmp_path.resolve()
    (base / "plot-review").mkdir()
    secret = base / "notes.md"
    secret.write_bytes(b"private")
    (base / "plot-review/index.html").symlink_to(secret)
    for key in [
        "plot-review/../notes.md",
        "notes.md",
        "plot-review/index.html",
        "scale-run/manifest.json",
    ]:
        receipt = json.dumps({"outputs": {key: digest(secret.read_bytes())}}).encode()
        with pytest.raises(ValueError):
            snapshot(base, receipt)


def test_registered_mirror_survives_restart(tmp_path):
    from pokemon.gallery_login import sync

    base = tmp_path.resolve()
    store = base / "store"
    store.mkdir()
    out = base / "plot-review"
    out.mkdir()
    assert not sync(base, store)
    (store / "source-path").write_text(str(base))
    for data in (b"first", b"next"):
        (out / "index.html").write_bytes(data)
        (out / "source.json").write_text(
            json.dumps({"outputs": {"plot-review/index.html": digest(data)}})
        )
        assert sync(base, store)
        if data == b"first":
            live = Gallery(store, mirror=True)
        assert live.get()[1]["index.html"][1].startswith(data)
        assert Gallery(store, mirror=True).get()[0] == live.get()[0]
    (out / "index.html").write_bytes(b"partial")
    with pytest.raises(ValueError):
        sync(base, store)
    assert Gallery(store, mirror=True).get()[1]["index.html"][1].startswith(b"next")


def test_live_board_serves_counters_only(tmp_path):
    from pokemon.gallery_server import progress_bytes

    file = tmp_path / "replay-progress.json"
    expected = dict(
        done=5, total=320, rescues=2, risks=1, alternatives=300, updated=1, status="running"
    )
    for invalid in (
        dict(expected, path="private"),
        dict(expected, risks=4),
        dict(expected, status="other"),
        dict(expected, done=True),
    ):
        file.write_text(json.dumps(invalid))
        assert progress_bytes(tmp_path) is None
    file.write_text(json.dumps(expected))
    assert json.loads(progress_bytes(tmp_path)) == expected
