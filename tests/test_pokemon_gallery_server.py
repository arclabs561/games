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
