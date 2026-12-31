import json
import os
from itertools import count

import pytest

from pokemon.gallery_server import Gallery, digest, snapshot


def test_verified_reload(tmp_path):
    base = tmp_path.resolve()
    out = base / "plot-review"
    out.mkdir()
    times = count(1)

    def publish(data):
        source = out / "source.json"
        source.write_text(json.dumps({"outputs": {"plot-review/index.html": digest(data)}}))
        # The gallery knows a new receipt by its time, and a coarse clock gives quick writes the same one.
        os.utime(source, ns=(0, next(times) * 10**9))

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


def test_census_counters_are_bounded_and_cannot_include_private_fields(tmp_path):
    from pokemon.gallery_server import census_progress_bytes

    expected = dict(
        done=5, total=1819400, games=300, updated=1, screened=5, field=1499784, stage="screen"
    )
    file = tmp_path / "census-progress.json"
    assert census_progress_bytes(tmp_path) is None
    for change in (
        {"path": "/private/run"},
        {"done": True},
        {"total": 1819401},
        {"games": 127358001},
        {"done": 1819401},
        {"screened": 1499785},
        {"field": 1499785},
        {"updated": -1},
        {"stage": "secret"},
        {"games": 3.0},
        {"updated": 2**40},
    ):
        file.write_text(json.dumps(dict(expected, **change)))
        assert census_progress_bytes(tmp_path) is None
    for stage in (
        "preparing",
        "queued",
        "screen",
        "retest",
        "test",
        "complete",
        "failed",
        "stopped",
    ):
        file.write_text(json.dumps(dict(expected, stage=stage)))
        assert json.loads(census_progress_bytes(tmp_path)) == dict(expected, stage=stage)
    file.write_text(" " * 513)
    assert census_progress_bytes(tmp_path) is None
    file.write_text("{")
    assert census_progress_bytes(tmp_path) is None


def test_census_rejects_links(tmp_path):
    from pokemon.gallery_server import census_progress_bytes

    other = tmp_path / "other.json"
    other.write_text("{}")
    (tmp_path / "census-progress.json").symlink_to(other)
    assert census_progress_bytes(tmp_path) is None


def test_census_endpoint_reads_only_the_mirror_counter_file(tmp_path):
    from io import BytesIO
    from types import SimpleNamespace

    from pokemon.gallery_server import handler

    expected = dict(
        done=0, total=1819400, games=0, updated=1, screened=0, field=1499784, stage="queued"
    )
    file = tmp_path / "census-progress.json"
    file.write_text(json.dumps(expected))
    for mirror, valid, code in ((True, True, 200), (False, True, 404), (True, False, 404)):
        if not valid:
            file.write_text(json.dumps(dict(expected, secret="never expose")))
        gallery = SimpleNamespace(base=tmp_path, mirror=mirror, get=lambda: ("revision", {}))
        cls = handler(gallery)
        request = object.__new__(cls)
        request.path = "/pokemon/census-progress.json"
        request.headers = {}
        request.wfile = BytesIO()
        responses = []
        request.send_response = responses.append
        request.send_error = responses.append
        request.send_header = lambda *args: None
        request.end_headers = lambda: None
        request.respond(True)
        assert responses == [code]
        if code == 200:
            assert json.loads(request.wfile.getvalue()) == expected
        else:
            assert request.wfile.getvalue() == b""


def test_ordered_census_limits_and_stage_are_isolated(tmp_path):
    from pokemon.gallery_server import census_progress_bytes

    file = tmp_path / "census-progress.json"
    expected = dict(
        done=10300000,
        total=10300000,
        games=721000000,
        updated=1,
        screened=8998704,
        field=8998704,
        stage="orders",
    )
    file.write_text(json.dumps(expected))
    assert json.loads(census_progress_bytes(tmp_path)) == expected
    for change in (
        {"total": 10300001},
        {"done": 10300001},
        {"games": 721000001},
        {"screened": 8998705},
        {"field": 8998703},
        {"field": 0},
        {"stage": []},
        {"stage": "unknown"},
    ):
        file.write_text(json.dumps(dict(expected, **change)))
        assert census_progress_bytes(tmp_path) is None
    file.write_text(
        json.dumps(
            dict(done=0, total=0, games=0, updated=1, screened=0, field=1499784, stage="orders")
        )
    )
    assert census_progress_bytes(tmp_path) is None


def test_rate_window_counts_only_new_work_and_expires(tmp_path):
    from pokemon.gallery_server import CensusRates

    window = CensusRates(tmp_path)
    file = tmp_path / "census-progress.json"

    def sample(t, work, **changes):
        state = dict(
            stage="screen",
            field=8998704,
            screened=1499784 + work,
            total=7498920,
            done=work,
            games=45556 + work * 10,
            updated=t,
        )
        file.write_text(json.dumps({**state, **changes}))
        window.tick(t)

    for t in range(0, 180, 15):
        sample(t, 1000)
    assert window.latest is None
    sample(180, 4600)
    assert json.loads(window.latest or b"null") == dict(
        stage="screen", field=8998704, asof=180, seconds=180, attempts=3600, games=36000, done=4600
    )
    for t in range(195, 1201, 15):
        sample(t, 4600)
    assert json.loads(window.latest or b"null")["attempts"] == 0
    assert json.loads(window.latest or b"null")["seconds"] == 900
    sample(1215, 4800, stage="retest")
    assert window.latest is None and len(window.samples) == 1
    sample(1230, 0, stage="retest")
    assert len(window.samples) == 1
    sample(1250, 50, updated=600)
    assert not window.samples
    sample(1300, 100, unapproved=1)
    assert not window.samples


def order_trend_fixture():
    return dict(updated=123, blocks=[[1499784 // 1465, 0, 0]], totals=[0] * 360)


def test_order_trend_boundary_rejects_unapproved_or_invalid_data(tmp_path):
    from pokemon.gallery_server import order_trends_bytes

    path = tmp_path / "order-trends.json"
    assert order_trends_bytes(tmp_path) is None
    valid = order_trend_fixture()
    path.write_text(json.dumps(valid))
    assert json.loads(order_trends_bytes(tmp_path)) == valid
    full = dict(
        valid,
        blocks=[[((i + 1) * 1499784 // 1465 - i * 1499784 // 1465), 0, 0] for i in range(1465)],
        totals=[10**12] * 360,
    )
    path.write_text(json.dumps(full))
    assert json.loads(order_trends_bytes(tmp_path)) == full
    n = valid["blocks"][0][0]
    for patch in (
        {"private": "never expose"},
        {"updated": True},
        {"updated": -1},
        {"updated": 2**40},
        {"blocks": []},
        {"blocks": [None]},
        {"blocks": [[n + 1, 0, 0]]},
        {"blocks": [[n, True, 0]]},
        {"blocks": [[n, 6 * n + 1, 0]]},
        {"blocks": [[n, 0, 3 * n + 1]]},
        {"blocks": [[n, -1, 0]]},
        {"blocks": full["blocks"] + [[n, 0, 0]]},
        {"totals": [0] * 359},
        {"totals": [0] * 361},
        {"totals": [False] * 360},
        {"totals": [10**12 + 1] * 360},
        {"totals": [-1] * 360},
        {"totals": {}},
    ):
        path.write_text(json.dumps(dict(valid, **patch)))
        assert order_trends_bytes(tmp_path) is None
    for body in ("[", "null", "{}" + " " * (512 * 1024)):
        path.write_text(body)
        assert order_trends_bytes(tmp_path) is None


def test_order_trends_rejects_symlink(tmp_path):
    from pokemon.gallery_server import order_trends_bytes

    source = tmp_path / "source"
    source.write_text(json.dumps(order_trend_fixture()))
    (tmp_path / "order-trends.json").symlink_to(source)
    assert order_trends_bytes(tmp_path) is None


def test_order_trends_requires_valid_mirror_data_even_with_stale_publication(tmp_path):
    from io import BytesIO
    from types import SimpleNamespace

    from pokemon.gallery_server import handler

    expected = order_trend_fixture()
    file = tmp_path / "order-trends.json"
    stale = {"order-trends.json": ("application/json", b"stale", None)}
    for mirror, valid, code in ((True, True, 200), (False, True, 404), (True, False, 404)):
        file.write_text(json.dumps(expected if valid else dict(expected, secret="forbidden")))
        gallery = SimpleNamespace(base=tmp_path, mirror=mirror, get=lambda: ("revision", stale))
        request = object.__new__(handler(gallery))
        request.path = "/pokemon/order-trends.json"
        request.headers = {}
        request.wfile = BytesIO()
        responses = []
        request.send_response = responses.append
        request.send_error = responses.append
        request.send_header = lambda *args: None
        request.end_headers = lambda: None
        request.respond(True)
        assert responses == [code]
        assert (
            json.loads(request.wfile.getvalue()) == expected
            if code == 200
            else not request.wfile.getvalue()
        )


def test_compression_waits_for_demand_and_never_crosses_snapshots(tmp_path, monkeypatch):
    import gzip

    from pokemon.gallery_server import snapshot

    base = tmp_path.resolve()
    (base / "plot-review").mkdir()
    page = base / "plot-review/index.html"
    calls = []
    original = gzip.compress

    def compress(body, **kwargs):
        calls.append(len(body))
        return original(body, **kwargs)

    monkeypatch.setattr(gzip, "compress", compress)

    def publish(data):
        page.write_bytes(data)
        receipt = json.dumps({"outputs": {"plot-review/index.html": digest(data)}}).encode()
        return snapshot(base, receipt)[1]["index.html"]

    first = publish(b"A" * 5000)
    second = publish(b"B" * 5000)
    assert calls == []
    assert gzip.decompress(first[2]()) == first[1]
    assert gzip.decompress(first[2]()) == first[1]
    assert gzip.decompress(second[2]()) == second[1]
    assert calls == [len(first[1]), len(second[1])]
