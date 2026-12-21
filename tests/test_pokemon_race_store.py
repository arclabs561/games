import json

import pytest

from pokemon.race_store import Store


def test_reopen_and_immutable_records(tmp_path):
    store = Store(tmp_path)
    assert store.latest() == (0, None)
    state = {"rng": [1, 2], "population": {"x": 3}}
    store.commit(1, state, {"wins": [0, 1]})
    state["rng"].append(9)
    again = Store(tmp_path)
    assert again.latest() == (1, {"rng": [1, 2], "population": {"x": 3}})
    assert again.read(1)[1] == {"wins": [0, 1]}
    with pytest.raises(ValueError):
        again.commit(1, {}, {})
    with pytest.raises(ValueError):
        again.commit(3, {}, {})
    again.commit(2, {"next": True}, {})
    assert Store(tmp_path).latest() == (2, {"next": True})


def test_failure_before_rename_preserves_stage(tmp_path, monkeypatch):
    import pokemon.race_store as mod

    store = Store(tmp_path)
    original = mod._write

    def fail(path, data):
        if path.name == "receipt.json":
            raise OSError("power loss")
        original(path, data)

    monkeypatch.setattr(mod, "_write", fail)
    with pytest.raises(OSError):
        store.commit(1, {}, {})
    assert Store(tmp_path).latest() == (0, None)
    assert len(list(tmp_path.glob(".stage-*"))) == 1
    monkeypatch.setattr(mod, "_write", original)
    store.commit(1, {"ok": 1}, {})
    assert len(list(tmp_path.glob(".stage-*"))) == 1


def test_failure_after_rename_recovers_generation(tmp_path, monkeypatch):
    store = Store(tmp_path)
    store.commit(1, {"one": 1}, {})

    def fail(step):
        raise OSError("pointer interrupted")

    monkeypatch.setattr(store, "_publish", fail)
    with pytest.raises(OSError):
        store.commit(2, {"two": 2}, {"games": 8})
    assert json.loads((tmp_path / "latest.json").read_text())["step"] == 1
    recovered = Store(tmp_path)
    assert recovered.latest() == (2, {"two": 2})
    assert recovered.read(2)[1] == {"games": 8}


def test_corruption_and_bad_pointer_fail_closed(tmp_path):
    store = Store(tmp_path)
    store.commit(1, {}, {})
    path = tmp_path / "000000000001" / "state.json.gz"
    with path.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        Store(tmp_path)


def test_no_record_created_for_invalid_serialization(tmp_path):
    store = Store(tmp_path)
    with pytest.raises(ValueError):
        store.commit(1, {"bad": float("nan")}, {})
    assert list(tmp_path.iterdir()) == []


def test_gap_rejected(tmp_path):
    (tmp_path / "000000000002").mkdir()
    with pytest.raises(ValueError, match="gap"):
        Store(tmp_path)
