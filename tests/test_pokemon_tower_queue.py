import json
import time

import pytest

from pokemon.tower_queue import EXPECTED, ready


def test_queue_needs_successful_full_run(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"config": {"deadline": time.time() + 1000}})
    )
    status = tmp_path / "progress.json"
    status.write_text('{"status":"running"}')
    assert not ready(tmp_path, time.time())
    with pytest.raises(RuntimeError):
        ready(tmp_path, time.time() + 700)
    status.write_text(json.dumps(dict(status="completed", games=EXPECTED)))
    results = tmp_path / "results.json"
    results.write_text(json.dumps(dict(fixture=True, games=EXPECTED)))
    with pytest.raises(RuntimeError):
        ready(tmp_path, time.time())
    results.write_text(json.dumps(dict(fixture=False, games=EXPECTED)))
    assert ready(tmp_path, time.time())
    (tmp_path / "STOP").touch()
    with pytest.raises(RuntimeError):
        ready(tmp_path, time.time())
