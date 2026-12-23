import json

import pytest

from pokemon.frontier_archives import export, verify


def test_portable_archive_checks_changed_and_extra_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("manifest.json", "frozen.json", "results.json", "battles.jsonl.gz"):
        (source / name).write_bytes(b"evidence")
    target = tmp_path / "export"
    assert export(target, p14=source) == {"verified_files": 4, "bytes": 32}
    with pytest.raises(FileExistsError):
        export(target, p14=source)
    (target / "p14/results.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        verify(target)
    (target / "p14/results.json").write_bytes(b"evidence")
    manifest = json.loads((target / "manifest.json").read_text())
    manifest["files"]["../outside"] = {}
    (target / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="entries"):
        verify(target)


def test_missing_and_symlink_sources_rejected(tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        export(tmp_path / "target", p14=tmp_path)
    for name in ("manifest.json", "frozen.json", "results.json", "battles.jsonl.gz"):
        (tmp_path / name).symlink_to("/etc/hosts")
    with pytest.raises(ValueError, match="regular"):
        export(tmp_path / "target", p14=tmp_path)
