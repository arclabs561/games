import hashlib
import json

import pytest

from tools import typst_vendor as v


def test_cached_packages_work_offline_and_reject_changes(tmp_path, monkeypatch):
    root = tmp_path / "project"
    (root / "tools").mkdir(parents=True)
    doc = root / "paper.typ"
    doc.write_text('#import "@preview/example:1.0.0": *')
    package = tmp_path / "out/preview/example/1.0.0"
    package.mkdir(parents=True)
    files = {"typst.toml": 'entrypoint = "lib.typ"', "lib.typ": "#let value = 1"}
    for name, text in files.items():
        (package / name).write_text(text)
    (root / "tools/typst-packages.json").write_text(
        json.dumps(
            dict(
                registry="unused",
                packages={
                    "example/1.0.0": {
                        name: hashlib.sha256(text.encode()).hexdigest()
                        for name, text in files.items()
                    }
                },
            )
        )
    )
    monkeypatch.setattr(v, "ROOT", root)
    monkeypatch.setattr(v, "git", lambda *a, **k: pytest.fail("Cached build must be offline"))
    assert v.vendor(doc, tmp_path / "missing-registry", tmp_path / "out") == {("example", "1.0.0")}
    (package / "lib.typ").write_text("changed")
    with pytest.raises(ValueError, match="differs"):
        v.vendor(doc, tmp_path / "missing-registry", tmp_path / "out")
    (package / "lib.typ").write_text(files["lib.typ"])
    (package / "extra.typ").write_text("extra")
    with pytest.raises(ValueError, match="differs"):
        v.vendor(doc, tmp_path / "missing-registry", tmp_path / "out")


def test_all_catalog_imports_are_pinned():
    from book.catalog import catalog, source

    lock = json.loads((v.ROOT / "tools/typst-packages.json").read_text())
    for row in catalog():
        for name, version in v.imports_in(source(v.ROOT, row.slug)):
            assert f"{name}/{version}" in lock["packages"]
