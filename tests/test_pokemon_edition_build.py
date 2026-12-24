import json

import pytest

from pokemon import edition_build, paper_publish
from pokemon.gallery_server import digest, snapshot


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    deps = tmp_path / "deps"
    (deps / "pokeemerald").mkdir(parents=True)
    base = tmp_path / "gallery"
    run = base / "scale-run"
    (run / "checkpoints").mkdir(parents=True)
    (run / "progress.json").write_text('{"status":"completed"}')
    (run / "checkpoints/latest.json").write_text('{"step":20140}')
    (run / "results.json").write_text("{}")
    (run / "finalists.json").write_text("{}")
    out = base / "plot-review"
    out.mkdir()
    (out / "index.html").write_bytes(b"<!doctype html>")
    (out / "source.json").write_text(
        json.dumps({"outputs": {"plot-review/index.html": digest(b"<!doctype html>")}})
    )
    (out / "fixed-inputs.json").write_text("{}")
    store = tmp_path / "store"
    store.mkdir()
    (store / "source-path").write_text(str(base))
    monkeypatch.setattr(edition_build, "STORE", store)
    calls = []
    monkeypatch.setattr(
        edition_build, "rebuild", lambda rows, **kw: calls.append(([r.slug for r in rows], kw))
    )
    monkeypatch.setattr(edition_build, "package", lambda *args: calls.append("package"))
    monkeypatch.setattr(
        edition_build.scale_publish, "publish", lambda *args, **kw: calls.append((args, kw))
    )
    return deps, base, calls


def test_registered_pipeline_publishes_once_after_all_editions(gallery):
    deps, base, calls = gallery
    edition_build.build(deps, base)
    assert calls[0] == (["pokemon"], {"booklets": False})
    assert "pokemon" not in calls[1][0]
    assert calls[1][1] == {"booklets": False, "html_only": True}
    assert calls[2] == "package"
    assert calls[3] == (
        (base, deps / "pokeemerald"),
        {"rebuild": False, "site": edition_build.SITE},
    )
    assert len(calls) == 4


@pytest.mark.parametrize("explicit", [False, True])
def test_audit_rebuild_on_request_or_missing_cache(gallery, explicit):
    deps, base, calls = gallery
    if not explicit:
        (base / "plot-review/fixed-inputs.json").unlink()
    edition_build.build(deps, base, rebuild_audits=explicit)
    assert calls[-1][1]["rebuild"] is True


@pytest.mark.parametrize(
    "invalid", ["source", "registration", "incomplete", "checkpoint", "results"]
)
def test_invalid_state_never_builds_or_publishes(gallery, invalid):
    deps, base, calls = gallery
    if invalid == "source":
        deps = deps / "missing"
    elif invalid == "registration":
        (edition_build.STORE / "source-path").write_text("another-gallery")
    elif invalid == "incomplete":
        (base / "scale-run/progress.json").write_text('{"status":"running"}')
    elif invalid == "checkpoint":
        (base / "scale-run/checkpoints/latest.json").write_text('{"step":19999}')
    else:
        (base / "scale-run/results.json").unlink()
    with pytest.raises(ValueError):
        edition_build.build(deps, base)
    assert calls == []


def test_failed_paper_build_never_publishes(gallery, monkeypatch):
    deps, base, calls = gallery

    def fail(*args, **kwargs):
        raise RuntimeError("compiler failed")

    monkeypatch.setattr(edition_build, "rebuild", fail)
    with pytest.raises(RuntimeError, match="compiler failed"):
        edition_build.build(deps, base)
    assert calls == []


def test_portable_build_uses_same_editions_without_publication(gallery, monkeypatch):
    deps, _, calls = gallery
    monkeypatch.setattr(
        edition_build.subprocess, "run", lambda args, **kw: calls.append((args, kw))
    )
    edition_build.build(deps)
    assert calls[0] == (["pokemon"], {"booklets": False})
    assert calls[2] == "package"
    args, kw = calls[3]
    assert args[1:] == [
        "-m",
        "pokemon.scale_publish",
        str(edition_build.SITE.parent),
        "--portable",
        "--root",
        str(deps / "pokeemerald"),
    ]
    assert kw == {"cwd": edition_build.ROOT, "check": True}
    assert len(calls) == 4


def test_paper_refresh_preserves_supplement_and_rejects_invalid_editions(tmp_path):
    base = tmp_path / "base"
    papers = base / "plot-review/papers"
    papers.mkdir(parents=True)
    supplement = b"%PDF-1.6 supplement"
    name = "plot-review/papers/experiments.pdf"
    (base / name).write_bytes(supplement)
    receipt = base / "plot-review/source.json"
    (base / "plot-review/index.html").write_bytes(b"<!doctype html>")
    receipt.write_text(
        json.dumps(
            {
                "outputs": {
                    name: digest(supplement),
                    "plot-review/index.html": digest(b"<!doctype html>"),
                }
            }
        )
    )
    store = tmp_path / "store"
    store.mkdir()
    (store / "source-path").write_text(str(base))
    site = tmp_path / "site"
    site.mkdir()
    for n in paper_publish.paths(paper_publish.catalog()):
        (site / n).write_bytes(b"%PDF-1.6" if n.endswith(".pdf") else b"<!doctype html>")
    paper_publish.publish(base, site, store)
    _, files = snapshot(base, receipt.read_bytes())
    assert files["papers/experiments.pdf"][1] == supplement
    before = receipt.read_bytes()
    (site / "pokemon.pdf").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Invalid edition"):
        paper_publish.publish(base, site, store)
    assert receipt.read_bytes() == before
    (site / "pokemon.pdf").unlink()
    (site / "pokemon.pdf").symlink_to(papers / "experiments.pdf")
    with pytest.raises(ValueError, match="Missing or linked"):
        paper_publish.editions(site)
