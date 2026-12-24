"""Publish training checkpoints while retaining every verified gallery output."""

import json
from pathlib import Path

from pokemon import gallery_login, national_review, p18_results, reader
from pokemon.gallery_server import digest, snapshot
from pokemon.gallery_theme import theme

HERE = Path(__file__).parent


def render(report, root):
    if report.get("tower") and report["tower"] == json.loads(
        (HERE / "results/p22.json").read_bytes()
    ):
        report = dict(
            report, replay=json.loads((HERE / "results/p23.json").read_bytes())["players"]
        )
    raw = json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    template = (HERE / "training.html").read_text()
    if template.count("__P21__") != 1:
        raise ValueError("Missing training placeholder")
    payload = json.dumps(
        dict(report, images=national_review.portraits(root)),
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", r"\u003c")
    return raw, template.replace("__P21__", payload)


def available(base):
    """Prefer the last published checkpoint, then a live or tracked result."""
    for path in (
        base / "plot-review/training.json",
        base / "p21-run/report.json",
        HERE / "results/p21.json",
    ):
        if path.exists():
            return json.loads(path.read_bytes())
    return None


def publish(base: Path, root: Path, report: dict) -> None:
    base = base.resolve()
    out = base / "plot-review"
    receipt_path = out / "source.json"
    previous = receipt_path.read_bytes()
    snapshot(base, previous)
    receipt = json.loads(previous)
    raw, page = render(report, root)
    _, teams = p18_results.render(root)

    def edition(doc, slug):
        original = theme(doc)
        if "plot-review/reader-data.json" not in receipt["outputs"]:
            return original
        available = {Path(n).stem for n in receipt["outputs"] if n.endswith(".html")}
        return reader.frame(
            original.replace('href="index.html"', 'href="validation.html"'), slug, available
        )

    changes = {
        "plot-review/training.json": raw.encode(),
        "plot-review/training.html": edition(page, "training").encode(),
        "plot-review/p18.html": edition(teams, "p18").encode(),
    }
    # Check before mutating so a concurrent full publication cannot be silently
    # replaced by a receipt read before its completion.
    if receipt_path.read_bytes() != previous:
        raise RuntimeError("Gallery changed during checkpoint rendering")
    for name, body in changes.items():
        gallery_login.atomic(base / name, body)
        receipt["outputs"][name] = digest(body)
    receipt["training"] = dict(
        status=report["status"],
        games=report["games"],
        samples=report["samples"],
        source=digest(raw.encode()),
        renderer=digest(Path(__file__).read_bytes()),
        template=digest((HERE / "training.html").read_bytes()),
    )
    encoded = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    snapshot(base, encoded)
    gallery_login.atomic(receipt_path, encoded)
    gallery_login.sync(base)
