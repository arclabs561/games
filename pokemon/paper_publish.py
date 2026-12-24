"""Add only the catalog's reader editions to an existing private publication."""

import argparse
import json
from pathlib import Path

from book.catalog import catalog
from book.paper_site import SITE, paths
from pokemon import reader
from pokemon.gallery_login import STORE, atomic, sync
from pokemon.gallery_server import digest, snapshot


def editions(site: Path = SITE) -> dict[str, bytes]:
    """Validate and collect catalog editions before changing a publication."""
    prefix = "plot-review/papers/"
    additions = {}
    for name in paths(catalog()):
        path = site / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Missing or linked edition {name}")
        body = path.read_bytes()
        if not body.startswith(b"%PDF-" if name.endswith(".pdf") else b"<!"):
            raise ValueError(f"Invalid edition {name}")
        additions[prefix + name] = body
    return additions


def publish(base: Path, site: Path = SITE, store: Path = STORE):
    base = base.resolve()
    if (store / "source-path").read_text() != str(base):
        raise ValueError("Not the registered gallery")
    receipt = base / "plot-review/source.json"
    previous = receipt.read_bytes()
    snapshot(base, previous)
    data = json.loads(previous)
    prefix = "plot-review/papers/"
    additions = editions(site)
    if "plot-review/reader-data.json" in data["outputs"]:
        available = {Path(n).stem for n in data["outputs"] if n.endswith(".html")}
        inputs = json.loads((base / "plot-review/reader-data.json").read_bytes())
        additions["plot-review/index.html"] = reader.paper_page(
            additions[prefix + "pokemon.html"].decode(), inputs, available
        ).encode()
    if receipt.read_bytes() != previous:
        raise RuntimeError("Gallery changed during packaging")
    directory = base / prefix
    if directory.resolve() != directory:
        raise ValueError("Unexpected paper directory")
    directory.mkdir(exist_ok=True)
    outputs = dict(data["outputs"])
    for name, body in additions.items():
        atomic(base / name, body)
        outputs[name] = digest(body)
    data["outputs"] = outputs
    encoded = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    snapshot(base, encoded)
    atomic(receipt, encoded)
    if not sync(base, store):
        raise RuntimeError("No registered mirror")
    print(f"Published {len(additions)} catalog files")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    publish(cli.parse_args().base)
