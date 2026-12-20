# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy==2.5.5",
#     "pacmap==0.9.1",
#     "umap-learn==0.6.1",
# ]
# ///
"""Optional replay of three nonlinear maps. Keep their runtimes out of the book build."""

import json
import os
from importlib.metadata import version
from pathlib import Path

for variable in ["NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[variable] = "1"

import numpy as np  # noqa: E402
import pacmap  # noqa: E402
from umap import UMAP  # noqa: E402

RESULTS = Path(__file__).parent / "results"


def run() -> dict:
    """Record coordinates for every seed. No selection on the resulting scores."""
    source = json.loads((RESULTS / "views.json").read_text())
    x = np.array(source["oklab"])
    trajectories = {"UMAP": [], "PaCMAP": [], "LocalMAP": []}
    for seed in range(5):
        for label in trajectories:
            if label == "UMAP":
                y = UMAP(
                    n_neighbors=10, min_dist=0.1, init="pca", n_jobs=1, random_state=seed
                ).fit_transform(x.copy())
            else:
                method = pacmap.PaCMAP if label == "PaCMAP" else pacmap.LocalMAP
                y = method(n_neighbors=10, random_state=seed).fit_transform(x.copy(), init="pca")
            if y.shape != (len(x), 2) or not np.isfinite(y).all():
                raise ValueError(f"invalid {label} coordinates at seed {seed}")
            trajectories[label].append({"seed": seed, "xy": y.astype(float).round(8).tolist()})
    return {
        "names": source["names"],
        "versions": {
            package: version(package)
            for package in ("numpy", "pacmap", "umap-learn", "scipy", "scikit-learn", "numba")
        },
        "maps": trajectories,
    }


if __name__ == "__main__":
    (RESULTS / "projected-colors.json").write_text(json.dumps(run(), separators=(",", ":")) + "\n")
