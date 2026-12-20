"""Look at the same 139 covers from different angles. Run uv run python -m maps.views."""

import json
from pathlib import Path

import numpy as np

from maps import color_difference, colors, data, portable, ranktsne, som

RESULT = Path(__file__).parent / "results" / "views.json"


def bands(lengths: np.ndarray, count: int) -> np.ndarray:
    """Split distances at empirical quantiles, keeping equal distances together."""
    cuts = np.quantile(lengths, np.arange(1, count) / count)
    return np.searchsorted(cuts, lengths)


def bits(a: np.ndarray, b: np.ndarray, count: int) -> float:
    """Mutual information of the two distance bands of a uniform unordered pair."""
    table = np.bincount(count * a + b, minlength=count**2).reshape(count, count) / len(a)
    independent = table.sum(1)[:, None] * table.sum(0)
    used = table > 0
    return float((table[used] * np.log2(table[used] / independent[used])).sum())


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of the two lists of pair lengths."""
    x, y = a - a.mean(), b - b.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.sqrt((v * v).sum(axis=-1, keepdims=True))


def project(x: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """An orthogonal shadow with its horizontal axis as close to lightness as possible."""
    n = unit(normal)
    vertical = unit(np.cross(n, [1, 0, 0] if abs(n[0]) < 0.99 else [0, 1, 0]))
    return portable.dot_rows(x - x.mean(axis=0), np.stack([np.cross(vertical, n), vertical]))


def evolve(x: np.ndarray, objective: str, seed: int) -> np.ndarray:
    """Keep four views and give each five mutated descendants per generation."""
    i, j = np.triu_indices(len(x), 1)
    delta = x[i] - x[j]
    squared = (delta**2).sum(1)
    original = np.sqrt(squared)
    labels = bands(original, 4)

    def score(n):
        # Subtract the squared component pointing at the viewer.
        depth = delta[:, 0] * n[0] + delta[:, 1] * n[1] + delta[:, 2] * n[2]
        visible = np.sqrt(np.maximum(0, squared - depth**2))
        if objective == "bits":
            return bits(labels, bands(visible, 4), 4)
        if objective == "pearson":
            return correlation(original, visible)
        raise ValueError(objective)

    rng = np.random.default_rng(seed)
    normals = unit(rng.normal(size=(24, 3)))
    normals[0] = portable.principal_axes(x, 3)[1][-1]
    for g in range(20):
        parents = normals[np.argsort([-score(n) for n in normals], kind="stable")[:4]]
        mutations = rng.normal(size=(20, 3)) * (0.5 * 0.72**g)
        normals = np.vstack([parents, unit(np.repeat(parents, 5, axis=0) + mutations)])
    return max(normals, key=score)


def learning(x: np.ndarray, palette: list[str]) -> list[dict]:
    """Sort the actual covers at three stages of the existing one-dimensional SOM."""
    n = len(x)
    model = som.train(
        x, (n,), steps=200 * n, seed=0, sigma=(n / 4, 0.5), init="pca", snapshots=(0, 2000, 200 * n)
    )
    frames = []
    for step, weights in model.history.items():
        order = som.line_order(som.SOM(model.grid, weights), x)
        frames.append({"step": step, "palette": [palette[i] for i in order]})
    return frames


def summarize(x: np.ndarray, y: np.ndarray) -> dict:
    """Measure the map separately on all pairs and on each book's closest match."""
    i, j = np.triu_indices(len(x), 1)
    original, mapped = colors.distances(x), colors.distances(y)
    a, b = original[i, j], mapped[i, j]
    np.fill_diagonal(original, np.inf)
    np.fill_diagonal(mapped, np.inf)
    nearest = original.argmin(1)
    if np.any((original == original.min(1)[:, None]).sum(1) != 1):
        raise ValueError("expected one nearest color per cover")
    actual = mapped[np.arange(len(x)), nearest]
    rank = 1 + (mapped < actual[:, None]).sum(1)
    return {
        "same_band": int((bands(a, 4) == bands(b, 4)).sum()),
        "pearson": round(correlation(a, b), 7),
        "bits": round(bits(bands(a, 4), bands(b, 4), 4), 7),
        "eight_bands": round(bits(bands(a, 8), bands(b, 8), 8), 7),
        "first": int((rank == 1).sum()),
        "top_five": int((rank <= 5).sum()),
        "ranks": rank.tolist(),
        "xy": np.round(y, 8).tolist(),
    }


def grid_check() -> list[dict]:
    """Score the original random-color experiment on 1,000 fresh sRGB triples."""
    from maps.study import color_map

    model, _ = color_map()
    fresh = np.random.default_rng(2).random((1000, 3))
    rows = []
    for step in (0, 100, 20000):
        snapshot = som.SOM(model.grid, model.history[step])
        rows.append(
            {
                "step": step,
                "mean": round(som.quantization_error(snapshot, fresh), 6),
                "adjacent": round(len(fresh) * (1 - som.topographic_error(snapshot, fresh))),
            }
        )
    return rows


def rulers(names: list[str], palette: list[str]) -> dict:
    """Hold the covers fixed and vary the coordinate system or difference formula."""
    encoded = colors.hex_to_rgb(palette)
    linear = colors.srgb_to_linear(encoded)
    matrices = {
        "sRGB": colors.distances(np.rint(255 * encoded)),
        "Linear RGB": colors.distances(linear),
        "CIELAB": colors.distances(color_difference.lab_d65(palette)),
        "CIEDE2000": color_difference.differences(palette),
        "Oklab": colors.distances(colors.oklab(palette)),
    }
    for distances in matrices.values():
        np.fill_diagonal(distances, np.inf)
    choices = matrices["Oklab"].argmin(1)
    rows = {}
    for label, d in matrices.items():
        # Count either choice in the one tie for dark gray in linear RGB.
        near = np.isclose(d, d.min(1)[:, None], atol=1e-12, rtol=0)
        i = names.index("indigo")
        first, second = d[i].argsort()[:2]
        rows[label] = {
            "indigo": names[first],
            "next": names[second],
            "distance": round(float(d[i, first]), 7),
            "margin": round(float(d[i, second] - d[i, first]), 7),
            "agreement": int(near[np.arange(len(names)), choices].sum()),
            "ties": [names[j] for j in np.flatnonzero(near.sum(1) > 1)],
        }
    return rows


def study() -> dict:
    names, palette = data.css_shelf()
    x = colors.oklab(palette)
    d = colors.distances(x)
    np.fill_diagonal(d, np.inf)
    pca = portable.principal_axes(x, 3)[1][-1]
    maps = {
        "pca": summarize(x, project(x, pca)),
        "tsne": summarize(x, ranktsne.stored_maps()["colors/Gaussian"].astype(float)),
    }
    for objective in ("pearson", "bits"):
        runs = []
        for seed in range(5):
            n = evolve(x, objective, seed)
            run = summarize(x, project(x, n))
            runs.append({"seed": seed, "normal": n.round(12).tolist(), **run})
        winner = max(runs, key=lambda row: row[objective])
        maps[objective] = {
            **winner,
            "runs": [{k: v for k, v in row.items() if k not in ("xy", "ranks")} for row in runs],
        }
    shadow = colors.distances(np.array(maps["pearson"]["xy"]))
    i = names.index("yellow")
    rows = {
        name: dict(
            original=round(float(d[i, names.index(name)]), 5),
            projected=round(float(shadow[i, names.index(name)]), 5),
        )
        for name in ("lightcyan", "honeydew", "greenyellow")
    }
    return {
        "yellow": rows,
        "rulers": rulers(names, palette),
        "grid": grid_check(),
        "names": names,
        "oklab": x.round(12).tolist(),
        "palette": palette,
        "nearest": d.argmin(1).tolist(),
        "maps": maps,
        "learning": learning(x, palette),
    }


def projection_scores() -> dict:
    """Score optional external runs without importing their training libraries."""
    stored = json.loads((RESULT.parent / "projected-colors.json").read_text())
    names, palette = data.css_shelf()
    if names != stored["names"]:
        raise ValueError("cover ordering changed")
    x = colors.oklab(palette)
    out = {}
    for method, runs in stored["maps"].items():
        scores = []
        for run in runs:
            arr = np.array(run["xy"])
            metrics = summarize(x, arr)
            scores.append(
                {k: metrics[k] for k in ("first", "top_five", "pearson")}
                | {
                    "seed": run["seed"],
                    "thistle_rank_from_plum": metrics["ranks"][names.index("plum")],
                }
            )
        out[method] = scores
    return out


if __name__ == "__main__":
    RESULT.write_text(json.dumps(study(), separators=(",", ":")) + "\n")
    (RESULT.parent / "projection-scores.json").write_text(
        json.dumps(projection_scores(), indent=2) + "\n"
    )
