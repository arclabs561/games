"""Compact evaluated rosters and winner flags for conditional build exploration."""

import base64
import gzip
import json
from pathlib import Path

import numpy as np

from pokemon.overnight import ITEMS
from pokemon.scale_coverage import digest
from pokemon.scale_tree import read_winners
from pokemon.scale_variables import MOVES, PLAYERS, WIDTH

HERE = Path(__file__).parent


def dataset(base: Path, step: int):
    """Return canonical builds and packed rows in generation, arm, entrant order."""
    if type(step) is not int or not 1 <= step <= 20000:
        raise ValueError("Invalid selection step")
    run = base / "scale-run"
    manifest = (run / "manifest.json").read_bytes()
    config = json.loads(manifest)["config"]
    width_raw = (HERE / "results/width.json").read_bytes()
    if digest(width_raw) != config["source"]["results/width.json"]:
        raise ValueError("Catalog mismatch")
    cache = base / "coverage" / ("builds-v1-" + digest(manifest) + ".bin")
    raw = cache.read_bytes()
    body = raw[64:]
    if raw[:64] != digest(body).encode() or len(body) % (2 * WIDTH):
        raise ValueError("Damaged build cache")
    if len(body) < step * 2 * WIDTH:
        raise ValueError("Incomplete build cache")
    radar = json.loads((base / "plot-review/radar.json").read_bytes())
    if radar["step"] != step:
        raise ValueError("Radar checkpoint mismatch")
    width = json.loads(width_raw)
    stock = width["sets"]
    names = sorted(stock)
    info = {s["name"]: s for s in radar["species"]}
    block = np.frombuffer(body, dtype=np.uint8).reshape(-1, 2, WIDTH)[:step]
    genes = block[:, :, : 64 * 13].reshape(-1, 13)
    lookup = np.full((len(names), 8, len(ITEMS), len(MOVES)), -1, dtype=np.int32)
    builds, keys = [], {}
    for n, name in enumerate(names):
        s = info[name]
        for goal, build in enumerate(s["builds"]):
            for item_id, item in enumerate(ITEMS):
                for move_id, move in enumerate(MOVES):
                    moves = stock[name]["moves"][:]
                    if move:
                        moves[3:] = [move]
                    key = name, item, tuple(moves), tuple(build["evs"])
                    if key not in keys:
                        keys[key] = len(builds)
                        builds.append(
                            dict(
                                name=name,
                                item=item,
                                moves=moves,
                                stats=build["stats"],
                                evs=build["evs"],
                                ivs=s["ivs"],
                                nature=s["nature"],
                                ability=s["ability"],
                            )
                        )
                    lookup[n, goal, item_id, move_id] = keys[key]
    members = genes[:, :12].reshape(-1, 3, 4)
    if any(np.any(members[:, :, i] >= limit) for i, limit in enumerate(lookup.shape)):
        raise ValueError("Invalid encoded gene")
    ids = lookup[tuple(members[:, :, i] for i in range(4))]
    # Exclude unobserved combinations from the display dictionary.
    used, inverse = np.unique(ids, return_inverse=True)
    builds = [builds[i] for i in used]
    if len(builds) >= 32768 or np.any(genes[:, 12] >= len(PLAYERS)):
        raise ValueError("Packed values exceed schema")
    packed = np.empty((len(genes), 4), dtype="<u2")
    packed[:, :3] = inverse.reshape(-1, 3)
    packed[:, 3] = genes[:, 12]
    name_ids = {n: i for i, n in enumerate(names)}
    scores = [0] * (step * 2)
    for row in read_winners(run, step):
        group = ((row["seed"] - 1) * 1000 + row["generation"] - 1) * 2
        group += row["arm"] == "control"
        scores[group] = row["wins"]
        target = []
        for name, goal, item, move in row["champion"][:3]:
            target.extend((name_ids[name], goal, ITEMS.index(item), MOVES.index(move)))
        target.append(PLAYERS.index(row["champion"][3]))
        matches = np.flatnonzero(np.all(genes[group * 64 : (group + 1) * 64] == target, axis=1))
        if len(matches) != 1:
            raise ValueError("Winner must match exactly one evaluated entrant")
        packed[group * 64 + int(matches[0]), 3] |= 32768
    return dict(
        builds=builds,
        scores=scores,
        portraits={
            n: "data:image/png;base64,"
            + base64.b64encode(
                (base / "emerald-art" / f"{width['details'][n]['num']}.png").read_bytes()
            ).decode()
            for n in names
        },
        players=list(PLAYERS),
        step=step,
        packed=base64.b64encode(gzip.compress(packed.tobytes(), compresslevel=1, mtime=0)).decode(),
    )
