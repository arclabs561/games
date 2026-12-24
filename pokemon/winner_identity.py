"""Describe recorded practice winners. Compare realized sets, not recipe IDs."""

import argparse
import base64
import gzip
import json
from collections import Counter
from itertools import combinations, pairwise
from pathlib import Path
from statistics import median

import numpy as np

from pokemon.figure_model import Figure, Panel, Row

RESULTS = Path(__file__).parent / "results"
SOURCE = RESULTS / "p11-winning-sets.json.gz"
METHODS = ("Basic", "Extra")
KEYS = ("Species only", "+ order", "+ moves, items and EVs", "+ battle program")


def extract(choices):
    """Keep one selected entry per round, in run order, with a local build dictionary."""
    packed = np.frombuffer(gzip.decompress(base64.b64decode(choices["packed"])), dtype="<u2")
    rows = packed.reshape(-1, 64, 4)
    flags = rows[:, :, 3] >= 32768
    if choices["step"] != 20000 or len(rows) != 40000 or not np.all(flags.sum(axis=1) == 1):
        raise ValueError("Expected one winner in every round of the completed archive")
    winners = rows[flags].copy()
    winners[:, 3] &= 32767
    used, ids = np.unique(winners[:, :3], return_inverse=True)
    winners[:, :3] = ids.reshape(-1, 3)
    builds = [choices["builds"][i] for i in used]
    if len({(m["name"], m["item"], tuple(m["moves"]), tuple(m["evs"])) for m in builds}) != len(
        builds
    ):
        raise ValueError("Duplicate realized build")
    fixed = {}
    for m in builds:
        specimen = (m["nature"], m["ability"], m["ivs"])
        if fixed.setdefault(m["name"], specimen) != specimen:
            raise ValueError("Specimen changed")
    # Packed input is extra, basic. Display basic first throughout.
    runs = winners.reshape(20, 1000, 2, 4).transpose(2, 0, 1, 3)[::-1]
    return dict(builds=builds, players=choices["players"], runs=runs.tolist())


def load():
    return json.loads(gzip.decompress(SOURCE.read_bytes()))


def identities(data, row):
    a, b, c, player = row
    if not all(0 <= idx < len(data["builds"]) for idx in (a, b, c)):
        raise ValueError("Unknown build")
    order = tuple(data["builds"][i]["name"] for i in (a, b, c))
    if len(set(order)) != 3 or not 0 <= player < len(data["players"]):
        raise ValueError("Invalid team")
    return tuple(sorted(order)), order, (a, b, c), tuple(row)


def summarize(data):
    result = []
    for method, runs in zip(METHODS, data["runs"], strict=True):
        if len(runs) != 20:
            raise ValueError("Expected 20 runs per method")
        windows = []
        for run in runs:
            if len(run) != 1000:
                raise ValueError("Incomplete run")
            windows.append([identities(data, r) for r in run[-100:]])
        counts = [[len(set(values)) for values in zip(*window, strict=True)] for window in windows]
        unordered = [len({tuple(sorted(r[2])) for r in window}) for window in windows]
        finals = [w[-1] for w in windows]
        pairs = list(combinations(finals, 2))
        overlap = [sum(a[i] == b[i] for a, b in pairs) for i in range(4)]
        edits = Counter()
        for window in windows:
            for a, b in pairwise(window):
                if a[1] != b[1]:
                    continue
                edits["comparisons"] += 1
                edits["player"] += a[3][-1] != b[3][-1]
                edits["same"] += a[2] == b[2]
                for field in ("moves", "item", "evs"):
                    edits[field] += any(
                        data["builds"][x][field] != data["builds"][y][field]
                        for x, y in zip(a[2], b[2], strict=True)
                    )
        result.append(
            dict(
                method=method,
                counts=counts,
                unordered=unordered,
                pairs=len(pairs),
                overlap=overlap,
                edits=dict(edits),
            )
        )
    return result


def figures(data):
    summary = summarize(data)
    fixed = [n for m in summary for n in m["counts"] if n[0] == 1]
    total = sum(len(m["counts"]) for m in summary)
    unordered = [
        u for m in summary for c, u in zip(m["counts"], m["unordered"], strict=True) if c[0] == 1
    ]
    first, second, third = [], [], []
    for m in summary:
        label = m["method"] + " rules"
        rows = []
        for i, counts in enumerate(zip(*m["counts"], strict=True)):
            mid = median(counts)
            rows.append(Row(KEYS[i], mid, f"{mid:g}   [{min(counts)}–{max(counts)}]"))
        first.append(Panel(label + " · median and range", rows, 0, 100, ""))
        e = m["edits"]
        n = e["comparisons"]
        rows = [
            Row(name, 100 * e[field] / n, f"{e[field]:,}   ({e[field] / n:.1%})")
            for field, name in (
                ("item", "Held item"),
                ("evs", "Training points"),
                ("moves", "Move list"),
                ("player", "Battle program"),
            )
        ]
        second.append(Panel(f"{label} · {n:,} comparisons", rows))
        third.append(
            Panel(
                label + " · pairs that match",
                [
                    Row(k, 100 * c / m["pairs"], f"{c} / {m['pairs']}")
                    for k, c in zip(KEYS, m["overlap"], strict=True)
                ],
            )
        )
    return {
        "D1": Figure(
            "How many different teams won the last 100 rounds?",
            first,
            f"In {len(fixed)} of {total} runs, the winning species never changed within that run’s last 100 rounds. Even if we ignore order and the player, those runs still had {min(unordered)} to {max(unordered)} distinct winning setups apiece."
            if fixed
            else "Every run changed species.",
        ),
        "D2": Figure(
            "What changed when all three names stayed in place?",
            second,
            "Compare consecutive winners with identical species in identical order. A pair counts once per changed feature. A new item and a new move count in both rows.",
        ),
        "D3": Figure(
            "Do separate runs find the same winner?",
            third,
            "Each run appears in 19 pairs. Check whether the same species also appeared in the same order, with the same builds and finally the same player.",
        ),
        "D4": player_figure(),
    }


def overview(data):
    summaries = summarize(data)
    medians = [median(row[2] for row in m["counts"]) for m in summaries]
    fixed = [row for m in summaries for row in m["counts"] if row[0] == 1]
    return (
        f"In {len(fixed)} of the {sum(len(m['counts']) for m in summaries)} runs, the winning trio of species stayed fixed for the final 100 rounds. Different runs settled on different trios. "
        f"Count the order, moves, items and training too, and the median was {medians[0]:g} different winning teams under the basic rules and {medians[1]:g} under the extra rules."
    )


def player_example():
    study = json.loads((RESULTS / "tower.json").read_bytes())
    for r in study["levels"]["50"]["searches"]:
        test = r["test"]
        start, picked = [
            [test[name + "_" + suffix]["wins"] for suffix in ("base", "chosen")]
            for name in ("founder", "selected")
        ]
        if start[1] < start[0] and picked[1] > picked[0]:
            return (
                f"Take run {r['seed']}, the first case where the switch hurt the starting team and helped the selected team. On {' / '.join(r['baseline'])}, switching from power to {r['winner']['player']} took wins from {start[0]} to {start[1]}. "
                f"On {' / '.join(r['winner']['team'])}, the same switch took wins from {picked[0]} to {picked[1]}."
            )
    return "No run lost wins on the starting team while gaining wins on the selected team."


def player_figure():
    study = json.loads((RESULTS / "tower.json").read_bytes())
    pairs = []
    changed = flips = 0
    bound = 1
    for trial in study["levels"]["50"]["searches"]:
        test = trial["test"]
        before, after = (
            test[k + "_chosen"]["wins"] - test[k + "_base"]["wins"] for k in ("founder", "selected")
        )
        changed += trial["winner"]["player"] != "power"
        flips += before * after < 0
        bound = max(bound, abs(before), abs(after))
        pairs.append(
            Row(
                f"Run {trial['seed']} · {trial['winner']['player']}",
                after,
                f"{before:+d} → {after:+d}".replace("+0", "0"),
                start=before,
            )
        )
    return Figure(
        "Does the same program help every trio?",
        [
            Panel(
                "Wins gained over the power rule",
                pairs,
                -bound,
                bound,
                "",
                "Open circle on the starting trio. Filled circle on the selected trio. Zero means no gain.",
                0,
            )
        ],
        f"{changed} of {len(pairs)} runs chose a different program. In {flips} runs it lost wins on one trio and gained wins on the other. These five comparisons cannot rank programs in general.",
    )


if __name__ == "__main__":
    from pokemon.scale_choices import dataset

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    raw = json.dumps(extract(dataset(args.folder, 20000)), separators=(",", ":"), sort_keys=True)
    with SOURCE.open("xb") as f:
        f.write(gzip.compress(raw.encode(), mtime=0))
