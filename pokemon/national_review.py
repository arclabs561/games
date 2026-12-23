"""Recount P16 from the paired command logs and publish mobile evidence."""

import argparse
import base64
import gzip
import json
import subprocess
from pathlib import Path

from pokemon.emerald_pool import name
from pokemon.national import CORE, HERE, LEVELS, catalog, dex, partners, team, wilson
from pokemon.p12_panel import TowerPanel
from pokemon.scale_audit import verify

SOURCES = ("emerald_player.js", "emerald_ai.js", "emerald_worker.js", "policy_v2.js")


def recount(folder, root):
    def load(key):
        return json.loads((folder / (key + ".json")).read_bytes())

    d = load("results")
    numbers = dex(root)
    panel = TowerPanel(root, open_level=60)
    builds = catalog(numbers, panel)
    rows = partners(numbers, builds)
    verify(
        {str(k): v for k, v in builds.items()} == d["builds"] and numbers == d["numbers"], "catalog"
    )
    verify(list(CORE) == d["core"], "pair")
    seen = set()
    primary = {}
    samples = {}
    games = caps = 0
    panels = {phase: load(phase) for phase in ["screen", "test"]}
    verify(len(panels["screen"]) == 64 and len(panels["test"]) == 512, "panel sizes")
    verify(len({r["seed"] for p in panels.values() for r in p}) == 576, "repeated seed")
    with gzip.open(folder / "records.jsonl.gz", "rt") as log:
        for line in log:
            phase, level, n, start, batch = json.loads(line)
            key = phase, level, n, start
            verify(key not in seen and len(batch) == 32 and level in LEVELS, "batch")
            seen.add(key)
            scores = rows[n].setdefault(phase, {})
            lv = str(level)
            for i, r in enumerate(batch, start):
                games += 1
                caps += int(r["capped"])
                verify(r["winner"] in ("p1", "p2", "") and r["commands"], "battle")
                scores[lv] = scores.get(lv, 0) + int(r["winner"] == "p1" and not r["capped"])
                if phase == "test" and i == 0:
                    samples[n + "-" + lv] = dict(opponent=panels["test"][0], battle=r)
    for lv in ("60", "100"):
        rank = sorted(rows, key=lambda n: (-rows[n]["screen"][lv], numbers[n]))
        verify(rank == d["ranking"][lv], "rank")
        primary[lv] = rank[0]
        verify(wilson(rows[rank[0]]["test"][lv], 512) == d["interval"][lv], "interval")
    finalists = list(dict.fromkeys(n for level in LEVELS for n in d["ranking"][str(level)][:12]))
    verify(finalists == load("frozen")["finalists"] == d["finalists"], "frozen union")
    expected = {
        (phase, level, n, i)
        for phase, entries in [("screen", rows), ("test", finalists)]
        for level in LEVELS
        for n in entries
        for i in range(0, len(panels[phase]), 32)
    }
    verify(
        seen == expected and rows == d["rows"] and games == d["games"] and caps == d["caps"],
        "recount",
    )
    for lv, n in primary.items():
        sample = samples[n + "-" + lv]
        sample["team"] = team(builds, rows[n], int(lv))
        sample["opponent"] = dict(
            sample["opponent"], rival=[dict(m, level=int(lv)) for m in sample["opponent"]["rival"]]
        )
    d["examples"] = {lv: samples[n + "-" + lv] for lv, n in primary.items()}
    return d


def portraits(root):
    from pokemon.tower_catalog import catalog as templates

    species = {s["species"] for s in templates(root)[0].values()}
    directory = root / "graphics/pokemon"
    images = {}
    for s in species:
        sprite = (
            directory
            / {"UNOWN": "unown/a", "CASTFORM": "castform/normal"}.get(s, s.lower())
            / "front.png"
        )
        images[name(s)] = "data:image/png;base64," + base64.b64encode(sprite.read_bytes()).decode()
    verify(len(images) == 376, "portraits")
    return images


def render(data, root):
    images = portraits(root)
    code = {
        s: subprocess.check_output(
            ["git", "show", data["revision"] + ":pokemon/" + s], cwd=HERE, text=True
        )
        for s in SOURCES
    }
    pilot = json.loads((HERE / "results/p17.json").read_bytes())
    scripts = {
        s: subprocess.check_output(
            ["git", "show", pilot["revision"] + ":pokemon/" + s], cwd=HERE, text=True
        )
        for s in ("program_player.js", "program_search.py")
    }
    raw = json.dumps(
        dict(data, images=images, code=code, pilot=pilot, scripts=scripts), separators=(",", ":")
    ).replace("<", r"\u003c")
    return (HERE / "national.html").read_text().replace("__NATIONAL__", raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    data = recount(args.folder, args.root)
    with (HERE / "results/p16.json").open("x") as f:
        json.dump(data, f, separators=(",", ":"))
        f.write("\n")
