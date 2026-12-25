"""Generate a field guide from the final, shared P80 Tower attempts."""

import base64
import json
import math
from pathlib import Path

import typst

from pokemon import p86
from pokemon.gallery_login import atomic
from pokemon.pokemon_types import chart
from pokemon.stat_goals import STATS, stat_value

HERE = Path(__file__).parent
RESULTS = HERE / "results"
PREFIX = "papers/tower-50"
LIMITS = {"stats": 250, "ivs": 31, "evs": 252}
PAIR = {"Latios", "Metagross"}
# First occurrence in the Silver team's damaging moves (frontier_util.c).
SILVER_TYPES = ("Electric", "Fire", "Ice", "Normal", "Ghost")
STAGES = (0, 7, 14, 21, 28, 34, 35)


def silver_profile(team, catalog, scores):
    """Count entrants at each boundary and type-chart answers before battle effects."""
    counts = [sum(s >= k for s in scores) for k in STAGES]
    if not counts[-2]:
        raise ValueError("Cannot report Anabel's win fraction without encounters")
    table = chart(3)
    answers = {}
    for attack in SILVER_TYPES:
        row = table[attack.lower()]
        answers[attack] = [
            m["species"]
            for m in team
            if math.prod(row.get(t.lower(), 1) for t in catalog[m["species"]]["types"]) < 1
        ]
    return dict(entrants=counts, answers=answers)


def member(mon, base):
    if mon["level"] != 50:
        raise ValueError("Expected a level 50 record")
    stats = [
        stat_value(k, base[k], mon["ivs"][k], mon["evs"][k], mon["level"], mon["nature"])
        for k in STATS
    ]
    values = dict(
        stats=stats, ivs=[mon["ivs"][k] for k in STATS], evs=[mon["evs"][k] for k in STATS]
    )
    if any(min(values[k]) < 0 or max(values[k]) > limit for k, limit in LIMITS.items()):
        raise ValueError("Value outside radar scale")
    return dict(mon, **values)


def field():
    raw = json.loads((RESULTS / "p80.json").read_bytes())
    catalog = json.loads((RESULTS / "width.json").read_bytes())["details"]
    notes = json.loads((HERE / "trio_notes.json").read_bytes())
    results = p86.field(raw)
    n = results["attempts"]
    totals = results["totals"]
    silver = results["silver"]
    teams = []
    for pos, index in enumerate(results["original_indices"]):
        t = [member(m, catalog[m["species"]]["base"]) for m in raw["teams"][index]]
        names = [m["species"] for m in t]
        rank = 1 + sum(v > totals[pos] for v in totals)
        scores = raw["scores"][index]
        count = silver[pos]
        srank = 1 + sum(v > count for v in silver)
        record = raw["summary"]["ranked"][pos]
        if (record["index"], record["names"], record["mean"], record["silver"]["wins"]) != (
            index,
            names,
            totals[pos] / n,
            count,
        ):
            raise ValueError("Ranking and recorded teams disagree")
        note = ""
        if names == ["Regirock", "Latios", "Walrein"]:
            note = "Regirock opens without Metagross in reserve. Its Zap Cannon has only 50% accuracy before modifiers."
        elif index == raw["summary"]["primary"]["reference_index"]:
            note = "The earlier champion kept Shadow Ball on Metagross and Dragon Claw on Latios. Swapping Dodrio alone would not reproduce this comparison."
        else:
            for m in t:
                if m["species"] in notes:
                    trigger, line = notes[m["species"]]
                    if trigger in [m["ability"], *m["moves"]]:
                        note = line
                        break
        if not note:
            if rank <= 50:
                raise ValueError(f"Missing team note for {names}")
            best = max(t, key=lambda m: m["stats"][5])
            note = f"{best['species']} has the highest Speed on this team ({best['stats'][5]}). The first Pokémon listed opens the battle."
        checkpoints = [sum(s >= k for s in scores) for k in range(7, 71, 7)]
        teams.append(
            dict(
                index=index,
                rank=rank,
                srank=srank,
                total=totals[pos],
                mean=f"{totals[pos] / n:.2f}",
                silver=count,
                silver_by_start="".join("1" if score >= 35 else "0" for score in scores),
                rounds=checkpoints,
                **silver_profile(t, catalog, scores),
                members=t,
                note=note,
                pair=PAIR.issubset(names),
            )
        )
    return dict(teams=teams, n=n, limits=LIMITS, stages=STAGES, attacks=SILVER_TYPES)


def leaders(data):
    return [t for t in data["teams"] if t["rank"] <= 50]


def sheet_inputs(data, pictures):
    top = leaders(data)
    names = sorted({m["species"] for t in top for m in t["members"]})
    return dict(
        n=data["n"],
        entries=len(data["teams"]),
        teams=top,
        attacks=data["attacks"],
        pictures={
            name: list(base64.b64decode(pictures[name].split(",", 1)[1], validate=True))
            for name in names
        },
    )


def compile_guide(payload, edition, fmt="pdf"):
    return typst.compile(
        str(HERE / "trio_guide.typ"),
        root=str(HERE.parent),
        ignore_system_fonts=True,
        format=fmt,
        sys_inputs={"guide": json.dumps(payload, ensure_ascii=False), "edition": edition},
    )


def diagrams(data):
    """Each distinct stat profile uses the same Typst wheel as the main paper."""
    lookup = {}
    shapes = []
    for t in data["teams"]:
        for m in t["members"]:
            m["wheel"] = {}
            for key, limit in data["limits"].items():
                profile = tuple(m[key]), key
                if profile not in lookup:
                    lookup[profile] = len(shapes)
                    shapes.append(dict(values=m[key], limit=limit, key=key))
                m["wheel"][key] = lookup[profile]
        t["route"] = len(shapes)
        shapes.append(dict(key="route", values=t["entrants"]))
        counts = tuple(len(t["answers"][a]) for a in data["attacks"])
        if counts not in lookup:
            lookup[counts] = len(shapes)
            shapes.append(dict(key="types", values=counts, names=data["attacks"]))
        t["defense"] = lookup[counts]
    drawings = compile_guide(shapes, "charts", "svg")
    if isinstance(drawings, bytes):
        drawings = [drawings]
    if len(drawings) != len(shapes):
        raise ValueError("Missing radar chart")
    return ["data:image/svg+xml;base64," + base64.b64encode(b).decode() for b in drawings]


def publish(out, pictures, moves, *, guide_url=None):
    data = field()
    trial = json.loads((RESULTS / "p95.json").read_bytes())
    data["opponent_test"] = {"request": trial["request"], "analysis": trial["analysis"]}
    by_name = {k.lower().replace("_", ""): v for k, v in moves.items()}
    by_name["feintattack"] = moves["FAINT_ATTACK"]
    names = sorted({move for t in data["teams"] for m in t["members"] for move in m["moves"]})
    data["moves"] = {
        move: {key: by_name[move.lower().replace(" ", "")][key] for key in ("type", "category")}
        for move in names
    }
    payload = sheet_inputs(data, pictures)
    if guide_url:
        payload["guide_url"] = guide_url
    paths = []
    directory = out / "papers"
    if directory.resolve() != directory.absolute():
        raise ValueError("Unexpected linked guide directory")
    directory.mkdir(exist_ok=True)
    for edition, suffix in (("phone", "-phone"), ("print", "")):
        pdf = compile_guide(payload, edition)
        if not isinstance(pdf, bytes) or not pdf.startswith(b"%PDF-"):
            raise ValueError("Missing guide")
        path = out / (PREFIX + suffix + ".pdf")
        atomic(path, pdf)
        paths.append(path)
    raw = out / "trios.json"
    atomic(raw, (json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n").encode())
    names = sorted({m["species"] for t in data["teams"] for m in t["members"]})
    data["pictures"] = {name: pictures[name] for name in names}
    data["wheels"] = diagrams(data)
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = out / "trios.html"
    template = (HERE / "trios.html").read_text()
    for token, file in (("__PRACTICE__", "practice.html"), ("__PLOT__", "trio_plot.html")):
        if template.count(token) != 1:
            raise ValueError(f"Missing field guide slot {token}")
        template = template.replace(token, (HERE / file).read_text())
    if template.count("__GUIDE__") != 1:
        raise ValueError("Missing field guide data")
    atomic(html, template.replace("__GUIDE__", body).encode())
    return [*paths, raw, html]
