"""Compare retail Emerald move facts with pinned generation-specific simulator data."""

import json
import subprocess
from pathlib import Path

from pokemon.frontier_setup import verified_inputs
from pokemon.move_metadata import metadata

EXAMPLES = (
    "Bite",
    "Shadow Ball",
    "Mud-Slap",
    "Hyper Beam",
    "Dragon Claw",
    "Waterfall",
    "Hidden Power",
    "Weather Ball",
)


def split(root, sim):
    root, sim = Path(root), Path(sim)
    checked_root, checked_sim, _ = verified_inputs(sim.resolve().parents[2])
    if checked_root.resolve() != root.resolve() or checked_sim.resolve() != sim.resolve():
        raise ValueError("Expected the verified dependency layout")
    code = r"""
const {Dex}=require(process.argv[1]);
const ids=JSON.parse(process.argv[2]);
const row=(d,m)=>({id:m.id,num:m.num,type:m.type,category:m.category,generation:m.gen});
console.log(JSON.stringify({all:Dex.mod('gen3').moves.all().filter(m=>m.num>0&&m.num<=354&&(!m.id.startsWith('hiddenpower')||m.id==='hiddenpower')).map(m=>row(null,Dex.mod('gen3').moves.get(m.id))), examples:ids.map(name=>({name,generations:[1,2,3,4].map(g=>{const d=Dex.mod('gen'+g),m=d.moves.get(name);return {generation:g,available:m.exists&&m.gen<=g,type:m.gen<=g?m.type:null,category:m.gen<=g?m.category:null}})}))}));
"""
    data = json.loads(
        subprocess.check_output(["node", "-e", code, str(sim), json.dumps(EXAMPLES)], text=True)
    )
    by_id = {r["id"]: r for r in data["all"]}
    aliases = {
        "FAINT_ATTACK": "feintattack",
        "VICE_GRIP": "visegrip",
        "HI_JUMP_KICK": "highjumpkick",
        "SMELLING_SALT": "smellingsalts",
    }
    exceptions, mismatches = [], []
    source = metadata(root)
    for token, fact in source.items():
        key = aliases.get(token, token.lower().replace("_", ""))
        actual = by_id.get(key)
        if actual is None:
            raise ValueError(f"Missing simulator move {token}")
        record = dict(
            move=fact["name"],
            source=dict(
                type="???" if fact["type"] == "Mystery" else fact["type"], category=fact["category"]
            ),
            simulator=dict(type=actual["type"], category=actual["category"]),
        )
        if record["source"] != record["simulator"]:
            mismatches.append(record)
        if (
            token in ("HIDDEN_POWER", "WEATHER_BALL")
            or fact["power_kind"] == "special_damage"
            or token == "BEAT_UP"
        ):
            exceptions.append(
                dict(move=fact["name"], kind=fact["power_kind"], notes=fact["caveats"])
            )
    return dict(
        moves=data["examples"],
        audit=dict(
            checked=len(source),
            agreements=len(source) - len(mismatches),
            exceptions=exceptions,
            mismatches=mismatches,
        ),
        notes=[
            "Categories shown are base move data. Hidden Power and Weather Ball can change type and category during a Generation III battle.",
            "Fixed and special damage moves require their own damage rules even when categorized Physical or Special.",
            "Moves introduced after a generation are unavailable, even if its simulator Dex exposes inherited definitions.",
        ],
    )
