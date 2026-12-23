import json
import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Showdown required")
def test_endurance_preserves_fainted_slots_and_consumes_pp():
    module = Path(__file__).resolve().parents[1] / "pokemon/facility_endurance.js"
    code = """
const {Battle}=require(process.argv[1]);
class Frontier extends Battle { calculatePP(m){return m.pp} start(){for(const s of this.sides)for(const p of s.pokemon)p.ppUps.fill(0);super.start()} }
const run=require(process.argv[2]).run;
const mon={species:'Mewtwo',level:100,ability:'Pressure',nature:'Modest',moves:['Psychic'],evs:{spa:252},ivs:{hp:20},item:''};
const dead={...mon,hp:0,maxhp:330,status:'',pp:[2]};
const rival=[{species:'Magikarp',level:1,ability:'Swift Swim',moves:['Splash']}];
const game={team:[dead,{...mon,pp:[2]}],rival,seed:[1,2,3,4],aiSeed:7,trainer:0};
const a=run(Frontier,game);
const b=run(Frontier,{...game,team:a.party});
console.log(JSON.stringify([a,b]));
"""
    a, b = json.loads(
        subprocess.check_output(["node", "-e", code, str(SHOWDOWN_ROOT), str(module)], text=True)
    )
    assert a["winner"] == b["winner"] == "p1"
    assert a["party"][0] == b["party"][0]
    assert a["party"][0]["hp"] == 0
    assert a["party"][1]["pp"] == [1]
    assert b["party"][1]["pp"] == [0]
    assert a["party"][1]["hp"] == b["party"][1]["hp"]
