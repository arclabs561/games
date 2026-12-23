import json
import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT

SIM = SHOWDOWN_ROOT
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not SIM.exists(), reason="Pinned Showdown required")
def test_observable_features_and_legal_actions():
    script = """
const {Battle}=require(process.argv[1]),{encode,names}=require("./pokemon/p21_features");
const b=new Battle({formatid:"gen3customgame",seed:[1,2,3,4],
p1:{name:"p1",team:[{species:"Starmie",moves:["Surf","Recover","Thunderbolt","Rain Dance"]},{species:"Snorlax",moves:["Rest","Strength"]}]},
p2:{name:"p2",team:[{species:"Dragonite",moves:["Wing Attack","Ice Beam"]},{species:"Tyranitar",moves:["Crunch"]}]}});
const a=encode(b.p1);
b.p2.active[0].set.ivs.atk=0;b.p2.active[0].set.nature="Adamant";
b.p2.active[0].item="choiceband";b.p2.active[0].moveSlots[0].id="flamethrower";
b.p2.pokemon[1].hp=1;b.p2.pokemon[1].item="leftovers";
const unchanged=JSON.stringify(a)===JSON.stringify(encode(b.p1));
b.p1.activeRequest.active[0].moves[0].disabled=true;
const disabled=encode(b.p1).map(r=>r.action);
b.p1.active[0].trapped=true;
const trapped=encode(b.p1).map(r=>r.action);
b.log.push("|move|"+String(b.p2.active[0])+"|Ice Beam|"+String(b.p1.active[0]));
const reveal=encode(b.p1)[0].x[names.indexOf("revealed_moves")];
b.p1.activeRequest={forceSwitch:[true]};
const forced=encode(b.p1);
b.p1.activeRequest={wait:true};
const wait=encode(b.p1);
console.log(JSON.stringify({a,names,unchanged,disabled,trapped,reveal,forced,wait}));b.destroy();
"""
    d = json.loads(subprocess.check_output(["node", "-e", script, str(SIM)], cwd=ROOT))
    assert d["unchanged"]
    assert len(d["a"]) == 5
    assert all(len(r["x"]) == len(d["names"]) and all(-1 <= x <= 1 for x in r["x"]) for r in d["a"])
    assert "move 1" not in d["disabled"]
    assert "switch 2" not in d["trapped"]
    assert d["reveal"] == 0.25
    assert [r["action"] for r in d["forced"]] == ["switch 2"]
    assert d["wait"] == []


@pytest.mark.skipif(not SIM.exists(), reason="Pinned Showdown required")
def test_support_identity_and_legacy_schema():
    script = """
const {Battle}=require(process.argv[1]),f=require("./pokemon/p21_features");
const b=new Battle({formatid:"gen3customgame",seed:[1,2,3,4],
p1:{name:"p1",team:[{species:"Dragonite",moves:["Rain Dance","Sunny Day","Dragon Dance","Thunder Wave"]}]},
p2:{name:"p2",team:[{species:"Gengar",moves:["Shadow Ball"]}]}});
const old=f.encode(b.p1,-10,true),current=f.encode(b.p1);
const values=current.map(r=>Object.fromEntries(f.names.map((n,i)=>[n,r.x[i]])));
const legacy=current.every((r,i)=>JSON.stringify(r.x.slice(0,43))===JSON.stringify(old[i].x));
const before=JSON.stringify(current);
b.p2.active[0].ability="waterabsorb";b.p2.active[0].item="choicescarf";b.p2.active[0].set.ivs.spe=0;
const hidden=before===JSON.stringify(f.encode(b.p1));
console.log(JSON.stringify({oldLength:f.legacyNames.length,newLength:f.names.length,values,legacy,hidden}));
b.destroy();
"""
    d = json.loads(subprocess.check_output(["node", "-e", script, str(SIM)], cwd=ROOT))
    rain, sun, dance, paralysis = d["values"]
    assert d["oldLength"] == 43 and d["newLength"] > 100
    assert d["legacy"] and d["hidden"]
    assert rain["sets_raindance"] == 1 and sun["sets_raindance"] == 0
    assert sun["sets_sunnyday"] == 1 and rain["sets_sunnyday"] == 0
    assert dance["own_change_atk"] == dance["own_change_spe"] == pytest.approx(1 / 6)
    assert paralysis["causes_par"] == 1 and dance["causes_par"] == 0
