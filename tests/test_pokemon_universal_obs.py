import json
import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT as SIM

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not SIM.exists(), reason="Pinned simulator")
def test_generations_legal_shapes_and_privacy():
    script = """
const {Battle}=require(process.argv[1]),f=require('./pokemon/universal_obs');
const rows=[];
const assert=require('node:assert/strict');
for(const gen of [3,4]){
 const b=new Battle({formatid:'gen'+gen+'customgame',seed:[1,2,3,4],
 p1:{name:'a',team:[{species:'Castform',moves:['Weather Ball','Tackle']}]},
 p2:{name:'b',team:[{species:'Golduck',ability:'Damp',moves:['Surf']}]}});
 b.field.weather='raindance';
 const before=f.encode(b.p1);
 assert.equal(before.actions[0].features[5],0.4);
 b.p2.active[0].ability='cloudnine';
 assert.deepEqual(before,f.encode(b.p1));
 assert.equal(f.publicWeather(b.p1).battle.field.effectiveWeather(),'raindance');
 b.destroy();
}
for(let gen=1;gen<=4;gen++){
 const b=new Battle({formatid:'gen'+gen+'customgame',seed:[1,2,3,4],
 p1:{name:'a',team:[{species:'Starmie',moves:['Surf','Recover','Thunderbolt','Psychic']},{species:'Snorlax',moves:['Rest','Body Slam']}]},
 p2:{name:'b',team:[{species:'Gengar',moves:['Shadow Ball','Thunderbolt']},{species:'Golem',moves:['Earthquake']}]}});
 const before=f.encode(b.p1);
 b.p2.active[0].item='leftovers';b.p2.active[0].ability='pressure';b.p2.active[0].set.ivs.spe=0;
 b.p2.active[0].moveSlots[0].id='flamethrower';b.p2.pokemon[1].hp=1;
 const privateSafe=JSON.stringify(before)===JSON.stringify(f.encode(b.p1));
 b.p1.activeRequest.active[0].moves[0].disabled=true;
 const disabled=f.encode(b.p1);
 b.p1.activeRequest={forceSwitch:[true]};
 const forced=f.encode(b.p1);
 b.p1.activeRequest={wait:true};
 rows.push({before,privateSafe,disabled,forced,wait:f.encode(b.p1)});b.destroy();
}
console.log(JSON.stringify({rows,s:f.stateNames.length,a:f.actionNames.length}));
"""
    d = json.loads(subprocess.check_output(["node", "-e", script, str(SIM)], cwd=ROOT))
    for i, r in enumerate(d["rows"]):
        assert r["privateSafe"]
        assert r["before"]["state"][:4] == [int(j == i) for j in range(4)]
        assert len(r["before"]["state"]) == d["s"]
        assert len(r["before"]["actions"]) == 5
        assert all(len(a["features"]) == d["a"] for a in r["before"]["actions"])
        assert all(-1 <= v <= 1 for v in r["before"]["state"])
        assert "move 1" not in [a["command"] for a in r["disabled"]["actions"]]
        assert [a["command"] for a in r["forced"]["actions"]] == ["switch 2"]
        assert not r["wait"]["actions"]
