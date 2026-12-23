import json
import subprocess
from pathlib import Path

import pytest

from tests.frontier_paths import SHOWDOWN_ROOT

ROOT = Path(__file__).resolve().parents[1]
SIM = SHOWDOWN_ROOT


@pytest.mark.skipif(not SIM.exists(), reason="Pinned Showdown required")
def test_cartridge_scoring_branches_and_history():
    script = r"""
const {Battle}=require(process.argv[1]);
const ai=require('./pokemon/p20_ai');
const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
p1:{name:'A',team:[{species:'Tyranitar',level:100,moves:['Dragon Dance','Rock Slide','Rest','Earthquake']}]},
p2:{name:'B',team:[{species:'Aerodactyl',level:100,moves:['Snatch','Strength']}]}});
const me=b.p1.active[0],foe=b.p2.active[0],dex=b.dex;
const dd=dex.moves.get('Dragon Dance'),rest=dex.moves.get('Rest');
const a=ai.viability(dd,me,foe,[],()=>.75);
const no=ai.viability(dd,me,foe,[],()=>.25);
me.hp=Math.floor(me.maxhp*.3);
const heal=ai.viability(rest,me,foe,[],()=>.5);
const stolen=ai.viability(rest,me,foe,['snatch'],()=>0);
const before=ai.scores(b.p1,()=>.9);
me.boosts.atk=6;
const after=ai.scores(b.p1,()=>.9);
foe.hp=1;
const ko=ai.scores(b.p1,()=>.9);
b.log.push('|move|'+String(foe)+'|Snatch|'+String(me));
b.log.push('|-item|'+String(foe)+'|Lum Berry');
const h=ai.history(b.p1),again=ai.history(b.p1);
console.log(JSON.stringify({a,no,heal,stolen,penalty:before[0].score-after[0].score,
quake:ko[3],rock:ko[1],seen:h.moves[String(foe)],item:again.items[String(foe)]}));b.destroy();
"""
    d = json.loads(subprocess.check_output(["node", "-e", script, str(SIM)], cwd=ROOT))
    assert (d["a"], d["no"], d["heal"], d["stolen"]) == (1, 0, 3, 0)
    assert d["penalty"] == 10
    assert d["rock"]["score"] >= 104
    assert d["quake"]["damage"] == 0 and d["quake"]["score"] <= 90
    assert d["seen"] == ["snatch"] and d["item"] == "lumberry"


@pytest.mark.skipif(not SIM.exists(), reason="Pinned Showdown required")
def test_self_field_and_status_targeting_and_fixed_damage():
    script = r"""
const {Battle}=require(process.argv[1]);
const ai=require('./pokemon/p20_ai');
function sample(foeSpecies, moves, status='') {
 const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
 p1:{name:'A',team:[{species:'Alakazam',level:60,moves}]},
 p2:{name:'B',team:[{species:foeSpecies,level:60,moves:['Strength']}]}});
 b.p2.active[0].status=status;
 const rows=ai.scores(b.p1,()=>.9);b.destroy();return rows;
}
console.log(JSON.stringify({
 ghost:sample('Gengar',['Recover','Sunny Day','Growl','Rest'],'par'),
 normal:sample('Snorlax',['Recover','Sunny Day','Growl','Rest']),
 fixed:sample('Snorlax',['Seismic Toss','Night Shade','Sonic Boom','Dragon Rage']),
 status:sample('Snorlax',['Thunder Wave','Toxic','Recover','Sunny Day'],'par'),
 immune:sample('Gengar',['Seismic Toss','Strength','Recover','Sunny Day'])}));
"""
    d = json.loads(subprocess.check_output(["node", "-e", script, str(SIM)], cwd=ROOT))
    assert [r["score"] for r in d["ghost"][:3]] == [100, 100, 100]
    assert d["ghost"][3]["score"] == d["normal"][3]["score"]
    assert [r["damage"] for r in d["fixed"]] == [60, 0, 20, 40]
    assert [r["score"] for r in d["status"]] == [90, 90, 100, 100]
    assert d["immune"][0]["damage"] == d["immune"][1]["damage"] == 0
