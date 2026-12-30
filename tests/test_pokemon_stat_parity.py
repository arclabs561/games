"""Check Gen III IV/EV arithmetic against the simulation used by the player."""

import json
import subprocess

import pytest

from pokemon.overnight import HERE
from pokemon.stat_goals import NATURES, STATS, stat_value
from tests.frontier_paths import SHOWDOWN_ROOT


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned Showdown")
def test_stat_grid_and_every_catalog_base_stat():
    details = json.loads((HERE / "results/width.json").read_bytes())["details"]
    bases = {k: v["base"] for k, v in details.items()}
    natures = [nature for row in NATURES for nature in row]
    # Every IV x EV pair for each stat, cycling through all 25 natures.
    grid = []
    for j, stat in enumerate(STATS):
        for iv in range(32):
            for ev in range(256):
                nature = natures[(j + iv * 256 + ev) % 25]
                expected = stat_value(stat, bases["Swampert"][stat], iv, ev, 50, nature)
                grid.append([stat, iv, ev, nature, expected])
    script = r"""
const {Battle}=require(process.argv[1]);
const assert=require('node:assert/strict');
const {grid,bases}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
 p1:{team:[{species:'Swampert',level:50,moves:['Surf']}]},
 p2:{team:[{species:'Shedinja',level:50,moves:['Shadow Ball']}]}});
try {
 for(const [name,base] of Object.entries(bases)){
   assert.deepEqual(b.dex.species.get(name).baseStats,base,name);
 }
 assert.equal(b.p2.active[0].maxhp,1);
 const base=b.p1.active[0].species.baseStats;
 for(const [key,iv,ev,nature,want] of grid){
   const set={level:50,ivs:{[key]:iv},evs:{[key]:ev},nature};
   assert.equal(b.statModify(base,set,key),want,[key,iv,ev,nature].join(' '));
 }
} finally {b.destroy()}
"""
    subprocess.run(
        ["node", "-e", script, str(SHOWDOWN_ROOT)],
        input=json.dumps(dict(grid=grid, bases=bases)),
        text=True,
        check=True,
        timeout=120,
    )


@pytest.mark.skipif(not SHOWDOWN_ROOT.exists(), reason="Requires pinned Showdown")
def test_hidden_power_corners_and_zero_ivs_survive_the_battle_constructor():
    script = r"""
const {Battle}=require(process.argv[1]),assert=require('node:assert/strict');
const keys=['hp','atk','def','spa','spd','spe'];
for(let mask=-1;mask<64;mask++){
  const ivs=Object.fromEntries(keys.map((key,i)=>[key,mask<0?0:(mask & (1<<i))?31:3]));
  const evs={hp:255,atk:0,def:0,spa:0,spd:0,spe:255};
  const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
    p1:{team:[{species:'Doduo',level:50,moves:['Hidden Power'],ivs:{...ivs},evs:{...evs}}]},
    p2:{team:[{species:'Swampert',level:50,moves:['Surf']}]}});
  try {
    const m=b.p1.active[0];
    assert.deepEqual(m.set.ivs,ivs);
    assert.deepEqual(m.set.evs,evs);
    assert.deepEqual([m.hpType,m.hpPower],mask<0?['Fighting',30]:['Dark',70]);
  } finally {b.destroy()}
}
"""
    subprocess.run(["node", "-e", script, str(SHOWDOWN_ROOT)], check=True, timeout=120)
