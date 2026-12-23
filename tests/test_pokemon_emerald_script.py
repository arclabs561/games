"""The Tower opponent against branches of the pinned Emerald AI script.

Expected scores come from data/battle_ai_scripts.s, not from the interpreter.
"""

import os
import subprocess
from pathlib import Path

import pytest

SIM = Path(os.environ.get("SHOWDOWN_SIM", "/tmp/p3-dome/pokemon-showdown/dist/sim"))
PRET = Path(os.environ.get("EMERALD_SOURCE", "/tmp/frontier-pret"))
HERE = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (SIM.exists() and PRET.exists()), reason="Pinned Showdown and Emerald unavailable"
)

SETUP = r"""
const assert=require("node:assert/strict");
const {Battle}=require(process.argv[1]);
const ai=require(process.argv[2]);
const tables=ai.load(process.argv[3]);
const set=(species,moves,ability,extra={})=>({species,moves,ability,level:50,nature:"Hardy",
ivs:{hp:15,atk:15,def:15,spa:15,spd:15,spe:15},evs:{hp:0,atk:0,def:0,spa:0,spd:0,spe:0},...extra});
const start=(rival,player)=>new Battle({formatid:"gen3customgame",seed:[1,2,3,4],
p1:{name:"player",team:player},p2:{name:"rival",team:rival}});
// A constant draw makes each random branch in the script explicit.
const low=()=>0, high=()=>0.99999;
const scores=(b,rng)=>ai.scores(tables,b.p2,rng);
const commands=(b,n=400)=>{let x=7;const seen=new Set();for(let i=0;i<n;i++)
seen.add(ai.choose(tables,b.p2,()=>(x=(x*48271)%2147483647)/2147483647));return [...seen].sort();};
"""


def node(script):
    subprocess.run(
        [
            "node",
            "-e",
            SETUP + script,
            str(SIM),
            str(HERE / "pokemon/emerald_script.js"),
            str(PRET),
        ],
        check=True,
    )


def test_weaker_attack_loses_a_point_and_is_never_chosen():
    # AI_TryToFaint: MOVE_NOT_MOST_POWERFUL, Score_Minus1.
    node(r"""
const b=start([set("Snorlax",["Tackle","Body Slam"],"Immunity")],[set("Blissey",["Splash"],"Natural Cure")]);
assert.deepEqual(scores(b,high),[99,100]);
assert.deepEqual(commands(b),["move 2"]);
""")


def test_knockout_adds_four_and_quick_attack_six():
    # AI_TryToFaint_TryToEncourageQuickAttack. Both attacks can finish 1 HP.
    node(r"""
const b=start([set("Raticate",["Quick Attack","Return"],"Guts",{happiness:255}),],[set("Blissey",["Splash"],"Natural Cure")]);
b.p1.active[0].hp=1;
const [quick,normal]=scores(b,high);
assert.equal(quick,106);
assert.ok(normal<quick);
""")


def test_stat_drops_depend_on_the_target():
    # AI_CBM_DefenseDown penalizes the lowest stage and Clear Body or White Smoke only.
    node(r"""
const rival=[set("Persian",["Screech","Splash"],"Limber")];
const at=(player,stage)=>{const b=start(rival,[player]);b.p1.active[0].boosts.def=stage;return scores(b,high)[0];};
const blissey=set("Blissey",["Splash"],"Natural Cure");
assert.equal(at(blissey,0),100);
assert.equal(at(blissey,-6)<=90,true);
assert.equal(at(set("Metagross",["Splash"],"Clear Body"),0),90);
""")


def test_boosts_ignore_the_type_of_the_target():
    # Swords Dance is Normal. MOVE_POWER_OTHER skips the immunity check against a Ghost.
    node(r"""
const b=start([set("Scyther",["Swords Dance","Splash"],"Swarm")],[set("Dusclops",["Splash"],"Pressure")]);
assert.equal(scores(b,high)[0],102);
b.p2.active[0].boosts.atk=6;
assert.equal(scores(b,high)[0],89);
""")


def test_immunity_and_the_dual_type_glitch():
    # Cmd_if_type_effectiveness ignores the flag, so damage raised from 0 to 1 is not x0.
    node(r"""
const attack=[set("Swampert",["Earthquake","Splash"],"Torrent")];
const on=(species,ability)=>scores(start(attack,[set(species,["Splash"],ability)]),high)[0];
assert.equal(on("Pidgeot","Keen Eye"),90);
assert.equal(on("Skarmory","Keen Eye"),100);
""")


def test_forced_replacement_prefers_a_super_effective_move():
    # GetMostSuitableMonToSwitchInto checks typing first, then needs a strong move.
    node(r"""
const b=start([set("Snorlax",["Splash"],"Immunity"),set("Blissey",["Splash"],"Natural Cure"),
set("Starmie",["Surf"],"Natural Cure")],[set("Charizard",["Slash"],"Blaze")]);
b.p2.active[0].hp=1;
b.makeChoices("move 1","move 1");
assert.ok(b.p2.activeRequest.forceSwitch);
assert.deepEqual(commands(b),["switch 3"]);
""")


def test_switches_only_for_a_listed_reason():
    node(r"""
const b=start([set("Snorlax",["Body Slam"],"Immunity"),set("Houndoom",["Flamethrower"],"Flash Fire")],
[set("Shedinja",["Splash"],"Wonder Guard")]);
assert.deepEqual(commands(b),["move 1","switch 2"]);
const plain=start([set("Snorlax",["Body Slam"],"Immunity"),set("Houndoom",["Flamethrower"],"Flash Fire")],
[set("Blissey",["Splash"],"Natural Cure")]);
assert.deepEqual(commands(plain),["move 1"]);
// ShouldSwitch tests Arena Trap without the Flying exemption that the engine applies.
const trapped=start([set("Pidgeot",["Return"],"Keen Eye"),set("Houndoom",["Crunch"],"Flash Fire")],
[set("Dugtrio",["Splash"],"Arena Trap")]);
assert.ok(!trapped.p2.activeRequest.active[0].trapped);
trapped.p2.active[0].addVolatile("perishsong");
trapped.p2.active[0].volatiles.perishsong.duration=1;
assert.deepEqual(commands(trapped),["move 1"]);
""")
