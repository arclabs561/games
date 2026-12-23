import json
import random
import subprocess
from pathlib import Path

import pytest

from pokemon.program_search import ACTION, WHEN, breed
from tests.frontier_paths import SHOWDOWN_ROOT

SIM = SHOWDOWN_ROOT


def test_breeding_stays_in_grammar():
    rng = random.Random(0)
    parents = [()]
    for _ in range(500):
        p = breed(parents, rng)
        assert len(p) <= 5 and all(c in WHEN and a in ACTION for c, a in p)
        parents.append(p)


@pytest.mark.skipif(not SIM.exists(), reason="Showdown required")
def test_evolved_move_and_fallback():
    script = """
const {Battle}=require(process.argv[1]);
const p=require('./pokemon/program_player');
const base=require('./pokemon/emerald_player');
const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4],
p1:{name:'a',team:[{species:'Dragonite',moves:['Strength','Surf']}]},
p2:{name:'b',team:[{species:'Rhydon',moves:['Strength']}]}});
const side=b.p1,program=[['opening','physical']];
const initial=p.choose(side,program);
const control=p.choose(side,[])===base.choose(side);
side.activeRequest.active[0].moves[0].disabled=true;
const next=p.choose(side,program);
console.log(JSON.stringify([initial,control,next,side.choose(next)]));
b.destroy();
"""
    result = json.loads(
        subprocess.check_output(
            ["node", "-e", script, str(SIM)], cwd=Path(__file__).resolve().parents[1]
        )
    )
    assert result == ["move 1", True, "move 2", True]
