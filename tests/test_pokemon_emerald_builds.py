import json
import subprocess
from pathlib import Path

import pytest

from pokemon.emerald_builds import options, validate

ROOT = Path("/tmp/frontier-pret")
SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")


@pytest.mark.skipif(
    not ROOT.exists() or not SIM.exists(), reason="Pinned source and engine required"
)
def test_delayed_evolutions_and_showdown_legality():
    sets = []
    for species in ("Bagon", "Shelgon", "Salamence", "Metang", "Metagross"):
        choices = options(ROOT, species)
        assert len(choices) >= 3
        for c in choices:
            sets.append(
                dict(
                    species=species,
                    level=50,
                    moves=c["moves"],
                    ability="Intimidate"
                    if species == "Salamence"
                    else "Rock Head"
                    if species in ("Bagon", "Shelgon")
                    else "Clear Body",
                )
            )
    script = """const {Dex,TeamValidator}=require(process.argv[1]);const v=new TeamValidator({...Dex.formats.get('gen3customgame'),name:'audit',ruleset:['Obtainable','Max Level = 50']});let s='';process.stdin.on('data',x=>s+=x);process.stdin.on('end',()=>{for(const t of JSON.parse(s)){const e=v.validateTeam([t]);if(e)throw Error(JSON.stringify([t,e]));}console.log('valid')});"""
    assert (
        subprocess.check_output(
            ["node", "-e", script, str(SIM)], input=json.dumps(sets), text=True
        ).strip()
        == "valid"
    )
    assert "Meteor Mash" in options(ROOT, "Metagross")[0]["moves"]
    a = options(ROOT, "Salamence")[1]
    b = options(ROOT, "Metagross")[0]
    with pytest.raises(ValueError, match="TM copies"):
        validate([a, b])
    validate([a, b], {"TM26": 2})
    validate([options(ROOT, "Salamence")[0], options(ROOT, "Metagross")[2]])
