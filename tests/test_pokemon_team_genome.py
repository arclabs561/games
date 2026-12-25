"""Identity and transmission regressions using published P101 members."""

import json
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from pokemon.p101_provenance import report
from pokemon.team_genome import battle_key, contributions, identity, unordered_moves_key

ROOT = Path(__file__).resolve().parents[1]


def pair():
    row = json.loads((ROOT / "pokemon/results/p101.json").read_text())["rows"][2]
    a = deepcopy(row["entries"][15])
    b = deepcopy(a)
    a["program"] = b["program"] = None
    return a, b


def offspring(a, b):
    return dict(
        team=deepcopy(b["team"]),
        parents=[0, 1],
        op="crossover",
        slot=None,
        inherited=[[1] * 4 for _ in range(3)],
        second_slots=[0, 1, 2],
        order=None,
    )


def test_order_is_genome_and_battle_trait():
    a, b = pair()
    b["team"][0]["moves"].reverse()
    assert identity(a["team"]) != identity(b["team"])
    assert unordered_moves_key(a["team"]) == unordered_moves_key(b["team"])
    assert battle_key(a) != battle_key(b)


def test_membership_survives_shuffle_but_order_does_not():
    a, b = pair()
    b["team"][0]["moves"].reverse()
    child = offspring(a, b)
    assert contributions(child, [a, b]) == [1]
    child["shuffled_moves"] = 0
    assert contributions(child, [a, b]) == []
    b["team"][0]["moves"][0] = "Splash"
    child = offspring(a, b)
    child["team"][0]["moves"].reverse()
    child["shuffled_moves"] = 0
    assert contributions(child, [a, b]) == [1]


def test_real_policy_tie_changes_selected_move():
    script = r"""
const choose = require('./pokemon/generation_policy').choose;
function selected(ids) {
 const moves = ids.map(id=>({id, pp:10, disabled:false}));
 const side = {activeRequest:{active:[{moves}]}, active:[{}], foe:{active:[{}]},
 battle:{gen:3,dex:{moves:{get:id=>({id,category:'Status'})}}}};
 return ids[Number(choose(side).split(' ')[1])-1];
}
process.stdout.write(JSON.stringify([selected(['protect','splash']),selected(['splash','protect'])]));
"""
    result = subprocess.run(
        ["node", "-e", script], cwd=ROOT, capture_output=True, text=True, check=True, timeout=10
    )
    assert json.loads(result.stdout) == ["protect", "splash"]


def test_archive_must_match_published_hash(tmp_path):
    frozen = tmp_path / "frozen.json"
    frozen.write_text("[]")
    with pytest.raises(ValueError, match="hash"):
        report(frozen, ROOT / "pokemon/results/p101.json")
