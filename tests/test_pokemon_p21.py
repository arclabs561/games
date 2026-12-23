import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pokemon.emerald_probe import WORKER
from pokemon.p21 import compare, rosters
from pokemon.p21_net import Policy, pairs

SIM = Path("/tmp/p3-dome/pokemon-showdown/dist/sim")


def test_pairing_and_sample_units():
    b = [[0, 1], [1, 1]]
    a = [[[1, 0], [1, 1]]] * 5
    score = compare(b, a, [1])
    assert score["rows"][0] == dict(n=10, base=5, learned=5, gains=5, losses=5)
    assert score["difference"] == score["transfer"]["difference"] == 0
    teams, labels = rosters()
    assert len(teams) == 15 and sum(r["heldout"] for r in labels) == 9


def test_neural_rank_and_credit():
    data = dict(options=[dict(x=[1.0, 0.0]), dict(x=[0.0, 1.0])], k=0)
    assert not len(pairs([dict(data, outcomes=[1, 1])])[0])
    net = Policy(["a", "b"], 4)
    net.fit([data], [], 50)
    assert (np.tanh(net.hidden).T @ net.out)[0] > (np.tanh(net.hidden).T @ net.out)[1]
    net.fit([data], [dict(data, outcomes=[0, 1])], 500)
    values = np.tanh(net.hidden).T @ net.out
    assert values[1] > values[0]


@pytest.mark.skipif(not SIM.exists(), reason="Pinned Showdown required")
def test_simulator_intervention_and_reproducibility():
    mons = rosters()[0]
    q = dict(team=mons[1], rival=mons[3], trainer=242, seed=[1, 2, 3, 4], aiSeed=1, draw=0)

    def request(mode, model=None):
        data = json.dumps(dict(batch=[q], mode=mode, model=model))
        return json.loads(
            subprocess.check_output(
                ["node", str(WORKER), str(SIM)], input=data + "\n", text=True, timeout=20
            )
        )

    demo = request("demo")
    assert demo["games"][0]["opening"] == request("base")["games"][0]["opening"]
    net = Policy(demo["names"], 0)
    net.fit(demo["games"][0]["examples"], [], 80)
    a = request("practice", net.weights())["games"][0]
    b = request("test", net.weights())["games"][0]
    r = a["examples"][0]
    assert len(r["outcomes"]) == len(r["options"]) == a["games"]
    assert a["win"] == r["outcomes"][r["k"]] == b["win"]
    assert a["opening"] == b["opening"]
    assert [o["index"] for o in r["options"]] == list(range(6))
    scores = np.tanh(np.array([o["x"] for o in r["options"]]) @ net.hidden.T) @ net.out
    assert r["options"][int(scores.argmax())]["action"] == b["opening"]


@pytest.mark.skipif(not SIM.exists(), reason="Pinned Showdown required")
def test_old_model_support_and_reordered_schema_rejection():
    script = """
const assert=require("node:assert/strict");
const policy=require("./pokemon/p21_policy");
const models=require("./pokemon/results/p21-models.json");
const {legacyNames,names}=require("./pokemon/p21_features");
assert.ok(names.length>legacyNames.length);
for(const m of models){
  assert.deepEqual(m.names,legacyNames);
  policy.controller(m,null,null,false);
  assert.throws(()=>policy.controller({...m,names:m.names.slice().reverse()},null,null,false),/schema/);
}
"""
    subprocess.run(["node", "-e", script], cwd=WORKER.parent.parent, check=True)
