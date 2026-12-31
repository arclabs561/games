"""One Kakuna for many battles: no seat may learn from another, and a shared batch may not change a battle."""

import json
import os
import shutil
import subprocess
import sys

import pytest

from pokemon.evolve import battles, outside

HOME = os.environ.get("KAKUNA_HOME")
network = pytest.mark.skipif(not HOME, reason="needs KAKUNA_HOME, a network of 600 MB")
SERVER = battles.HERE.parent / "kakuna_server.py"

FAKE = """
import json, os, select, sys
from pathlib import Path
hub = Path(sys.argv[2])
door, callers = os.open(hub / "door", os.O_RDWR), {}
while True:
    ready = select.select([door, sys.stdin.fileno(), *callers], [], [])[0]
    if sys.stdin.fileno() in ready:
        break
    if door in ready:
        for name in os.read(door, 999).decode().split():
            f = os.open(hub / f"{name}.to", os.O_RDONLY)
            callers[f] = (name, os.open(hub / f"{name}.from", os.O_WRONLY))
    for f in [x for x in ready if x in callers]:
        text = os.read(f, 1 << 20)
        if text:
            os.write(callers[f][1], (json.dumps({"name": callers[f][0], "asked": json.loads(text)}) + "\\n").encode())
        else:
            del callers[f]
"""

ASK = """
const {ask} = require(process.argv[1]);
const got = [];
for (let i = 0; i < 20; i++) got.push(ask({i, mine: process.argv[2]}));
console.log(JSON.stringify({pid: process.pid, got}));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_every_worker_of_a_hub_gets_the_replies_to_its_own_requests(tmp_path, monkeypatch):
    (tmp_path / "metamon-env/bin").mkdir(parents=True)
    (tmp_path / "metamon-env/bin/python").symlink_to(sys.executable)
    (tmp_path / "kakuna_server.py").write_text(FAKE)
    monkeypatch.setenv("KAKUNA_HOME", str(tmp_path))
    player = str(battles.HERE.parent / "outside_player.js")
    with outside.hub(tmp_path) as env:
        workers = [
            subprocess.Popen(["node", "-e", ASK, player, str(k)], stdout=subprocess.PIPE, env=env)
            for k in range(4)
        ]
        said = [json.loads(p.communicate(timeout=60)[0]) for p in workers]
    for k, one in enumerate(said):
        assert [x["asked"] for x in one["got"]] == [{"i": i, "mine": str(k)} for i in range(20)]
        assert {x["name"] for x in one["got"]} == {str(one["pid"])}


def inside(code: str) -> str:
    """Run some code beside the server, in the network's own Python."""
    start = f"""
import sys
from importlib.util import module_from_spec, spec_from_file_location
sys.argv = ["server", {HOME!r}, "nowhere"]
spec = spec_from_file_location("server", {str(SERVER)!r})
K = module_from_spec(spec)
spec.loader.exec_module(K)
torch = K.torch
"""
    r = subprocess.run([f"{HOME}/metamon-env/bin/python", "-B", "-c", start + code], capture_output=True, text=True, timeout=600)  # fmt: skip
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stderr


@network
def test_a_seat_remembers_only_the_opponents_that_it_met_itself():
    inside("""
from types import SimpleNamespace
model = K.pretrained.Kakuna()
memory, luck = SimpleNamespace(clear=lambda row: None), torch.Generator()
one, two = (K.Game(model, memory, k, luck, dict(gen=3, me=f"p{k + 1}", foes=6, seed=1)) for k in range(2))
seen = lambda g: g.see.base_obs_space
seen(one).revealed_opponents.add("snorlax")
seen(one).any_opponent_asleep = True
assert seen(two).revealed_opponents == set() and not seen(two).any_opponent_asleep
assert one.reward is not two.reward
""")


@network
def test_seats_at_different_turns_decide_in_one_batch_as_they_do_alone():
    inside("""
model = K.pretrained.Kakuna()
policy = model.initialize_agent().policy.eval()
n = model.action_space.gym_space.n
torch.manual_seed(0)
turns = [9, 4, 1]  # how long each seat has played
tokens, numbers = torch.randint(0, 500, (9, 3, 106), dtype=torch.int32), torch.rand(9, 3, 55) * 2 - 1

class Seat:
    def __init__(self, k, row):
        self.k, self.row, self.step = k, row, 0
    def look(self, q):
        return dict(text_tokens=tokens[self.step, self.k], numbers=numbers[self.step, self.k], illegal_actions=torch.zeros(n, dtype=torch.bool)), torch.zeros(1 + n)
    def draw(self, chances, sample):
        self.chances = chances[-1]
        return 0
    def act(self, action):
        self.step += 1
        return {}

def last(together):
    memory, seats = K.Memory(policy, 3, "cpu"), [Seat(k, k) for k in range(3)]
    for t in range(9):
        now = [s for s in seats if t >= 9 - turns[s.k]]
        for some in [now] if together else [[s] for s in now]:
            K.decide(policy, memory, [(s, dict(sample=True)) for s in some])
    return torch.stack([s.chances for s in seats])

alone, batch = last(False), last(True)
assert alone.std(0).max() > 0.01, "the seats must differ, or this shows nothing"
assert torch.allclose(alone, batch, atol=2e-3), (alone - batch).abs().max()
""")


@network
def test_a_row_that_is_taken_again_or_full_starts_and_goes_on_as_a_new_one():
    inside("""
from types import SimpleNamespace
one = lambda: SimpleNamespace(data=torch.full((1, 1, 3, 1, 1), torch.nan))
policy = SimpleNamespace(traj_encoder=SimpleNamespace(init_hidden_state=lambda *_: SimpleNamespace(key_cache=one(), val_cache=one())))
memory = K.Memory(policy, 2, "cpu")
memory.rows, memory.acting = torch.tensor([1, 1]), 1  # The second only fills the batch.
for step in range(5):
    keys, _, (rows, at) = memory[0]
    keys[rows, at] = float(step + 1)
    memory.update()
# The last two steps are kept, the next goes behind them, and the other row was never touched.
assert memory.keys[0, 1, :2, 0, 0].tolist() == [4, 5] and memory.length.tolist() == [0, 2]
assert memory.keys[0, 0].abs().sum() == 0
""")


@network
def test_a_recurrent_player_remembers_each_seat_as_if_it_played_alone():
    inside("""
from types import SimpleNamespace
torch.manual_seed(0)
rnn = torch.nn.GRU(4, 5, 2, batch_first=True)
memory = K.remember(SimpleNamespace(traj_encoder=SimpleNamespace(rnn=rnn)), 3, "cpu")
steps = torch.rand(3, 4, 4)
one = memory.take(), memory.take(), memory.take()
last = {}
with torch.no_grad():
    # Seat 0 plays four turns, seat 2 two and seat 1 one, in changing company. The last row of a batch may only fill it.
    for turn, seats in enumerate([[0], [2, 0], [0, 1], [2, 0]]):
        now = torch.tensor([one[s] for s in seats] + [one[seats[0]]])
        x = torch.stack([steps[s, turn] for s in seats] + [steps[seats[0], turn]])[:, None]
        out, after = rnn(x, memory.give(now, len(seats)))
        memory.keep(after)
        last |= {s: out[i, 0] for i, s in enumerate(seats)}
    for s, turns in {0: [0, 1, 2, 3], 1: [2], 2: [1, 3]}.items():
        assert torch.allclose(rnn(steps[s, turns][None])[0][0, -1], last[s], atol=1e-6), s
    memory.clear(one[0])
    assert not memory.values[:, one[0]].any() and memory.values[:, one[2]].any()
""")


@network
def test_a_battle_that_cannot_be_read_does_not_stop_the_others():
    inside("""
class Seat:
    def __init__(self, k):
        self.k = k
    def look(self, q):
        if self.k in (0, 2):
            raise ValueError(f"line {self.k}")
        return self.k
K.choose = lambda policy, memory, asked, seen: [{"choice": f"{g.k} {x}"} for (g, _), x in zip(asked, seen, strict=True)]
replies = K.decide(None, None, [(Seat(k), {}) for k in range(4)])
assert [r.get("choice") for r in replies] == [None, "1 1", None, "3 3"], replies
assert "line 2" in replies[2]["error"] and "line 0" in replies[0]["error"]
assert "line 0" in K.decide(None, None, [(Seat(0), {})])[0]["error"]
""")
