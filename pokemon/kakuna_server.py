"""Kakuna (Metamon, Grigsby et al. 2025), or another of Metamon's players, for our battles.

Runs in Metamon's own environment, not this project's. It reads one JSON line per
decision from a pipe: the battle's new public lines, our own request, nothing else.

Usage: python kakuna_server.py HOME FROM TO [mps]
   or: python kakuna_server.py HOME HUB [mps]
HOME holds metamon-kakuna/, cache/ and kakuna-run/. The first serves one caller. In the second, HUB is a folder
where many callers may join, and all requests that wait are decided at once. That is much faster than many
servers, which slow each other down. The hub ends when its standard input closes.

METAMON_MODEL names another class of metamon.rl.pretrained, and METAMON_EPOCH one of its saves. The weights
are HOME/metamon-FOLDER/policy_epoch_N.pt, with FOLDER as on Hugging Face. Each player reads the battle through
the program it learned with: poke-env for the models of the paper, Metamon's own reader for the later ones.
"""

import copy
import json
import os
import select
import sys
import traceback
from importlib import import_module
from pathlib import Path
from typing import Any

home, places = Path(sys.argv[1]), sys.argv[2:]
device = places.pop() if places[-1] in ("cpu", "mps") else "cpu"
os.environ.update(
    METAMON_CACHE_DIR=str(home / "cache"),
    WANDB_MODE="disabled",
    HF_HUB_OFFLINE="1",
    TORCHDYNAMO_DISABLE="1",
)
if device == "cpu":
    os.environ["ACCELERATE_USE_CPU"] = "1"
# Open both pipes before the slow imports, so a failure closes them and the caller sees it.
pipes = (
    (os.open(places[0], os.O_RDONLY), os.open(places[1], os.O_WRONLY)) if len(places) == 2 else None
)
sys.stdout = sys.stderr

import logging  # noqa: E402

# These belong to Metamon's environment.
torch = import_module("torch")
transformer: Any = import_module("amago.nets.transformer")

torch.set_num_threads(int(os.environ.get("KAKUNA_THREADS", "2")))
# Two for each caller.
SEATS = 128


def rounded(size, step, device):
    """Metal compiles its work anew for every size it has not met, which takes longer than the work. So it meets few."""
    return size if device.type == "cpu" else -(-size // step) * step


def attention(self, qkv, key_cache=None, val_cache=None, cache_seqlens=None):
    """FlashAttention's sliding window in plain PyTorch. The original needs an NVIDIA card."""
    q, k, v = qkv.unbind(2)
    length, width = q.shape[1], q.shape[3]
    if key_cache is None or val_cache is None or cache_seqlens is None:
        here = torch.arange(length, device=q.device)
        ahead = here[None, None, :] > here[None, :, None]
        behind = here[None, None, :] < here[None, :, None] - self.window_size[0]
        hidden = ahead | (behind if self.window_size[0] >= 0 else torch.zeros_like(ahead))
    else:
        # Seats at different turns share a batch. Shorter ones have older numbers behind their end, hidden below.
        rows, cache_seqlens = cache_seqlens
        key_cache[rows, cache_seqlens], val_cache[rows, cache_seqlens] = (
            k[:, 0].to(key_cache.dtype),
            v[:, 0].to(val_cache.dtype),
        )
        most = min(rounded(int(cache_seqlens.max()) + 1, 32, q.device), key_cache.shape[1])
        k, v = key_cache[rows, :most].to(q.dtype), val_cache[rows, :most].to(q.dtype)
        there, now = (
            torch.arange(most, device=q.device)[None, None, :],
            cache_seqlens[:, None, None],
        )
        hidden = there > now
        if self.window_size[0] >= 0:
            hidden = hidden | (there < now - self.window_size[0])
    scores = torch.einsum("blhe,bshe->bhls", q, k) / width**0.5
    scores = scores.masked_fill(hidden[:, None], -torch.inf)
    return torch.einsum("bhls,bshe->blhe", scores.softmax(-1), v)


transformer.flash_attn = True
transformer.FlashAttention.forward = attention

ForwardException = import_module("metamon.backend.replay_parser.exceptions").ForwardException
MetamonBackendBattle = import_module("metamon.env.metamon_battle").MetamonBackendBattle
PokeEnvBattle = import_module("poke_env.environment").Battle
UniversalAction = import_module("metamon.interface").UniversalAction
UniversalState = import_module("metamon.interface").UniversalState
pretrained = import_module("metamon.rl.pretrained")
ensemble = import_module("metamon.rl.experimental.ensemble.ensemble")


def local_checkpoint(self, checkpoint):
    # Three folders below HOME/kakuna-run is where it writes; the file itself is ours.
    file = Path(f"metamon-{self.model_name}", f"policy_epoch_{checkpoint}.pt")
    return Path(home, "kakuna-run", "a", "b", "..", "..", "..", file)


# Set on the parent, because an ensemble builds its members by name.
pretrained.PretrainedModel.get_path_to_checkpoint = local_checkpoint


def remember(policy, seats, device):
    """The kind of memory that this network needs."""
    if isinstance(policy, ensemble.HeuristicRouterEnsemblePolicy):
        return Together(policy, seats, device)
    return (Recurrent if hasattr(policy.traj_encoder, "rnn") else Memory)(policy, seats, device)


class Memory:
    """What every seat remembers, each in a row of its own. Amago's own memory needs all rows to act each time."""

    def __init__(self, policy, seats, device):
        one = policy.traj_encoder.init_hidden_state(1, device)
        self.keys, self.values = (
            torch.zeros_like(x.data).repeat(1, seats, 1, 1, 1)
            for x in (one.key_cache, one.val_cache)
        )
        self.length = torch.zeros(seats, dtype=torch.int64, device=device)
        self.free = list(range(seats))[::-1]
        self.rows, self.acting = self.length[:0], 0

    def take(self):
        if not self.free:
            raise RuntimeError("More seats than the memory holds")
        return self.free.pop()

    def clear(self, row):
        self.length[row] = 0

    def give(self, rows, acting):
        """The memory in the form in which the network takes it, for the rows that ask. The first `acting` count."""
        self.rows, self.acting = rows, acting
        return self

    def keep(self, after):
        """The transformer has already written what is new."""

    def __getitem__(self, layer):
        return self.keys[layer], self.values[layer], (self.rows, self.length[self.rows])

    def update(self):
        rows = self.rows[: self.acting]
        self.length[rows] += 1
        # A full row forgets its oldest step.
        for row in rows[self.length[rows] == self.keys.shape[2]].tolist():
            for x in (self.keys, self.values):
                x[:, row, :-1] = x[:, row, 1:].clone()
            self.length[row] -= 1


class Recurrent(Memory):
    """The same for a recurrent network, which remembers a fixed number of values."""

    def __init__(self, policy, seats, device):
        rnn = policy.traj_encoder.rnn
        self.values = torch.zeros(rnn.num_layers, seats, rnn.hidden_size, device=device)
        self.length = torch.zeros(seats, dtype=torch.int64, device=device)
        self.free = list(range(seats))[::-1]

    def clear(self, row):
        self.values[:, row] = 0

    def give(self, rows, acting):
        self.rows, self.acting = rows, acting
        return self.values[:, rows]

    def keep(self, after):
        self.values[:, self.rows[: self.acting]] = after[:, : self.acting]


class Together(Memory):
    """One memory for each member of an ensemble, and what the ensemble itself remembers of a seat."""

    def __init__(self, policy, seats, device):
        self.members = [remember(m.policy, seats, m.device) for m in policy.members]
        self.trackers = [ensemble._StallTrackerState() for _ in range(seats)]
        self.length = torch.zeros(seats, dtype=torch.int64, device=device)
        self.free = list(range(seats))[::-1]

    def clear(self, row):
        self.trackers[row] = ensemble._StallTrackerState()
        for m in self.members:
            m.clear(row)

    def give(self, rows, acting):
        some = [self.trackers[r] for r in rows.tolist()]
        # What only fills up the batch may not change what a seat remembers.
        some[acting:] = copy.deepcopy(some[acting:])
        return ensemble._EnsembleHiddenState([m.give(rows, acting) for m in self.members], some)

    def keep(self, after):
        for m, x in zip(self.members, after.member_hidden, strict=True):
            m.keep(x)


class Game:
    """One battle from one seat. The two seats of a match may share a model."""

    def __init__(self, model, memory, row, luck, q):
        gen = q["gen"]
        self.model, self.row, self.luck = model, row, luck
        # It remembers which opponents this seat has seen and whether one slept, so the other seat needs its own.
        self.see, self.reward = copy.deepcopy((model.observation_space, model.reward_function))
        self.see.reset()
        self.old = model.battle_backend == "poke-env"
        self.battle = (PokeEnvBattle if self.old else MetamonBackendBattle)(
            battle_tag=f"battle-gen{gen}ou-1",
            username=q["me"],
            logger=logging.getLogger("battle"),
            save_replays=False,
            gen=gen,
        )
        memory.clear(row)
        self.size, self.step, self.before, self.last = q["foes"], 0, None, 0
        self.unread = []
        # Both seats of a caller draw from one stream, begun again by whichever seat starts last.
        luck.manual_seed(q["seed"])

    def look(self, q):
        """Read what is new, and give what the network sees."""
        for line in q["lines"]:
            parts = line.split("|")
            # Metamon rejects teams that are not six. The size has no other use in its reader.
            # "bigerror" warns that a battle has gone on for long. poke-env stops at it.
            if len(parts) > 1 and parts[1] and parts[1] not in ("teamsize", "bigerror"):
                try:
                    self.battle.parse_message(parts)
                except ForwardException as error:
                    self.unread.append(f"{line}: {error}")
                if parts[1] == "turn" and not self.old:
                    self.battle._mm_battle.turnlist = self.battle._mm_battle.turnlist[-2:]
        self.battle.parse_request(q["request"])
        state = UniversalState.from_Battle(self.battle)
        # Metamon always counts from six. Our battles are smaller and the size is public.
        state.opponents_remaining -= 6 - self.size
        legal = UniversalAction.definitely_valid_actions(state, self.battle)
        actions = self.model.action_space.gym_space.n
        banned = torch.ones(actions, dtype=torch.bool)
        for a in legal:
            banned[a.action_idx] = False
        rl2 = torch.zeros(1 + actions)
        if self.before is not None:
            rl2[0] = float(self.reward(self.before, state))
            rl2[1 + self.last] = 1.0
        obs = {k: torch.as_tensor(v) for k, v in self.see(state).items()}
        self.before, self.legal = state, len(legal)
        return obs | {"illegal_actions": banned}, rl2

    def draw(self, chances, sample):
        """Amago's own way to draw: once for each of its discounts, and the last one counts."""
        if sample:
            return int(torch.multinomial(chances, 1, True, generator=self.luck)[-1, 0])
        return int(chances[-1].argmax())

    def act(self, action):
        self.last, self.step = action, self.step + 1
        order = UniversalAction(action).to_BattleOrder(self.battle)
        return {
            "choice": order.message.removeprefix("/choose ") if order else "",
            "legal": self.legal,
            "unread": self.unread,
        }


def decide(policy, memory, asked):
    """The replies to some pairs of a game and its request, which the network reads in one go.

    A battle that cannot be read gets the reason as its reply, and the others go on.
    """
    seen, wrong = [], {}
    for i, (game, q) in enumerate(asked):
        try:
            seen.append(game.look(q))
        except Exception:
            wrong[i] = {"error": "Not read: " + traceback.format_exc()[-1500:]}
    asked = [x for i, x in enumerate(asked) if i not in wrong]
    replies = iter(choose(policy, memory, asked, seen) if asked else [])
    return [wrong.get(i) or next(replies) for i in range(len(asked) + len(wrong))]


def choose(policy, memory, asked, seen):
    device = memory.length.device
    # What fills up the batch is the first seat once more. It writes the same there, and nobody reads its chances.
    fill = [0] * (rounded(len(asked), 8, device) - len(asked))
    some = [*range(len(asked)), *fill]
    rows = torch.tensor([asked[i][0].row for i in some], device=device)
    obs = {k: torch.stack([seen[i][0][k] for i in some])[:, None].to(device) for k in seen[0][0]}
    asks = dict(
        obs=obs,
        rl2s=torch.stack([seen[i][1] for i in some])[:, None].to(device),
        time_idxs=torch.tensor([[[asked[i][0].step]] for i in some], device=device),
        hidden_state=memory.give(rows, len(asked)),
    )
    chances: Any = None
    picks: Any = None
    with torch.no_grad():
        if isinstance(memory, Together):
            # Its authors never let an ensemble draw.
            picks, after = policy.get_actions(**asks, sample=False)
        else:
            state, after = policy.get_state_embedding(**asks)
            straight = {k: obs[k] for k in policy.pass_obs_keys_to_actor}
            chances = policy.actor(state, straight_from_obs=straight).probs[:, 0].cpu()
        memory.keep(after)
    replies = []
    for i, (game, q) in enumerate(asked):
        pick = game.draw(chances[i], q["sample"]) if picks is None else int(picks[i, 0, 0])
        reply = game.act(pick)
        if q.get("show"):
            reply["obs"] = {k: v[None, None].cpu().tolist() for k, v in seen[i][0].items()}
            reply["chances"] = chances[i, -1].tolist() if picks is None else None
        replies.append(reply)
    return replies


class Caller:
    """One worker and the battle it plays. It waits for each reply, so it has one request at a time."""

    def __init__(self, source, sink):
        self.source, self.sink, self.text = source, sink, b""
        self.luck, self.rows, self.games = torch.Generator(), {}, {}

    def read(self):
        """The next request, None while it is not complete, or False when the caller has gone."""
        some = os.read(self.source, 1 << 20)
        if not some:
            return False
        self.text += some
        if not self.text.endswith(b"\n"):
            return None
        q, self.text = json.loads(self.text), b""
        return q

    def write(self, reply):
        text = (json.dumps(reply) + "\n").encode()
        while text:
            text = text[os.write(self.sink, text) :]

    def leave(self, memory):
        memory.free += self.rows.values()
        os.close(self.source)
        os.close(self.sink)


def main():
    model = pretrained.get_pretrained_model(os.environ.get("METAMON_MODEL", "Kakuna"))
    epoch = os.environ.get("METAMON_EPOCH")
    agent = model.initialize_agent(int(epoch) if epoch else None)
    policy = agent.policy.eval()
    one = policy.members[0].policy if hasattr(policy, "members") else policy
    memory = remember(policy, 2 if pipes else SEATS, next(one.parameters()).device)
    callers, door, end = {}, None, None
    if pipes:
        callers[pipes[0]] = Caller(*pipes)
    else:
        # Open for both, so that the door does not close when the first caller has knocked.
        door, end = os.open(Path(places[0], "door"), os.O_RDWR), sys.stdin.fileno()
    while callers or door is not None:
        ready = select.select([*callers, *(x for x in (door, end) if x is not None)], [], [])[0]
        if end in ready:
            return
        if door is not None and door in ready:
            for name in os.read(door, 1 << 16).decode().split():
                source = os.open(Path(places[0], f"{name}.to"), os.O_RDONLY)
                callers[source] = Caller(
                    source, os.open(Path(places[0], f"{name}.from"), os.O_WRONLY)
                )
        asked = []
        for file in ready:
            if file not in callers:
                continue
            c = callers[file]
            q = c.read()
            if q is False:
                c.leave(memory)
                del callers[file]
            elif q is not None:
                seat = q["seat"]
                if q["start"]:
                    if seat not in c.rows:
                        c.rows[seat] = memory.take()
                    c.games[seat] = Game(model, memory, c.rows[seat], c.luck, q["start"])
                asked.append((c, c.games[seat], q))
        if asked:
            for (c, _, _), reply in zip(
                asked, decide(policy, memory, [x[1:] for x in asked]), strict=True
            ):
                c.write(reply)


if __name__ == "__main__":
    main()
