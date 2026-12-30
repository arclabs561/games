"""Kakuna (Metamon, Grigsby et al. 2025) as a player for our battles.

Runs in Metamon's own environment, not this project's. It reads one JSON line per
decision from a pipe: the battle's new public lines, our own request, nothing else.

Usage: python kakuna_server.py HOME FROM TO [mps]
HOME holds metamon-kakuna/, cache/ and kakuna-run/.
"""

import copy
import json
import os
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

home, source, sink = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
os.environ.update(
    METAMON_CACHE_DIR=str(home / "cache"),
    WANDB_MODE="disabled",
    HF_HUB_OFFLINE="1",
    TORCHDYNAMO_DISABLE="1",
)
device = sys.argv[4] if len(sys.argv) > 4 else "cpu"
if device == "cpu":
    os.environ["ACCELERATE_USE_CPU"] = "1"
# Open both pipes before the slow imports, so a failure closes them and the caller sees it.
reader, writer = open(source), open(sink, "w")
sys.stdout = sys.stderr

import logging  # noqa: E402

# These belong to Metamon's environment.
torch = import_module("torch")
transformer: Any = import_module("amago.nets.transformer")

torch.set_num_threads(int(os.environ.get("KAKUNA_THREADS", "2")))


def attention(self, qkv, key_cache=None, val_cache=None, cache_seqlens=None):
    """FlashAttention's sliding window in plain PyTorch. The original needs an NVIDIA card."""
    q, k, v = qkv.unbind(2)
    batch, length, _, width = q.shape
    if key_cache is None or val_cache is None or cache_seqlens is None:
        here = torch.arange(length, device=q.device)
        ahead = here[None, None, :] > here[None, :, None]
        behind = here[None, None, :] < here[None, :, None] - self.window_size[0]
        hidden = ahead | (behind if self.window_size[0] >= 0 else torch.zeros_like(ahead))
    else:
        rows = torch.arange(batch, device=q.device)
        key_cache[rows, cache_seqlens], val_cache[rows, cache_seqlens] = (
            k[:, 0].to(key_cache.dtype),
            v[:, 0].to(val_cache.dtype),
        )
        most = int(cache_seqlens.max()) + 1
        k, v = key_cache[:, :most].to(q.dtype), val_cache[:, :most].to(q.dtype)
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
UniversalAction = import_module("metamon.interface").UniversalAction
UniversalState = import_module("metamon.interface").UniversalState
Kakuna = import_module("metamon.rl.pretrained").Kakuna


class Local(Kakuna):
    def get_path_to_checkpoint(self, checkpoint):
        # Three folders below HOME/kakuna-run is where it writes; the file itself is ours.
        return Path(
            home,
            "kakuna-run",
            "a",
            "b",
            "..",
            "..",
            "..",
            "metamon-kakuna",
            f"policy_epoch_{checkpoint}.pt",
        )


class Game:
    """One battle from one seat. The two seats of a match may share a model."""

    def __init__(self, model, policy, device, q):
        gen = q["gen"]
        self.model, self.policy, self.device = model, policy, device
        # It remembers which opponents this seat has seen and whether one slept, so the other seat needs its own.
        self.see, self.reward = copy.deepcopy((model.observation_space, model.reward_function))
        self.battle = MetamonBackendBattle(
            f"battle-gen{gen}ou-1", q["me"], logging.getLogger("battle"), False, gen=gen
        )
        self.memory = policy.traj_encoder.init_hidden_state(1, device)
        self.size, self.step, self.before, self.last = q["foes"], 0, None, 0
        self.unread = []
        self.see.reset()
        torch.manual_seed(q["seed"])

    def act(self, q):
        for line in q["lines"]:
            parts = line.split("|")
            # Metamon rejects teams that are not six. The size has no other use in its reader.
            if len(parts) > 1 and parts[1] and parts[1] != "teamsize":
                try:
                    self.battle.parse_message(parts)
                except ForwardException as error:
                    self.unread.append(f"{line}: {error}")
                if parts[1] == "turn":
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
        obs = {
            k: torch.as_tensor(v)[None, None].to(self.device) for k, v in self.see(state).items()
        }
        obs["illegal_actions"] = banned[None, None].to(self.device)
        with torch.no_grad():
            action, self.memory = self.policy.get_actions(
                obs=obs,
                rl2s=rl2[None, None].to(self.device),
                time_idxs=torch.tensor([[[self.step]]], device=self.device),
                hidden_state=self.memory,
                sample=q["sample"],
            )
        self.before, self.last, self.step = state, int(action), self.step + 1
        order = UniversalAction(self.last).to_BattleOrder(self.battle)
        return {
            "choice": order.message.removeprefix("/choose ") if order else "",
            "legal": len(legal),
            "unread": self.unread,
            **({"obs": {k: v.cpu().tolist() for k, v in obs.items()}} if q.get("show") else {}),
        }


def main():
    model = Local()
    policy = model.initialize_agent().policy.eval()
    device, games = next(policy.parameters()).device, {}
    for line in reader:
        q = json.loads(line)
        if q["start"]:
            games[q["seat"]] = Game(model, policy, device, q["start"])
        writer.write(json.dumps(games[q["seat"]].act(q)) + "\n")
        writer.flush()


if __name__ == "__main__":
    main()
