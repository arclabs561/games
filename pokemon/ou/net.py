"""A small transformer that scores the legal actions and the chance of winning.

One token for the field, one for each of the twelve Pokemon, one for each move on offer and one for
each recent event. A move's score is read from its token and a switch's from that Pokemon's token.
The input is the engine's observation (gen3ai's designs/ARCHITECTURE.md, section 1).

Runs in an environment with PyTorch.
"""

from importlib import import_module
from typing import Any

import numpy as np

from pokemon.ou.sums import sums

# This project's own environment has no PyTorch, so its checks cannot resolve a plain import.
torch: Any = import_module("torch")
nn: Any = import_module("torch.nn")
functional: Any = import_module("torch.nn.functional")

MON, MON_IDS = 122, (0, 7, 10, 11, 12, 13, 113)  # species, item, types, abilities, last move
MOVES, MOVE = 23, 11  # four moves of 11 numbers in each Pokemon's row
CONTEXT, FIELD, HISTORY, EVENTS, FACTS = 1464, 1584, 1621, 1801, 2761
EVENT, KEPT = 30, 16  # numbers in an event, and how many of the last 32 events the network reads
EVENT_MOVES, EVENT_SPECIES = (4, 26), (1, 3, 22)
EVENT_KINDS = (0, 15, 19, 20, 21, 24, 25, 27)  # small codes: event type, status, reasons, stat

# The network skips the pair history and the older events, so they are never stored.
COLUMNS = np.r_[0:HISTORY, FACTS - KEPT * EVENT : 2845]
SIZE = len(COLUMNS)


def cut(rows: np.ndarray) -> np.ndarray:
    """Whole rows of the engine's numbers, cut down to COLUMNS at half precision.

    The same as `rows[:, COLUMNS].astype(np.float16)`. Its two blocks are copied whole, because
    picking 2,185 columns one at a time took most of the time spent preparing a step's rows.
    """
    first, last = rows[:, :HISTORY], rows[:, FACTS - KEPT * EVENT :]
    return np.concatenate([first, last], axis=1, dtype=np.float16, casting="same_kind")


def cut_into(out, rows) -> None:
    """The same as `cut` between two tensors, which PyTorch does on all its threads."""
    out[:, :HISTORY] = rows[:, :HISTORY]
    out[:, HISTORY:] = rows[:, FACTS - KEPT * EVENT :]


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.before, self.between = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ask, self.answer = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x):
        n, tokens, width = x.shape
        parts = self.ask(self.before(x)).view(n, tokens, 3, self.heads, width // self.heads)
        q, k, v = parts.permute(2, 0, 3, 1, 4)
        x = x + self.answer(
            functional.scaled_dot_product_attention(q, k, v)
            .transpose(1, 2)
            .reshape(n, tokens, width)
        )
        return x + self.think(self.between(x))


def enough(shares):
    """Shares of the health that is left, and whether each of them is all of it."""
    return torch.cat([shares.clamp(max=2), (shares >= 1).to(shares.dtype)], -1)


def pace(own, other):
    """How much faster one is, and whether it is at all. Nothing if there is no opponent."""
    ratio = torch.log2(own.clamp(min=1) / other.clamp(min=1)).clamp(-2, 2)
    out = torch.stack([ratio, (own > other).float(), (own < other).float()], -1)
    return out * (other > 0)[..., None]


def by_action(score):
    """The 11 actions' numbers from three for each token: switch to it, use it, or struggle."""
    return torch.cat([score[:, 1:7, 0], score[:, 13:17, 1], score[:, :1, 2]], 1)


def rest(size: int, ids) -> list[int]:
    return [i for i in range(size) if i not in set(ids)]


class Net(nn.Module):
    """With `sums` it is also told what each move would take and who is faster (sums.py), and it
    knows which of a benched Pokemon's moves is running out or has been seen.
    """

    def __init__(self, width: int = 128, heads: int = 4, layers: int = 4, sums: int = 0):
        super().__init__()
        self.sums = sums
        self.species, self.items = nn.Embedding(400, width), nn.Embedding(600, width)
        self.moves, self.abilities = nn.Embedding(400, width), nn.Embedding(100, width)
        self.types = nn.Embedding(20, width)
        self.kinds = nn.Embedding(16 * len(EVENT_KINDS), width)
        for table in (
            self.species,
            self.items,
            self.moves,
            self.abilities,
            self.types,
            self.kinds,
        ):
            nn.init.normal_(table.weight, std=0.1)
        slots = range(4 * MOVE) if sums else (MOVE * k + j for k in range(4) for j in (0, 4))
        ids = [*MON_IDS, *(MOVES + k for k in slots)]
        self.keep("mon_nums", rest(MON, ids))
        self.keep("move_nums", rest(MOVE, (0, 4)))
        self.keep("event_nums", rest(EVENT, (*EVENT_MOVES, *EVENT_SPECIES, *EVENT_KINDS)))
        self.mon = nn.Linear(len(self.mon_nums), width)
        self.known = nn.Linear(width, width)
        self.recent = nn.Linear(width, width)
        self.about = nn.Linear(len(self.move_nums), width)
        self.stage = nn.Linear(60, width)  # boosts and conditions of the Pokemon in play
        # What the opponent has seen of ours: the Pokemon, its four moves, its item, its ability.
        self.keep("shown_nums", [0, 5, 6] if sums else list(range(7)))
        self.shown = nn.Linear(len(self.shown_nums), width)
        self.offer = nn.Linear(1, width)
        self.field = nn.Linear(20 + 5 + 3 + 30 + 8, width)
        self.lock = nn.Linear(width, width)  # the only move a locked opponent may be repeating
        self.event = nn.Linear(len(self.event_nums), width)
        self.who = nn.ModuleList(nn.Linear(width, width) for _ in EVENT_SPECIES)
        self.role = nn.Parameter(torch.randn(4 + KEPT, width) * 0.1)
        roles = [0] + [1] * 6 + [2] * 6 + [3] * 4 + list(range(4, 4 + KEPT))
        self.keep("roles", roles)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.last = nn.LayerNorm(width)
        if sums:
            self.harm = nn.Linear(4, width)  # least and most, and whether each of them is enough
            self.told = nn.Linear(1, width)
            self.each = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU())
            self.risk = nn.Linear(4 + 3, width)
            self.pace = nn.Linear(3, width)
        self.act = nn.Linear(width, 3)  # switch to it, use it, or struggle
        self.value = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.normal_(self.act.weight, std=0.01)  # start near an even choice
        nn.init.zeros_(self.act.bias)

    def keep(self, name: str, values: list[int]) -> None:
        self.register_buffer(name, torch.tensor(values), persistent=False)

    def move(self, rows):
        """Rows of 11 numbers, as in a Pokemon's move slots."""
        ids = rows[..., (0, 4)].long()
        about = self.about(rows.index_select(-1, self.move_nums))
        return self.moves(ids[..., 0]) + self.types(ids[..., 1]) + about

    def read(self, x):
        """What the network makes of rows cut down to COLUMNS: a summary, then a part for each token."""
        n = len(x)
        mon = x[:, : 12 * MON].view(n, 12, MON)
        ids = mon[..., MON_IDS].long()
        slots = mon[..., MOVES : MOVES + 4 * MOVE].reshape(n, 12, 4, MOVE)
        facts = x[:, -84:]
        known = self.move(slots)
        if self.sums:
            with torch.no_grad():
                give, take, speed = sums(x)
            seen = functional.pad(facts[:, :42].view(n, 6, 7)[..., 1:5], (0, 0, 0, 6))
            known = self.each(known + self.harm(enough(give)) + self.told(seen[..., None]))
            known = known * (slots[..., :1] > 0)
        body = (
            self.species(ids[..., 0])
            + self.items(ids[..., 1])
            + self.types(ids[..., 2:4]).sum(2)
            + self.abilities(ids[..., 4:6]).mean(2)
            + self.recent(self.moves(ids[..., 6]))
            + self.known(known.sum(2))
            + self.mon(mon.index_select(-1, self.mon_nums))
        )
        active = mon[..., -1:]
        stage = self.stage(x[:, CONTEXT:FIELD].view(n, 2, 60)).repeat_interleave(6, 1)
        shown = facts[:, :42].view(n, 6, 7).index_select(-1, self.shown_nums)
        shown = functional.pad(self.shown(shown), (0, 0, 0, 6))
        body = body + active * stage + shown
        if self.sums:
            playing = active[..., 0].view(n, 2, 6)
            two = (speed.view(n, 2, 6) * playing).sum(2)
            against = pace(speed, two.flip(1).repeat_interleave(6, 1)) * (speed > 0)[..., None]
            body = body + self.risk(torch.cat([enough(take), against], -1))

        board = x[:, FIELD:HISTORY]
        wanted, legal = board[:, 25:29], board[:, 33:37]
        # The offered moves come in another order than the active Pokemon's own row.
        own, on = slots[:, :6], active[:, :6]
        own = (own * on[..., None]).sum(1)
        same = (wanted[:, :, None] == own[:, None, :, 0]) & (wanted[:, :, None] > 0)
        about = same.to(x.dtype) @ own
        about = torch.cat(
            [wanted[..., None], about[..., 1:4], board[:, 29:33, None], about[..., 5:]], -1
        )
        offer = self.move(about) + self.offer(legal[..., None])
        if self.sums:
            harm = (give[:, :6] * on[..., None]).sum(1)
            offer = offer + self.harm(enough(same.float() @ harm))

        choice = facts[:, 42:46]
        lock = self.lock(self.moves(choice[:, 2].long()))
        numbers = [board[:, :25], choice[:, :2], choice[:, 3:], facts[:, 46:]]
        field = self.field(torch.cat(numbers, -1)) + lock
        if self.sums:
            field = field + self.pace(pace(two[:, 0], two[:, 1]))

        e = x[:, HISTORY : HISTORY + KEPT * EVENT].view(n, KEPT, EVENT)
        shift = torch.arange(len(EVENT_KINDS), device=x.device) * 16
        event = (
            self.kinds(e[..., EVENT_KINDS].long() + shift).sum(2)
            + self.moves(e[..., EVENT_MOVES].long()).sum(2)
            + sum(
                f(self.species(e[..., k].long()))
                for f, k in zip(self.who, EVENT_SPECIES, strict=True)
            )
            + self.event(e.index_select(-1, self.event_nums))
        )
        tokens = torch.cat([field[:, None], body, offer, event], 1) + self.role[self.roles]
        return self.last(self.blocks(tokens))

    def forward(self, x, mask):
        """Log-probabilities of the 11 actions, and the log-odds of winning."""
        out = self.read(x)
        # Training compares small changes in these numbers, so they never come from 16 bits.
        with torch.autocast(x.device.type, enabled=False):
            score, value = self.act(out.float()), self.value(out[:, 0].float()).squeeze(-1)
        logits = by_action(score).masked_fill(mask == 0, -1e9)
        return functional.log_softmax(logits, -1), value


class Coach(nn.Module):
    """The log-odds that a side wins, from what both sides see.

    Only training uses it, to say how good a choice was. The player never sees the other side's row.

    With `each` it gives the log-odds after each of the 11 actions instead, while the other side's
    choice is still open. Weighed by how likely the player is to take them, these give the odds before
    the choice, so what a choice is worth no longer depends on which later ones happened to be drawn
    (VRPO, arXiv 2605.19235).
    """

    def __init__(self, width: int, heads: int, layers: int, sums: int = 0, each: int = 0):
        super().__init__()
        self.net, self.each = Net(width, heads, layers, sums), each
        if each:
            # Each action looks at what the other side has. Both hands come out of the same network
            # with the same roles, so the other side's parts get a mark.
            self.meet, self.last = Block(width, heads), nn.LayerNorm(width)
            self.theirs = nn.Parameter(torch.randn(width) * 0.1)
            self.odds = nn.Linear(width, 3)
        else:
            self.better = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, own, other):
        both = self.net.read(torch.cat([own, other]))
        if self.each:
            a, b = both.chunk(2)
            seen = self.last(self.meet(torch.cat([a, b[:, :17] + self.theirs], 1)))
            with torch.autocast(own.device.type, enabled=False):
                return by_action(self.odds(seen.float()))
        with torch.autocast(own.device.type, enabled=False):
            a, b = both[:, 0].float().chunk(2)
            # Seen from the other side the odds are the opposite, so the two chances add up to one.
            odds = self.better(torch.cat([a, b], 1)) - self.better(torch.cat([b, a], 1))
        return odds[:, 0]


def load(path: str, device) -> Net:
    """A saved network to play with: its averaged weights."""
    saved = torch.load(path, weights_only=True, map_location=device)
    s = saved["settings"]
    net = Net(s["width"], s["heads"], s["layers"], s.get("sums", 0))
    net = net.to(device).requires_grad_(False)
    net.load_state_dict(saved["average"])
    return net
