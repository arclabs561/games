"""A saved network as a player in Pokemon Showdown battles, one at a time or many at once.

Usage: python -m pokemon.ou.serve NET.pt FROM TO

`Player.choose` takes any number of waiting decisions and asks the network once for all of them. As a
program it reads lines of JSON from the pipe FROM and answers each on TO: one decision for one reply,
or a list of decisions for a list of replies in the same order. player.js asks one at a time.

A decision is a dictionary:
  seat    "p1" or "p2"
  battle  any name that tells battles in progress apart (default "")
  start   at a side's first decision its {name, team, seed}, else null
  writes  the messages our side was sent since its last decision, each a list of lines, the last
          ending in our request. Nothing else about the battle is known here.
  sample  draw the move from the network's probabilities instead of taking the likeliest
  force   make this choice, an action or a command, whatever the network thinks
  odds    also reply with `odds`, the probability of every command that could be chosen
A reply has `choice`, the command for Showdown, `action`, and `win`, the network's own estimate of its
chance of winning, or else `error`. A side that failed cannot go on. {battle, seat, over: true} frees
what is kept for a side. Beyond KEPT sides, those not heard of for longest are dropped.
"""

import base64
import json
import os
import sys
from typing import Any

import numpy as np

from pokemon.ou import engine
from pokemon.ou.reader import Reader


def legal_actions(mask: np.ndarray, tokens: dict[int, str]) -> np.ndarray:
    """The reader's mask, less any action it has no command for."""
    legal = np.zeros(engine.ACTIONS, np.uint8)
    legal[[i for i in tokens if mask[i]]] = 1
    if not legal.any():
        raise RuntimeError(f"no action to choose: mask {mask.tolist()}, commands {tokens}")
    return legal


KEPT = 512  # each side has a process of its own


class Seat:
    """One side of one battle: the reader following it, and the seed of its random choices."""

    def __init__(self, reader: Reader, seed: int):
        self.reader, self.seed, self.decisions = reader, seed, 0

    def luck(self) -> np.ndarray:
        """Its own numbers for each choice, so no other battle in the batch can change them."""
        self.decisions += 1
        return np.random.default_rng([self.seed, self.decisions]).random(engine.ACTIONS)


class Player:
    def __init__(self, path: str, device: str = "cpu"):
        from pokemon.ou.evaluate import load

        self.net, self.device = load(path, device).eval(), device
        self.seats: dict[tuple[str, str], Seat] = {}
        self.idle: list[Reader] = []

    def choose(self, asks: list[dict]) -> list[dict]:
        from pokemon.ou.net import COLUMNS
        from pokemon.ou.train import answer

        keys = [(q.get("battle", ""), q["seat"]) for q in asks]
        if len(set(keys)) < len(keys):
            raise ValueError("a side can have only one decision in a batch")
        replies: list[dict[str, Any]] = [{} for _ in asks]
        frames: list = [None] * len(asks)

        def each(which, act) -> None:
            for i in which:
                if "error" not in replies[i]:
                    try:
                        act(i)
                    # The caller must see it; a silent default would hide it.
                    except Exception as error:
                        replies[i] = dict(error=f"{type(error).__name__}: {error}")
                        if seat := self.seats.pop(keys[i], None):
                            seat.reader.close()

        def start(i: int) -> None:
            s = asks[i]["start"]
            old = self.seats.pop(keys[i], None)
            reader = old.reader if old else self.idle.pop() if self.idle else Reader()
            self.seats[keys[i]] = Seat(reader, s["seed"])
            reader.open(asks[i]["seat"], s["name"], s["team"])

        def receive(i: int) -> None:
            frames[i] = self.seats[keys[i]].reader.receive() or frames[i]

        def check(i: int) -> None:
            if frames[i] is None:
                raise RuntimeError(f"no decision in: {json.dumps(asks[i]['writes'])[-600:]}")
            replies[i]["legal"] = legal_actions(frames[i].mask, frames[i].commands)

        for i, q in enumerate(asks):
            if q.get("over") and (seat := self.seats.pop(keys[i], None)):
                self.idle.append(seat.reader)
        live = [i for i, q in enumerate(asks) if not q.get("over")]
        # Send to every reader before waiting for any, so that they work at the same time.
        fresh = [i for i in live if asks[i].get("start")]
        each(fresh, start)
        each(fresh, receive)
        for k in range(max((len(asks[i]["writes"]) for i in live), default=0)):
            now = [i for i in live if k < len(asks[i]["writes"])]
            each(now, lambda i, k=k: self.seats[keys[i]].reader.feed(asks[i]["writes"][k]))
            each(now, receive)
        for i in live:
            if keys[i] in self.seats:
                self.seats[keys[i]] = self.seats.pop(keys[i])  # the latest go last
        for key in list(self.seats)[: max(len(self.seats) - max(KEPT, len(live)), 0)]:
            self.seats.pop(key).reader.close()
        each(live, check)
        live = [i for i in live if "error" not in replies[i]]
        if not live:
            return replies

        x = np.stack([frames[i].row[COLUMNS] for i in live]).astype(np.float16)  # as in training
        legal = np.stack([replies[i].pop("legal") for i in live])
        # The likeliest move is the draw with no luck: the same number for every action.
        luck = np.full(legal.shape, 0.5)
        for row, i in enumerate(live):
            own = self.seats[keys[i]].luck()
            if asks[i].get("sample"):
                luck[row] = own
        actions, _, win = answer(self.net, x, legal.copy(), self.device, noise=luck)

        def note(i: int) -> None:
            row = live.index(i)
            action = asks[i].get("force")  # a test replaying another battle's choices
            action = int(actions[row]) if action is None else action
            if isinstance(action, str):
                # Showdown's own record of a battle leaves out the type of Hidden Power.
                same = [
                    a
                    for a, c in frames[i].commands.items()
                    if c == action or (action == "move hiddenpower" and c.startswith(action))
                ]
                # A Pokemon that must recharge or go on has one choice, which that record gives by another name.
                if not same and len(frames[i].commands) == 1:
                    same = list(frames[i].commands)
                if len(same) != 1:
                    raise ValueError(f"cannot force {action!r} among {frames[i].commands}")
                (action,) = same
            choice = frames[i].commands[action]
            self.seats[keys[i]].reader.choose(choice)
            replies[i] = dict(choice=choice, action=action, win=round(float(win[row]), 4))
            if asks[i].get("odds"):
                ways = self.odds(x[row : row + 1], legal[row : row + 1])
                replies[i]["odds"] = {
                    c: round(float(ways[a]), 4)
                    for a, c in frames[i].commands.items()
                    if legal[row, a]
                }
            if asks[i].get("show"):
                replies[i]["row"] = base64.b64encode(frames[i].row.tobytes()).decode()
                replies[i]["mask"] = frames[i].mask.tolist()
                replies[i]["legal"] = legal[row].tolist()

        each(live, note)
        each(live, receive)
        return replies

    def odds(self, x: np.ndarray, legal: np.ndarray) -> np.ndarray:
        """The probability of each action in one decision."""
        from pokemon.ou.net import torch

        with torch.inference_mode():
            rows = torch.from_numpy(x).to(self.device).float()
            logp, _ = self.net(rows, torch.from_numpy(legal).to(self.device))
        return logp[0].float().exp().cpu().numpy()

    def close(self) -> None:
        for reader in self.idle + [s.reader for s in self.seats.values()]:
            reader.close()
        self.idle, self.seats = [], {}


def main() -> None:
    path, source, sink = sys.argv[1:4]
    # Open both pipes before the slow imports, so a failure closes them and the caller sees it.
    requests, replies = open(source), open(sink, "w")
    sys.stdout = sys.stderr

    from pokemon.ou.net import torch

    torch.set_num_threads(int(os.environ.get("OU_THREADS", "2")))
    player = Player(path, os.environ.get("OU_DEVICE", "cpu"))
    for line in requests:
        q = json.loads(line)
        reply = player.choose(q) if isinstance(q, list) else player.choose([q])[0]
        replies.write(json.dumps(reply) + "\n")
        replies.flush()


if __name__ == "__main__":
    main()
