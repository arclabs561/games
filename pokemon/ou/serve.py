"""A saved network as a player in Pokemon Showdown battles, asked through pipes by player.js.

Usage: python -m pokemon.ou.serve NET.pt FROM TO

The network reads the engine's own observation. gen3ai builds it from one side's protocol lines with
`live_reader`, the reader its training rows come from, so nothing here computes a number of it. Each
request is one line of JSON: the writes our side was sent, ending in our request, and nothing else.
"""

import base64
import json
import os
import sys
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from pokemon.ou import engine


@cache
def reader_module() -> Any:
    """gen3ai's client for its `live_reader` binary (main/live/reader.py), used as it is."""
    sys.dont_write_bytecode = True  # leave the checkout as it was
    sys.path.append(str(engine.root() / "src"))
    return import_module("main.live.reader")


def binary() -> str:
    default = engine.root() / "src/rust_sim/target/release/live_reader"
    path = Path(os.environ.get("GEN3AI_READER", default))
    if not path.exists():
        raise FileNotFoundError(f"no {path}; see pokemon/ou/README.md")
    return str(path)


def legal_actions(mask: np.ndarray, tokens: dict[int, str]) -> np.ndarray:
    """The reader's mask, less any action it has no command for."""
    legal = np.zeros(engine.ACTIONS, np.uint8)
    legal[[i for i in tokens if mask[i]]] = 1
    if not legal.any():
        raise RuntimeError(f"no action to choose: mask {mask.tolist()}, commands {tokens}")
    return legal


class Seat:
    """One side of one battle: the reader's history of it, and the seed of its random choices."""

    def __init__(self, reader, seat: str, start: dict):
        self.reader, self.seed, self.decisions = reader, start["seed"], 0
        reader.open(seat, start["name"], start["team"])

    def look(self, writes: list[list[str]]):
        """Read what was sent since the last choice. The last write must end at our request."""
        frame = None
        for write in writes:
            frame = self.reader.feed(
                [line for line in write if not reader_module().is_room_line(line)]
            )
        if frame is None:
            raise RuntimeError("the reader saw no decision in: " + json.dumps(writes)[-600:])
        if len(frame.row) != engine.OBS:
            raise RuntimeError(f"the reader writes {len(frame.row)} numbers, not {engine.OBS}")
        return frame


def main() -> None:
    path, source, sink = sys.argv[1:4]
    # Open both pipes before the slow imports, so a failure closes them and the caller sees it.
    requests, replies = open(source), open(sink, "w")
    sys.stdout = sys.stderr

    from pokemon.ou.evaluate import load
    from pokemon.ou.net import COLUMNS, torch
    from pokemon.ou.train import answer

    torch.set_num_threads(int(os.environ.get("OU_THREADS", "2")))
    net = load(path, "cpu").eval()
    reader = reader_module()
    program, readers, seats = [binary()], {}, {}
    for line in requests:
        q = json.loads(line)
        try:
            name = q["seat"]
            if q["start"]:
                readers.setdefault(name, reader.LiveReader(program))
                seats[name] = Seat(readers[name], name, q["start"])
            seat = seats[name]
            frame = seat.look(q["writes"])
            legal = legal_actions(frame.mask, frame.tokens)
            # Seeded per choice, so the other seat's battle cannot change this one's draws.
            torch.manual_seed(seat.seed * 1_000_003 + seat.decisions)
            seat.decisions += 1
            if q.get("force") is None:
                x = frame.row[None, COLUMNS].astype(np.float16)  # as in training
                action = int(answer(net, x, legal[None], "cpu", greedy=not q["sample"])[0][0])
            else:
                action = q["force"]  # a test replaying another battle's choices
            token = frame.tokens[action]
            seat.reader.choose(token)
            reply: dict[str, Any] = dict(choice=token, action=action)
            if q.get("show"):
                reply["row"] = base64.b64encode(frame.row.tobytes()).decode()
                reply["mask"] = frame.mask.tolist()
                reply["legal"] = legal.tolist()
        except Exception as error:  # the caller must see it; a silent default would hide it
            reply = dict(error=f"{type(error).__name__}: {error}")
        replies.write(json.dumps(reply) + "\n")
        replies.flush()


if __name__ == "__main__":
    main()
