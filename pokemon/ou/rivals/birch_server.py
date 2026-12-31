"""Magpie, the player of pokemon-labs/birch, as a rival.

python birch_server.py HOME TO FROM cpu   (as outside_player.js starts it, in Birch's own environment)
BIRCH_ARGS are the options of its program for pkmn.ai, birch.arena.main. That program plays one battle from
the lines that Showdown sends and then ends, so it is run once for each battle, with the pipe in place of its input.
"""

import functools
import json
import os
import re
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

source, sink = open(sys.argv[2]), open(sys.argv[3], "w")
sys.stdout = sys.stderr
os.chdir(Path(sys.argv[1], "birch"))
magpie: Any = import_module("birch.arena.main")
# It reads the clock to decide how long to think. A player on Showdown has at most 150 seconds for a turn.
CLOCK = "|inactive|Time left: 150 sec this turn | 150 sec total"
questions = map(json.loads, source)
said: list[str] = []


class LostError(Exception):
    pass


def lines(q: dict):
    """Everything it reads during a battle that starts with q. Leaves the next battle's first question behind."""
    turn = 0
    while True:
        said.clear()
        if q["start"] or q["lines"]:
            turn += 1
            # When a move with recoil hits a Substitute, Showdown also names the Pokemon behind it. Magpie cannot
            # read that and would play the rest of the battle blind.
            yield from (re.sub(r"(\[from\] Recoil)\|\[of\].*", r"\1", x) for x in q["lines"])
        else:
            # Asked again about the same turn, so Showdown refused the choice.
            yield "|error|[Invalid choice]"
        # Showdown's server numbers its requests. With an unchanged number, the refused choices stay ruled out.
        yield "|request|" + json.dumps(q["request"] | {"rqid": turn})
        yield CLOCK
        choice = next(x for x in said if not x.startswith("/"))
        sink.write(json.dumps({"choice": choice}) + "\n")
        sink.flush()
        q = next(questions, {"start": True, "request": None})
        if q["start"]:
            waiting.append(q)
            return


class Lines:
    def get(self, timeout=None):
        try:
            return next(stream)
        except StopIteration:
            raise EOFError from None


def fail(self, where: str, error: Exception):
    # It would play on without looking at the battle.
    raise LostError(f"{where}: {error!r}")


magpie.Lines, magpie.send, magpie.Game.fail = Lines, said.append, fail
magpie.load = functools.cache(magpie.load)
waiting = [q for q in [next(questions, None)] if q]
while waiting and waiting[0]["request"]:
    first = waiting.pop()
    stream = lines(first)
    try:
        magpie.main([*os.environ["BIRCH_ARGS"].split(), "--seed", str(first["start"]["seed"])])
    except LostError as error:
        sink.write(json.dumps({"error": f"Magpie cannot follow this battle: {error}"}) + "\n")
        sink.flush()
        # The rest of this battle is not played, so the next question starts another one.
        waiting = [q for q in [next((x for x in questions if x["start"]), None)] if q]
