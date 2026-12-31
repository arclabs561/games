"""What one side of a battle has seen, as the numbers the network reads.

A client for the engine's `live_reader` program, which turns the lines Pokemon Showdown sends one side
into a row of the engine's observation, the legal actions and the command for each. One process follows
one side of one battle at a time. Its commands are described at the top of its source, live_reader.rs.
"""

import base64
import json
import os
import select
import socket
import subprocess
import weakref
from pathlib import Path
from typing import NamedTuple

import numpy as np

from pokemon.ou import engine

# Lines a server adds to a battle room that are not part of the battle. The program refuses a word it
# does not know, so anything missing here stops the battle instead of being skipped.
ROOM = frozenset(
    "init title deinit noinit expire j J join l L leave n N name c c: chat raw html uhtml uhtmlchange"
    " notify tempnotify tempnotifyoff hidelines unlink badge inactive inactiveoff".split()
)


class Frame(NamedTuple):
    row: np.ndarray
    mask: np.ndarray
    commands: dict[int, str]  # what to tell Showdown for each action


def binary() -> str:
    default = engine.root() / "src/rust_sim/target/release/live_reader"
    path = Path(os.environ.get("GEN3AI_READER", default))
    if not path.exists():
        raise FileNotFoundError(f"no {path}; see pokemon/ou/README.md")
    return str(path)


def frame(text: str) -> Frame:
    got = json.loads(text)
    row = np.frombuffer(base64.b64decode(got["frame"]["b64"]), "<f4")
    if got["frame"]["dtype"] != "<f4" or len(row) != engine.OBS:
        raise RuntimeError(f"the reader writes {len(row)} numbers, not {engine.OBS}")
    commands = {int(k): v for k, v in got["tokens"].items()}
    return Frame(row, np.array(got["mask"], np.int8), commands)


PATIENCE = 300  # seconds to wait for a reply. On a busy computer slow is not stuck.


def stop(process: subprocess.Popen) -> None:
    assert process.stdin and process.stdout
    process.kill()
    for pipe in (process.stdin, process.stdout):
        try:
            pipe.close()
        except (BrokenPipeError, ConnectionResetError):  # something unsent was left in it
            pass
    process.wait()


class Reader:
    """Sending and receiving are apart, so that many readers can work at the same time."""

    def __init__(self):
        # A socket and not two pipes. macOS has 16 MB for all the pipes of the computer, and a thousand
        # of them, from a few batched players, left 512 bytes for each new pipe of any program.
        ours, theirs = socket.socketpair()
        with ours, theirs:
            for end in (ours, theirs):
                end.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 17)
            end = theirs.fileno()
            self.process = subprocess.Popen([binary()], stdin=end, stdout=end, text=True)
            # The files hold our end open after this block.
            self.process.stdin = ours.makefile("w", encoding="utf-8")
            self.process.stdout = ours.makefile("r", encoding="utf-8")
        # Python leaves a forgotten process running, so it is stopped however the reader is lost.
        self.close = weakref.finalize(self, stop, self.process)
        assert self.process.stdout
        self.waiting = select.poll()
        self.waiting.register(self.process.stdout, select.POLLIN)

    def send(self, command: str, body: str) -> None:
        assert self.process.stdin
        self.process.stdin.write(f"{command} {body}\n")
        self.process.stdin.flush()

    def receive(self) -> Frame | None:
        """The reply to one command: the decision its lines ended at, if any."""
        assert self.process.stdout
        # A reply is written whole, so once some of it is here the rest is too.
        if not self.waiting.poll(1000 * PATIENCE):
            raise TimeoutError(f"the reader was silent for {PATIENCE} s")
        seen = None
        while line := self.process.stdout.readline():
            kind, _, rest = line.rstrip("\n").partition(" ")
            if kind == "__OBS__":
                seen = frame(rest.partition(" ")[2])  # the side's name comes first
            elif kind in ("__OK__", "__FED__"):
                return seen
            else:
                raise RuntimeError(f"the reader refused: {rest or line}"[:2000])
        raise RuntimeError(f"the reader stopped with code {self.process.wait()}")

    def open(self, side: str, name: str, team: str) -> None:
        self.send("OPEN", json.dumps(dict(side=side, name=name, team=team)))

    def feed(self, lines: list[str]) -> None:
        battle = [x for x in lines if not (x[:1] == "|" and x[1:].partition("|")[0] in ROOM)]
        self.send("FEED", json.dumps(battle))

    def choose(self, command: str) -> None:
        self.send("CHOOSE", command)
