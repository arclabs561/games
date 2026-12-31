"""A trained network from outside that leads teams in sparring, and is nobody's parent.

Teams that evolve come to fit the players that lead them. Those of a run are of one family and weaker than a trained network, and teams that won 61 to 67% with them won
39% with Kakuna. So a strong player leads a part of the battles. Whoever judges the teams in the end must be another one.

It plays many battles in step, as a network that decides for 128 battles at once needs little more time than for one.
"""  # fmt: skip

import json
import os
import subprocess
import threading
import weakref
from hashlib import sha256
from pathlib import Path

from pokemon.evolve import battles

# So many battles are played in step. With 128, whole battles took 0.08 seconds each on a busy laptop, and one at a time 0.35.
CROWD = 128
# Seconds for such a group. A network that cannot start is waited for without end otherwise. On a very busy laptop 196 battles took 70.
PATIENCE = 1200


def stop(process: subprocess.Popen) -> None:
    process.kill()
    process.wait()


class Coach:
    """`net` is a file saved by `pokemon.ou.train`, and `home` the folder of the code that reads it, with `player.js`."""

    def __init__(self, net: Path, home: Path):
        self.net, self.home = net.resolve(strict=True), home.resolve(strict=True)
        # What the record says of it, as the file could be replaced.
        self.name = f"{net.stem}-{sha256(self.net.read_bytes()).hexdigest()[:12]}"
        command = ["node", str(battles.HERE / "crowd.js"), str(battles.DEPS / "showdown/dist/sim"), str(self.home)]  # fmt: skip
        # Python looks for modules where it starts first, and would find the package of this code there instead of that of the network.
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=self.home.parent.parent, env=os.environ | {"OU_NET": str(self.net)})  # fmt: skip
        # Python keeps a forgotten process. The network stops when this one does.
        weakref.finalize(self, stop, self.process)

    def play(self, rules: str, games: list[dict], turns: int, keep: int = 0) -> tuple[list, list]:
        """Both sides of each battle, given as {team, rival, seed, luck}, but for a side where its `players` names a program. What each came to, as `worker.js` tells it, and the logs of the first `keep`."""
        assert self.process.stdin and self.process.stdout
        done, logs = [], []
        for k in range(0, len(games), CROWD):
            some = games[k : k + CROWD]
            ask = dict(rules=rules, turns=turns, games=some, keep=max(0, min(len(some), keep - k)))
            self.process.stdin.write(json.dumps(ask) + "\n")
            self.process.stdin.flush()
            timer = threading.Timer(PATIENCE, self.process.kill)
            timer.start()
            line = self.process.stdout.readline()
            timer.cancel()
            reply = json.loads(line) if line else {"error": f"it stopped, or gave no answer in {PATIENCE} seconds"}  # fmt: skip
            if "error" in reply:
                raise RuntimeError(f"The coach {self.name}: {reply['error']}")
            done += reply["ok"]
            logs += reply["logs"]
        return done, logs
