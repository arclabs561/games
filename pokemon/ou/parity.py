"""Does a battle in Showdown give the network the same numbers as the engine gave it in training?

PYTHONPATH=. TORCH_PYTHON -m pokemon.ou.parity TEAMS.json BATTLES NET.pt [SHOWDOWN_DIR]

The engine plays BATTLES with choices drawn at random from the legal ones. parity.js plays each one
again in Showdown, from the same teams, seed and choices, and player.js observes it from each seat's
own lines. Every number at every choice is compared bit for bit. SHOWDOWN_DIR must be the version
the engine copies (gen3ai's own, the default), or the dice differ.
"""

import base64
import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from pokemon.ou import engine

HERE = Path(__file__).parent


def record(teams: list[str], battles: int, seed: int = 20261230) -> list[dict]:
    """Battles as the engine played them: its command script, and each seat's rows and choices."""
    e = engine.Engine(1, 1, teams)
    e.lib.rust_env_finished_json.restype = ctypes.c_char_p
    e.lib.rust_env_finished_json.argtypes = [ctypes.c_void_p]
    rng = np.random.default_rng(seed)

    def stage() -> None:
        e.stage(0, rng.choice(len(teams), 2, replace=False), rng.integers(65536, size=4))

    stage()
    e.reset()
    out: list[dict] = []
    seats: list[list[dict]] = [[], []]
    while len(out) < battles:
        stage()
        actions = np.full((1, 2), -1, np.int32)
        for s in range(2):
            if e.need[0, s]:
                actions[0, s] = rng.choice(np.flatnonzero(e.mask[0, s]))
                row = base64.b64encode(e.obs[0, s].tobytes()).decode()
                mask = e.mask[0, s].tolist()
                seats[s].append(dict(row=row, mask=mask, action=int(actions[0, s])))
        if e.step(actions)[0][0]:
            (end,) = json.loads(e.lib.rust_env_finished_json(e.handle))
            out.append(dict(script=end["script"], turn=end["end_turn"], seats=seats))
            seats = [[], []]
    e.close()
    return out


def compare(teams: list[str], battles: int, net: str, showdown: str | None = None) -> dict:
    showdown = showdown or str(engine.root() / "deps/pokemon-showdown")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "battles.jsonl")
        path.write_text("".join(json.dumps(b) + "\n" for b in record(teams, battles)))
        run = subprocess.run(
            ["node", str(HERE / "parity.js"), showdown, str(path)],
            env={"OU_PYTHON": sys.executable} | os.environ | {"OU_NET": net},
            capture_output=True,
            text=True,
            check=True,
        )
    return json.loads(run.stdout)


if __name__ == "__main__":
    teams = json.loads(Path(sys.argv[1]).read_text())
    everyone = teams["train"] + teams["test"]
    out = compare(everyone, int(sys.argv[2]), sys.argv[3], *sys.argv[4:5])
    print(json.dumps(out, indent=1))
    sys.exit(out["same"] != out["decisions"] or bool(out["errors"]) or out["outcomes"] > 0)
