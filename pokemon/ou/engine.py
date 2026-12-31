"""Many Gen 3 OU battles at once, through gen3ai's Rust port of Pokemon Showdown.

https://github.com/JGoodlad/gen3ai (MIT) at COMMIT. `library` names its built shared library.
"""

import ctypes
import json
import os
import weakref
from pathlib import Path
from typing import Any

import numpy as np

COMMIT = "85a86dd45a50d350ffc7994f9ad4c0b3c7b22729"
SCHEMA = "0a6035e172e514b3"  # the engine's own hash of the table below
OBS, ACTIONS = 2845, 11
TURNS = 300

# Name, type and numbers per battle, in the engine's order. "p" marks two per battle, one a seat.
COLUMNS = [
    ("action", "i4", 2),
    ("team", "u4", 2),
    ("seed", "u4", 4),
    ("rival", "u4", 1),
    ("obs", "f4", 2 * OBS),
    ("mask", "u1", 2 * ACTIONS),
    ("need", "u1", 2),
    ("reward", "f4", 1),
    ("done", "u1", 1),
    ("terminated", "u1", 1),
    ("truncated", "u1", 1),
    ("refused", "u1", 1),
    ("episode", "u4", 1),
    ("decision", "u4", 2),
    ("turn", "u4", 1),
    ("route", "u4", 1),
    ("slot", "i4", 1),
    ("counters", "u8", 0),  # 11 for the whole pool
    # Training labels that this project does not ask for. The engine still wants their addresses.
    ("belief_species", "i8", 12),
    ("belief_moves", "i8", 48),
    ("known_moves", "i8", 48),
    ("belief_spread", "f4", 60),
    ("belief_spread_mask", "f4", 12),
    ("belief_nature", "i8", 12),
    ("belief_nature_mask", "f4", 12),
    ("belief_ev", "f4", 60),
    ("belief_ev_mask", "f4", 12),
    ("hp_type_label", "i8", 12),
    ("hp_type_mask", "f4", 12),
    ("item_label", "i8", 12),
    ("item_mask", "f4", 12),
    ("win_margin", "f4", 2),
    ("opp_action_kind", "i8", 2),
    ("opp_action_num", "i8", 2),
    ("opp_switch_slot", "i8", 2),
    ("opp_switch_species", "i8", 2),
]


def root() -> Path:
    """The gen3ai checkout, from GEN3AI_DIR."""
    if not (named := os.environ.get("GEN3AI_DIR")):
        raise FileNotFoundError("set GEN3AI_DIR to the folder that rivals/setup.sh engine filled")
    return Path(named).expanduser()


def library() -> Path:
    """The engine's shared library, from a checkout built with cargo."""
    for end in ("dylib", "so"):
        path = root() / f"src/rust_env/target/release/libpokesim_env.{end}"
        if path.exists():
            return path
    raise FileNotFoundError(f"no built engine under {root()}; see pokemon/ou/README.md")


class Engine:
    """`n` battles, each replaced by a new one when it ends.

    `stage` sets the teams and seed of the battle *after* the one in progress. A battle that
    reaches TURNS is ended by the engine as a forfeit by the first player, whoever is ahead.
    `step` reports that as a draw, 0.5.
    """

    def __init__(self, n: int, threads: int, teams: list[str], bots: tuple[str, ...] = ()):
        self.n = n
        self.lib = ctypes.CDLL(str(library()))
        for name in ("stamp", "schema_id", "last_error"):
            getattr(self.lib, f"rust_env_{name}").restype = ctypes.c_char_p
        self.lib.rust_env_new.restype = ctypes.c_void_p
        self.lib.rust_env_new.argtypes = [ctypes.c_char_p]
        self.lib.rust_env_freeze.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.rust_env_dispatch.argtypes = [ctypes.c_void_p, ctypes.c_uint8, ctypes.c_void_p]
        self.lib.rust_env_free.argtypes = [ctypes.c_void_p]
        schema = self.lib.rust_env_schema_id().decode()
        if schema != SCHEMA:
            raise RuntimeError(f"engine schema {schema}, expected {SCHEMA} (commit {COMMIT})")
        routes: list[dict[str, Any]] = [dict(kind="external")]
        routes += [dict(kind="bot", bot=b, seed=k, streams="episode") for k, b in enumerate(bots)]
        spec = dict(
            n=n,
            threads=threads,
            format_id="gen3ou",
            names=["seat1", "seat2"],
            teams=teams,
            turn_limit=TURNS,
            terminal=dict(
                victory_value=1.0, terminal_indicator=True, draw_penalty=0.0, timeout_turn_cap=250
            ),
            refusal_budget=64,
            bank_dir=None,
            labels=[],
            opponents=routes,
            oracle_reveal="off",
        )
        self.handle = self.lib.rust_env_new(json.dumps(spec).encode())
        if not self.handle:
            raise RuntimeError(self.error())
        # Freed however the engine is lost, and only once.
        self.close = weakref.finalize(self, self.lib.rust_env_free, self.handle)
        self.columns = {
            name: np.zeros((n, size) if size else 11, dtype) for name, dtype, size in COLUMNS
        }
        self.addresses = (ctypes.c_size_t * len(COLUMNS))(
            *(c.ctypes.data for c in self.columns.values())
        )
        c = self.columns
        self.obs = c["obs"].reshape(n, 2, OBS)
        self.mask = c["mask"].reshape(n, 2, ACTIONS)
        self.need = c["need"]

    def error(self) -> str:
        return (self.lib.rust_env_last_error() or b"unknown").decode()

    def stage(self, i, teams, seeds, rival=0) -> None:
        self.columns["team"][i], self.columns["seed"][i] = teams, seeds
        self.columns["rival"][i, 0] = rival

    def call(self, op: bytes) -> None:
        if self.lib.rust_env_dispatch(self.handle, op[0], self.addresses):
            raise RuntimeError(self.error())

    def reset(self) -> None:
        if self.lib.rust_env_freeze(self.handle, self.addresses):
            raise RuntimeError(self.error())
        self.call(b"R")

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Play one action per waiting seat. Returns which battles ended and seat 1's results."""
        self.columns["action"][:] = actions
        self.call(b"S")
        c = self.columns
        done = c["done"][:, 0] == 1
        result = c["reward"][:, 0].copy()
        # No winner: both sides fainted together, the turn limit came, or the engine gave up. The
        # engine pays seat 1 nothing for the first two, as for a loss, but does not mark them
        # terminated.
        drawn = (c["truncated"][:, 0] == 1) & (result == 0)
        result[done & (drawn | (c["refused"][:, 0] == 1) & (c["terminated"][:, 0] == 0))] = 0.5
        return done, result
