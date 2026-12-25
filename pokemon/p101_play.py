"""Judge complete Emerald Tower streaks using the P100 battle programs."""

import hashlib
import json
import random
from copy import deepcopy

from pokemon.overnight import HERE
from pokemon.tournament_run import Worker

PLAYERS = ("search", "local:p70", "plan")
TURN_LIMIT = 1000


def player_seed(seed):
    """Use one separate player stream per battle, shared across candidate teams."""
    encoded = json.dumps(seed, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return random.Random("P101-player-" + encoded).getrandbits(32)


class Judge:
    """One sequential simulator with a fixed public prior for unknown opponents.

    The caller verifies dependencies and supplies legal level-50 teams. A prior
    is a separate collection of published sets and must exclude the actual draws.
    Guard may manage process to enforce the surrounding experiment's deadline.
    """

    def __init__(self, deps, prior):
        if not prior:
            raise ValueError("Expected a nonempty public opponent prior")
        self._prior = deepcopy(prior)
        encoded = json.dumps(self._prior, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.prior_sha256 = hashlib.sha256(encoded.encode()).hexdigest()
        self._worker = Worker(deps)
        self.process = self._worker.process
        self._prior_sent = False
        self._closed = False

    def close(self):
        """Release the owned process, including after Guard has terminated it."""
        if not self._closed:
            self._worker.close()
            self._closed = True

    def battle(self, team, spot, player="search"):
        """Play a fresh, fully healed battle on the supplied native trainer draw."""
        if self._closed:
            raise RuntimeError("Judge is closed")
        if player not in PLAYERS:
            raise ValueError("Unknown P101 battle program")
        request = dict(
            job="play",
            rules="gen3",
            turns=TURN_LIMIT,
            player=player,
            choices="entrant",
            rivalPlayer="tower",
            team=[dict(m, plainPP=True) for m in team],
            rival=[dict(m, plainPP=True) for m in spot["rival"]],
            seed=spot["seed"],
            aiSeed=player_seed(spot["seed"]),
            rivalAiSeed=spot["aiSeed"],
            trainer=spot["trainer"],
            poolName="p101-" + self.prior_sha256,
            samples=8,
            audit=True,
            localPlayers={"local:p70": str(HERE / "p100_player.js")},
        )
        first_search = player == "search" and not self._prior_sent
        if first_search:
            request["pool"] = self._prior
        result = self._worker.ask(**request)
        if first_search:
            self._prior_sent = True
        return dict(
            winner=result["winner"],
            turns=result["turns"],
            capped=result["capped"] or result["turns"] > TURN_LIMIT,
            fallbacks=result["fallbacks"],
        )

    def streak(self, team, panel, player="search"):
        """Stop at the first loss, draw or turn cap. Short panels are permitted."""
        records = []
        for spot in panel:
            outcome = self.battle(team, spot, player)
            records.append(outcome)
            if outcome["capped"] or outcome["winner"] != "p1":
                break
        return records
