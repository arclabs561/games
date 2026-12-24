"""Line-delimited JSON for the TypeScript environment. The engine owns the deal."""

import json
import sys
from dataclasses import asdict

from .agent import Policy
from .game import Game
from .plans import plans
from .sim import policy
from .strategy import forecast_play


class Session:
    def __init__(self, seed: int, advanced: bool, tactics: bool, limit: int, budget: int):
        self.g = Game(seed, advanced=advanced, tactics=tactics)
        self.limit = limit
        self.budget = budget
        self.policies: dict[tuple[int, str], Policy] = {}

    def state(self):
        g = self.g
        flags = [f.owner for f in g.flags]
        if g.winner is not None or g.stalled or g.turn > self.limit:
            reason = "win" if g.winner is not None else "stall" if g.stalled else "limit"
            return dict(
                done=True,
                winner=g.winner,
                reason=reason,
                flags=flags,
                turns=min(self.limit, g.turn),
            )
        return dict(done=False, view=g.view(), moves=g.legal())

    def request(self, op: str, index: int = -1, name: str = ""):
        g = self.g
        moves = g.legal()
        if g.turn > self.limit or not moves:
            raise ValueError("Match complete")
        if op == "policy":
            key = (g.player, name)
            if key not in self.policies:
                weights = ()
                if name == "learned":
                    from pathlib import Path

                    data = json.loads(
                        (Path(__file__).with_name("results") / "benchmark.json").read_text()
                    )
                    weights = tuple(data["learned"]["runs"][0]["weights"])
                self.policies[key] = policy(name, 90000 + g.player, self.budget, weights)
            return moves.index(self.policies[key](g.view(), moves))
        if op in ("plans", "replies") and g.phase == "play":
            return plans(g.view(), moves, replies=op == "replies")
        if op == "preview" and g.phase == "play":
            v = g.view()
            root = Game.public_position(v)
            # No access to a draw pile or an opponent hand, even for Scout.
            return [asdict(forecast_play(root, m)[1]) for m in moves]
        if op != "step" or type(index) is not int or not 0 <= index < len(moves):
            raise ValueError("Invalid operation or action index")
        g.step(moves[index])
        return self.state()


def serve():
    session = None
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if req.get("op") == "reset":
                session = Session(**req["options"])
                value = session.state()
            elif session is None:
                raise ValueError("Reset first")
            else:
                value = session.request(**req)
            print(json.dumps({"value": value}, default=vars), flush=True)
        except (KeyError, ValueError, TypeError) as exc:
            print(json.dumps({"error": str(exc)}), flush=True)


if __name__ == "__main__":
    serve()
