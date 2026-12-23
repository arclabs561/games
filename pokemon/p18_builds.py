"""Mutable transferable Gen III builds with bounded specimen selection."""

import copy
import json
import subprocess
from pathlib import Path

from pokemon.overnight import GOALS
from pokemon.stat_goals import NATURES, STATS, compile_goals


class Builds:
    def __init__(self, sim: Path, level: int):
        if level not in (60, 100):
            raise ValueError("P18 supports Open Level 60 and 100")
        self.level = level
        data = json.loads((Path(__file__).parent / "results/p16.json").read_bytes())
        self.templates = {}
        for m in data["builds"].values():
            self.templates.setdefault(m["species"], []).append(m)
        self.names = sorted(self.templates)
        self.proc = subprocess.Popen(
            ["node", str(Path(__file__).with_name("p18_validate.js")), str(sim.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.info = self._ask({"names": self.names})
        self.items = sorted({m["item"] for v in self.templates.values() for m in v} | {""})

    def _ask(self, message):
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("P18 validator exited")
        return json.loads(line)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=10)
        if self.proc.stdout:
            self.proc.stdout.close()

    def draw(self, rng, species=None):
        name = species if species is not None else rng.choice(self.names)
        mon = copy.deepcopy(rng.choice(self.templates[name]))
        mon["level"] = self.level
        mon["_prep"] = dict(attempts=1, model="fixed imperfect founder; acquisition hours unknown")
        return mon

    def mutate(self, mon, rng, donor=None):
        child = copy.deepcopy(mon)
        name = child["species"]
        op = rng.choice(("moves", "item", "training", "ability", "nature", "specimen"))
        prep = child.setdefault("_prep", {"attempts": 1})
        prep["mutation"] = op
        if op == "moves":
            moves = {m for t in self.templates[name] for m in t["moves"]}
            moves.update(("Thunderbolt", "Ice Beam", "Flamethrower", "Psychic"))
            if donor and donor["species"] == name:
                moves.update(donor["moves"])
            options = sorted(moves - set(child["moves"]))
            if options:
                child["moves"][rng.randrange(len(child["moves"]))] = rng.choice(options)
                prep["move_source"] = "template or Game Corner candidate; validator required"
        elif op == "item":
            child["item"] = rng.choice(self.items)
        elif op == "ability":
            child["ability"] = rng.choice(self.info[name]["abilities"])
        elif op == "nature":
            child["nature"] = rng.choice(sum(NATURES, []))
            prep["nature_source"] = "target specimen assumption; hours unmodeled"
        elif op == "training":
            goal = rng.randrange(len(GOALS))
            child["evs"], _, missed = compile_goals(
                self.info[name]["base"], child["ivs"], self.level, child["nature"], GOALS[goal]
            )
            prep.update(goal=goal, missed=missed)
        else:
            budget = rng.choice((1, 4, 16, 64))
            target = rng.choice(STATS)
            specimens = [{s: rng.randrange(32) for s in STATS} for _ in range(budget)]
            child["ivs"] = max(specimens, key=lambda x: (x[target], sum(x.values())))
            prep.update(
                attempts=prep.get("attempts", 1) + budget,
                target=target,
                batch=budget,
                model="independent uniform capture IVs; availability and hours unmodeled",
            )
        return child

    def valid(self, teams):
        return self._ask({"teams": teams, "level": self.level})

    @staticmethod
    def key(mon):
        return (
            mon["species"],
            mon["level"],
            mon["nature"],
            mon["ability"],
            mon.get("item", ""),
            tuple(mon["moves"]),
            tuple(mon["ivs"][s] for s in STATS),
            tuple(mon["evs"][s] // 4 for s in STATS),
            mon.get("gender"),
            mon.get("happiness", 255),
            mon.get("shiny", False),
        )
