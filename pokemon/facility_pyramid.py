"""Seven-floor endurance harness with explicit Tower-opponent approximation."""

import copy
import re
from pathlib import Path

from pokemon.emerald_pool import PRET_COMMIT
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import checkout

LIMITATIONS = [
    "One Tower trainer battle per floor is a proxy for encounters during exploration.",
    "Floor geometry, visibility, wild encounters, fleeing and item discovery are omitted.",
    "Only the initial bag is modeled; no later rounds or Brandon battles are simulated.",
    "Item use occurs between battles under a fixed healing policy.",
]


def initial_bag(root):
    root = Path(root)
    checkout(root, "", PRET_COMMIT)
    source = (root / "src/battle_pyramid.c").read_text()
    body = source.split("static void InitPyramidBagItems(u8 lvlMode)\n{", 1)[1].split("\n}", 1)[0]
    items = dict(re.findall(r"AddPyramidBagItem\(ITEM_(\w+), (\d+)\)", body))
    if items != {"HYPER_POTION": "1", "ETHER": "1"}:
        raise ValueError("Unexpected starting Pyramid bag")
    return {k: int(v) for k, v in items.items()}


def recover(party, bag):
    """Spend each initial item only when its benefit is positive."""
    events = []
    living = [(i, m) for i, m in enumerate(party) if m.get("hp", 0) > 0]
    if not living:
        return events
    i, mon = max(living, key=lambda pair: pair[1]["maxhp"] - pair[1]["hp"])
    if bag["HYPER_POTION"] and mon["hp"] * 2 <= mon["maxhp"]:
        amount = min(200, mon["maxhp"] - mon["hp"])
        mon["hp"] += amount
        bag["HYPER_POTION"] -= 1
        events.append(dict(item="HYPER_POTION", member=i, restored=amount))
    for i, mon in living:
        if bag["ETHER"]:
            for slot, pp in enumerate(mon["pp"]):
                maximum = mon["maxpp"][slot]
                if pp == 0 and maximum > 0:
                    amount = min(10, maximum)
                    mon["pp"][slot] += amount
                    bag["ETHER"] -= 1
                    events.append(dict(item="ETHER", member=i, move=slot, restored=amount))
                    return events
    return events


def run(root, team, rng, battle):
    """Use callback-provided state continuously through a seven-floor proxy."""
    if len(team) != 3:
        raise ValueError("Pyramid entry requires three members")
    bag = initial_bag(root)
    party = copy.deepcopy(team)
    for mon in party:
        mon["item"] = ""
    tower = Streak(root)
    events = []
    floors = 0
    for floor in range(1, 8):
        if floor > 1:
            events.extend(dict(floor=floor, kind="item", **e) for e in recover(party, bag))
        trainer, rival = tower.draw(rng)
        result = battle(
            party,
            rival,
            trainer=trainer,
            seed=[rng.getrandbits(16) for _ in range(4)],
            aiSeed=rng.getrandbits(32),
        )
        state = result.get("party")
        if not isinstance(state, list) or len(state) != 3:
            raise ValueError("Pyramid callback must return all three party states")
        for previous, current in zip(party, state, strict=True):
            if current.get("species") != previous["species"]:
                raise ValueError("Pyramid callback reordered the party")
            if any(k not in current for k in ("hp", "maxhp", "status", "pp", "maxpp")):
                raise ValueError("Pyramid callback must return HP, status, PP and maximum PP")
            if not 0 <= current["hp"] <= current["maxhp"] or len(current["pp"]) != len(
                current["maxpp"]
            ):
                raise ValueError("Invalid carried party state")
        party = copy.deepcopy(state)
        won = result["winner"] == "p1" and not result["capped"]
        events.append(
            dict(
                floor=floor,
                kind="battle",
                trainer=trainer,
                won=won,
                turns=result["turn"],
                party=copy.deepcopy(party),
            )
        )
        if not won:
            break
        floors += 1
    return dict(
        facility="pyramid",
        model="endurance-proxy",
        summary=dict(floors=floors, cleared=floors == 7, bag=bag),
        party=party,
        events=events,
        limitations=LIMITATIONS.copy(),
    )
