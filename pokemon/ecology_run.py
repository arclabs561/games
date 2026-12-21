"""P10 pairing, randomized challengers and controlled sibling comparisons."""

import json
import random
import time
from collections import Counter, deque

from pokemon.mating import Ecology
from pokemon.overnight import ROUNDS, Runner, atomic, dump, features, stamp


def reserve_panel(box, prior):
    # Recreate prior species schedules without opening any held-out outcomes.
    prior_test = list(box.sample(random.Random("P9-test"), 4900))
    box.blocked.update(map(frozenset, prior_test))
    if prior and prior_test != json.loads((prior / "manifest.json").read_text())["test"]:
        raise ValueError("Cannot reconstruct P9 panel")
    used = set()
    for s in range(1, 11):
        for g in range(1, 101):
            used.update(map(frozenset, box.sample(random.Random(f"P9-{s}-{g}"), 233)))
    # P9 smoke fixture used a different test namespace and two selection races.
    box.blocked.difference_update(map(frozenset, prior_test))
    smoke = list(box.sample(random.Random("fixture-test"), 4900))
    box.blocked.update(map(frozenset, smoke))
    for g in (1, 2):
        used.update(map(frozenset, box.sample(random.Random(f"fixture-1-{g}"), 233)))
    box.blocked.difference_update(map(frozenset, smoke))
    box.blocked.update(map(frozenset, prior_test))
    box.blocked.update(map(frozenset, smoke))
    # The first fixture (before the lead amendment) used simple uniform draws.
    if prior:
        from pokemon.overnight_audit import fixture_trios

        used.update(
            fixture_trios(
                [
                    prior.parent / "fixture",
                    prior.parent / "fixture-two",
                    prior.parent / "p10-fixture",
                ]
            )[0]
        )
    training = set(box.blocked)
    box.blocked.update(used)
    test = list(box.sample(random.Random("P10-test"), 4900))
    box.blocked = training
    return test


def order(active, totals, index):
    return sorted(active, key=lambda t: (-totals[t], index[t]))


class Evolution(Runner):
    def race_pair(self, ecology, parents, history, arm, s, gen):
        special = arm == "evolution"
        children = ecology.propose(parents, history, special)
        entrants = parents + children
        ecology.rng.shuffle(entrants)
        index = {t: i for i, t in enumerate(entrants)}
        if len(set(map(ecology.key, entrants))) != 64:
            raise ValueError("Repeated compiled entrant")
        rng = random.Random(f"{self.prefix}-{s}-{gen}")
        opponents = list(self.box.sample(rng, sum(ROUNDS)))
        totals = dict.fromkeys(entrants, 0)
        active = entrants[:]
        dropped = []
        first = {}
        spent = 0
        for i, n in enumerate(ROUNDS):
            self.state.update(phase=arm, seed=s, generation=gen, round=i + 1)
            rows = self.play(active, opponents[spent : spent + n], f"{s}-{gen}-{i}")
            spent += n
            for t, row in zip(active, rows, strict=True):
                totals[t] += sum(row)
                if not i:
                    first[t] = row
                    history.append((features(t), sum(row)))
            active = order(active, totals, index)
            if i == 3 and special:
                self.state["history"].append(
                    dict(seed=s, generation=gen, wins=totals[active[0]], games=spent)
                )
            self.show(active[0], totals[active[0]], spent)
            if i < 3:
                dropped = active[len(active) // 2 :] + dropped
                active = active[: len(active) // 2]
        keep, dead = ecology.retire(active + dropped, first, special)
        if len(keep) != 32 or active[0] != keep[0]:
            raise RuntimeError("Invalid survival")
        siblings = {}
        for child, meta in ecology.births.items():
            if meta["pair"] is not None:
                siblings.setdefault(meta["pair"], {})[meta["op"]] = child
        for row in siblings.values():
            x, y = row["preferred"], row["paired_random"]
            pref = ecology.births[x]["preference"]
            if gen > 1:
                self.siblings[pref].update(
                    pairs=1, preferred=sum(first[x]), alternative=sum(first[y])
                )
        print(
            dump(
                dict(
                    seed=s,
                    generation=gen,
                    arm=arm,
                    champion=keep[0],
                    wins=totals[keep[0]],
                    entrants=entrants,
                    totals=[totals[t] for t in entrants],
                    retired=dead,
                    births=[[t, m, sum(first[t]), t in keep] for t, m in ecology.births.items()],
                    traits=[
                        [t, v.preference, v.rate, ecology.age[t]] for t, v in ecology.traits.items()
                    ],
                    rewards=ecology.rewards,
                )
            ),
            file=self.journal,
            flush=True,
        )
        self.log.flush()
        return keep

    def train(self, seeds, gens):
        self.siblings = {k: Counter() for k in ("near", "far", "predict", "cover", "random")}
        for s in range(1, seeds + 1):
            rng = random.Random(f"{self.prefix}-initial-{s}")
            parents = []
            keys = set()
            helper = Ecology(self.box, parents, rng)
            while len(parents) < 32:
                candidate = self.box.draw(rng, len(parents) < 16)
                key = helper.key(candidate)
                if key not in keys:
                    parents.append(candidate)
                    keys.add(key)
            arms = ("evolution", "control")
            pops = {
                a: Ecology(self.box, parents, random.Random(f"{self.prefix}-{s}-{a}")) for a in arms
            }
            histories = {a: deque(maxlen=1024) for a in arms}
            banks = dict.fromkeys(arms, parents)
            for gen in range(1, gens + 1):
                for arm in arms:
                    banks[arm] = self.race_pair(pops[arm], banks[arm], histories[arm], arm, s, gen)
                atomic(
                    self.out / "checkpoint.json",
                    dict(seed=s, generation=gen, banks=banks, siblings=self.siblings),
                )
                print(stamp(time.time()), s, gen, self.state["games"], flush=True)
            self.frozen.append([banks[a][0] for a in arms])
            atomic(self.out / "finalists.json", self.frozen)
