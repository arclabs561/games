"""Heritable search choices, distinct from the player and its battle strength."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from pokemon.overnight import features

PREFERENCES = ("random", "near", "far", "cover", "predict")
RATES = (0.1, 0.3, 0.6)


@dataclass(frozen=True)
class Traits:
    preference: str
    rate: float


def inherit(rng, left, right):
    preference = rng.choice((left.preference, right.preference))
    rate = rng.choice((left.rate, right.rate))
    if rng.random() < 0.1:
        preference = rng.choice(PREFERENCES)
    if rng.random() < 0.1:
        rate = rng.choice(RATES)
    return Traits(preference, rate)


def lexicase(teams, profiles, rng):
    if not profiles:
        return rng.choice(teams)
    remaining = list(teams)
    for i in rng.sample(range(15), 15):
        winners = [t for t in remaining if profiles[t][i]]
        if winners:
            remaining = winners
        if len(remaining) == 1:
            break
    return rng.choice(remaining)


def distance(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def complement(a, b):
    return sum(not x and y for x, y in zip(a, b, strict=True))


def transfer(parent, slot, gene):
    """Replace a whole build, rejecting conflicts rather than changing the other two."""
    keep = [p for i, p in enumerate(parent[:3]) if i != slot]
    if any(gene[0] == p[0] or (gene[2] and gene[2] == p[2]) for p in keep):
        return None
    return (*parent[:slot], gene, *parent[slot + 1 :])


def predictor(history):
    if not history:
        return lambda group: [0] * len(group)
    vec = DictVectorizer()
    model = Ridge(alpha=4, solver="lsqr").fit(
        vec.fit_transform([f for f, _ in history]), [v for _, v in history]
    )
    memo = {}

    def predict(group):
        need = list(dict.fromkeys(t for t in group if t not in memo))
        if need:
            memo.update(
                zip(need, model.predict(vec.transform([features(t) for t in need])), strict=True)
            )
        return [memo[t] for t in group]

    return predict


class Ecology:
    def __init__(self, box, parents, rng):
        self.box = box
        self.rng = rng
        self.profile = {}
        self.traits = {p: self.new() for p in parents}
        self.age = dict.fromkeys(parents, 0)
        self.archive = deque(maxlen=48)
        self.member_key = lru_cache(maxsize=30000)(self.signature)
        self.rewards = {k: [1, 2] for k in ("mate", "mutate", "transfer")}

    def signature(self, gene):
        mon, _ = self.box.materialize(gene)
        return (gene[0], gene[2], tuple(mon["moves"]), tuple(mon["evs"].values()))

    def key(self, t):
        return (*map(self.member_key, t[:3]), t[3])

    def new(self):
        return Traits(self.rng.choice(PREFERENCES), self.rng.choice(RATES))

    def propose(self, parents, history, experimental):
        rng = self.rng
        seen = {self.key(p) for p in parents}
        entries = []
        scores = predictor(history)

        def accept(child, op, a=None, b=None, slot=None, pair=None):
            if child is None or self.key(child) in seen:
                return False
            seen.add(self.key(child))
            entries.append((child, dict(op=op, a=a, b=b, slot=slot, pair=pair)))
            return True

        def fill(limit):
            while len(entries) < limit:
                accept(self.box.draw(rng), "immigrant")

        def primary():
            return (
                lexicase(parents, self.profile, rng) if rng.random() < 0.5 else rng.choice(parents)
            )

        def mates(a, slot):
            eligible = {}
            for b in parents:
                if a == b:
                    continue
                for gene in b[:3]:
                    c = transfer(a, slot, gene)
                    if c and self.key(c) not in seen:
                        eligible.setdefault(self.key(c), (c, b))
            opts = list(eligible.values())
            rng.shuffle(opts)
            if len(opts) < 2:
                return []
            mode = self.traits[a].preference
            if mode == "predict":
                vals = scores([x[0] for x in opts])
                return [opts[i] for i in sorted(range(len(opts)), key=lambda i: -vals[i])]
            if self.profile and mode in ("near", "far", "cover"):
                metric = complement if mode == "cover" else distance
                opts.sort(
                    key=lambda x: metric(self.profile[a], self.profile[x[1]]),
                    reverse=mode != "near",
                )
            return opts

        def archive_child():
            a = primary()
            slot = rng.randrange(3)
            donor = rng.choice(self.archive) if self.archive else rng.choice(parents)
            return accept(transfer(a, slot, rng.choice(donor[:3])), "transfer", a, donor, slot)

        if experimental:
            fill(5)
            for _ in range(50):
                if len(entries) == 8:
                    break
                archive_child()
            fill(8)
            for pair in range(4):
                for _ in range(12):
                    a = primary()
                    slot = rng.randrange(3)
                    opts = mates(a, slot)
                    if opts:
                        for op, (child, b) in (
                            ("preferred", opts[0]),
                            ("paired_random", rng.choice(opts[1:])),
                        ):
                            if not accept(child, op, a, b, slot, pair):
                                raise ValueError("Invalid sibling pair")
                        break
                fill(10 + pair * 2)
        attempts = 0
        while len(entries) < 200 and attempts < 3000:
            attempts += 1
            if not experimental:
                log = {}
                child, op = self.box.mutate(parents, rng, log)
                accept(child, op, log["a"], log["b"], log["slot"])
                continue
            weights = [0.1 + v / n for v, n in self.rewards.values()]
            op = rng.choices(list(self.rewards), weights=weights)[0]
            if op == "transfer":
                archive_child()
                continue
            a = primary()
            if op == "mutate":
                log = {}
                child, change = self.box.mutate([a], rng, log)
                if accept(child, op, a, None, log["slot"]):
                    entries[-1][1]["change"] = change
                continue
            slot = rng.randrange(3)
            opts = mates(a, slot)
            if opts:
                child, b = opts[0]
                if rng.random() < self.traits[a].rate:
                    child, change = self.box.mutate([child], rng)
                    op = "mate+mutation"
                if accept(child, op, a, b, slot) and op == "mate+mutation":
                    entries[-1][1]["change"] = change
        fill(200)
        values = scores([t for t, _ in entries])
        offset = 16 if experimental else 0
        order = sorted(range(offset, 200), key=lambda i: -values[i])
        chosen = list(range(offset)) + (
            order[:16] if experimental else order[:27] + rng.sample(order[27:], 5)
        )
        self.births = {}
        for i in chosen:
            child, meta = entries[i]
            a, b = meta["a"], meta["b"]
            if a is None:
                tr = self.new()
            else:
                tr = inherit(rng, self.traits[a], self.traits.get(b, self.traits[a]))
                meta["preference"] = self.traits[a].preference
            self.traits[child] = tr
            self.age[child] = 0
            meta["inherited"] = [tr.preference, tr.rate]
            self.births[child] = meta
        return list(self.births)

    def retire(self, ranked, profile, experimental):
        keep = ranked[:32]
        dead = []
        if experimental:
            old = sorted((p for p in keep[1:] if self.age[p] >= 8), key=lambda p: -self.age[p])[:4]
            dead = old
            keep = [p for p in keep if p not in old] + ranked[32 : 32 + len(old)]
        for t, m in self.births.items():
            op = m["op"].split("+")[0]
            if op in self.rewards:
                self.rewards[op][0] += int(t in keep)
                self.rewards[op][1] += 1
        self.archive.extend(keep[:4])
        self.profile = {p: profile[p] for p in keep}
        self.traits = {p: self.traits[p] for p in keep}
        self.age = {p: self.age[p] + 1 for p in keep}
        return keep, dead
