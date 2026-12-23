"""Search ordered teams and programs. Only the first panel trains the model."""

import random
from collections import Counter, defaultdict

from pokemon.p18_model import Model
from pokemon.program_search import breed, gene


def names(entry):
    return tuple(m["species"] for m in entry[0])


def canonical(program):
    # Each condition and selector is deterministic and side-effect free.
    return tuple(dict.fromkeys(program))


def diverse(order, entries, limit):
    kept = []
    seen = set()
    for i in order:
        k = frozenset(names(entries[i]))
        if k not in seen:
            seen.add(k)
            kept.append(i)
            if len(kept) == limit:
                break
    return kept


class Search:
    def __init__(self, box, seed, arm, *, observer=None):
        self.observer = observer
        self.box = box
        self.rng = random.Random(f"P18-search-{seed}-{arm}")
        self.arm = arm
        self.archive = {}
        self.builds = {}
        self.members = defaultdict(lambda: [0, 0])
        self.players = defaultdict(lambda: [0, 0])
        self.encounters = []
        self.retained = []
        self.model = Model()
        self.seen = set()
        self.exposure = Counter()
        self.history = []
        self.rejected = Counter()
        self.accepted = Counter()
        self.previous = []
        self.best = None

    def key(self, entry):
        return tuple(map(self.box.key, entry[0])), canonical(entry[1])

    def niche(self, entry):
        base = [self.box.info[n]["base"] for n in names(entry)]
        return (
            sum(b["spe"] >= 90 for b in base),
            sum(b["atk"] > b["spa"] for b in base),
            sum(b["hp"] + b["def"] + b["spd"] >= 265 for b in base),
            any(m["_prep"].get("attempts", 1) > 1 for m in entry[0]),
        )

    def fresh(self, rng, founder):
        group = [self.box.draw(rng, n) for n in rng.sample(self.box.names, 3)]
        if not founder:
            for _ in range(rng.randrange(4)):
                i = rng.randrange(3)
                group[i] = self.box.mutate(group[i], rng)
        return group, canonical(gene(rng) for _ in range(rng.randrange(4)))

    def collect(self, total, existing, make):
        seen = set(map(self.key, existing))
        valid = []
        for _ in range(40):
            batch = []
            for _ in range(total - len(valid)):
                child, op = make()
                k = self.key(child)
                if k in seen:
                    self.rejected["duplicate"] += 1
                    continue
                seen.add(k)
                batch.append((child, op))
            if batch:
                mask = self.box.valid([e[0] for e, _ in batch])
                for (e, op), ok in zip(batch, mask, strict=True):
                    if ok:
                        valid.append((e, op))
                    else:
                        self.rejected["illegal"] += 1
            if len(valid) == total:
                return valid
        raise RuntimeError("Proposal pool exhausted")

    def initial(self, seed):
        rng = random.Random(f"P18-founder-{seed}")
        return [e for e, _ in self.collect(64, [], lambda: (self.fresh(rng, True), "founder"))]

    def tournament(self, stats):
        def value(k):
            wins, n = stats[k]
            return (wins + 4) / (n + 8)

        return max(self.rng.choices(list(stats), k=5), key=value)

    def propose(self):
        rng = self.rng
        rich = self.arm == "structured"
        if self.arm == "random" or rng.random() < 0.12:
            child = self.fresh(rng, False)
            if self.observer:
                self.observer(child, "new", None, None, None)
            return child, "new"
        parent = rng.choice(self.retained)
        if rich and rng.random() < 0.45:
            parent = rng.choice(list(self.archive.values()))[1]
        donor = rng.choice(self.retained)
        team, program = list(parent[0]), parent[1]
        slot = rng.randrange(3)
        op = rng.choice(
            ["build", "build", "replace", "cross", "order", "program"]
            + (["cooperate", "linked", "transfer", "reuse"] if rich else [])
        )
        edit = {}
        if op == "replace":
            team[slot] = self.box.draw(rng)
        elif op == "build":
            m = team[slot]
            team[slot] = self.box.mutate(m, rng, self.box.draw(rng, m["species"]))
        elif op == "order":
            j = rng.choice([i for i in range(3) if i != slot])
            team[slot], team[j] = team[j], team[slot]
        elif op == "cross":
            team[slot] = rng.choice(donor[0])
        elif op == "linked":
            # Keep the best predicted pair intact while changing its complement.
            other = 3 - sum(self.model.links(team))
            team[other] = rng.choice(donor[0])
        elif op == "transfer":
            team[slot] = self.builds[self.tournament(self.members)]
        elif op == "cooperate":
            team = [self.builds[self.tournament(self.members)] for _ in range(3)]
            program = self.tournament(self.players)
        elif op == "reuse":
            program = self.tournament(self.players)
        else:
            program = breed([program, donor[1]], rng, trace=edit)
        child = (team, canonical(program))
        if self.observer:
            self.observer(
                child,
                op,
                None if op == "cooperate" else parent,
                donor if op in ("program", "linked", "cross") else None,
                edit,
            )
        return child, op

    def next(self):
        rich = self.arm == "structured"
        proposals = self.collect(
            128 if rich else 64 - len(self.retained), self.retained, self.propose
        )
        if rich:
            self.rng.shuffle(proposals)
            scores = self.model.score([e for e, _ in proposals], self.previous)

            def novelty(i):
                entry = proposals[i][0]
                return (
                    int(self.niche(entry) not in self.archive)
                    + sum(1 / (1 + self.exposure[n]) ** 0.5 for n in names(entry)) / 3
                )

            # A small uncertainty bonus competes with predicted strength. Reserve
            # separate slots for structural novelty and uniform exploration.
            ranked = sorted(
                range(len(scores)), key=lambda i: scores[i][0] + 0.04 * scores[i][1], reverse=True
            )
            chosen = ranked[:20] + sorted(ranked[20:], key=novelty, reverse=True)[:8]
            chosen += self.rng.sample([i for i in ranked if i not in chosen], 4)
            proposals = [proposals[i] for i in chosen]
        self.accepted.update(op for _, op in proposals)
        return self.retained + [e for e, _ in proposals]

    def update(self, entries, order, scores, first, panel):
        self.previous = [e["rival"] for e in panel]
        for i, entry in enumerate(entries):
            team, program = entry
            self.exposure.update(names(entry))
            self.seen.add(names(entry))
            self.encounters.extend(
                (team, program, r, w) for r, w in zip(self.previous, first[i], strict=True)
            )
            for m in team:
                k = self.box.key(m)
                self.builds[k] = m
                self.members[k][0] += sum(first[i])
                self.members[k][1] += len(first[i])
            self.players[program][0] += sum(first[i])
            self.players[program][1] += len(first[i])
        for rank, i in enumerate(order):
            cell = self.niche(entries[i])
            # Higher elimination stage always dominates earlier exits.
            fitness = (3 if rank < 8 else 2 if rank < 16 else 1 if rank < 32 else 0, scores[i])
            if cell not in self.archive or fitness > self.archive[cell][0]:
                self.archive[cell] = (fitness, entries[i])
        chosen = order[:32]
        if self.arm == "structured":
            chosen = order[:16]
            seen = {frozenset(names(entries[i])) for i in chosen}
            distinct = [
                i
                for i in diverse(order[16:], entries, len(order))
                if frozenset(names(entries[i])) not in seen
            ]
            chosen += distinct[:16]
            chosen += [i for i in order if i not in chosen][: 32 - len(chosen)]
            self.model.fit(self.encounters)
        self.retained = [] if self.arm == "random" else [entries[i] for i in chosen]
        gen = len(self.history) + 1
        top = order[0]
        if self.best is None or scores[top] > self.best["score"]:
            self.best = dict(
                team=entries[top][0], program=entries[top][1], score=scores[top], generation=gen
            )
        self.history.append(
            dict(
                gen=gen,
                score=scores[top],
                trios=len(diverse(order, entries, 64)),
                retained=len(diverse(chosen, entries, 32)) if self.retained else 0,
                coverage=len(self.seen),
                species=len(self.exposure),
                cells=len(self.archive),
                builds=len(self.builds),
                programs=len(self.players),
            )
        )
