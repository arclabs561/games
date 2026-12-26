"""P130: players and teams evolve against each other, and every edit is judged on its own.

python -m pokemon.evolve.bank OUT START.json UNTIL [WORKERS]

Each line has one leader and a bank of a few hundred edits to it. An edit is a few pieces of text to replace, so
many edits fit in one program. Every program that plays is the leader with a few random edits from the bank.
Programs in a group meet the same opponents with the same teams and luck, so a regression can tell what each
edit adds, whatever else was in the program. Edits that look good are drawn more often, and harmful ones fade out.
Then the good ones go in together. The result leads the line if it also beats the old leader in new battles.

START.json maps each line's name to {"program": path, "edits": [paths of edited copies]}.
"""

import json
import os
import pickle
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from pokemon.evolve import battles, coevolve, tune
from pokemon.evolve.coevolve import PRICE, Teams, World, evolve_teams, size, trees

BANK, ROUNDS, GROUPS, GROUP, SLOTS, CHECK = 400, 6, 20, 50, 8, 2500
# Generations of teams per cycle. One generation is only 62 contests per game, against 100,000 for the programs.
BREEDS = 80
# In win rate points. Earlier edits lost about 2 on average, and single effects spread by about 3.
MEAN, SPREAD = -2.0, 3.0
# Of 1,000 random edits, those that changed more choices than this almost all did harm.
REACH = 0.1
# Battles per game that supply those choices. With 6, two in five edits seemed to change nothing, among them a useful one.
WATCH = 60
TOKEN = re.compile(r"\s+|\d*\.?\d+|\w+|[^\w\s]")

Span = tuple[int, int, str]


def spans(base: str, child: str) -> list[Span]:
    """What to replace in `base` to get `child`: (from, to, new text)."""
    a, b = TOKEN.findall(base), TOKEN.findall(child)
    head = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    if head is None:
        head = min(len(a), len(b))
    tail = 0
    while tail < min(len(a), len(b)) - head and a[-1 - tail] == b[-1 - tail]:
        tail += 1
    places = np.cumsum([0, *map(len, a)]).tolist()
    ops = SequenceMatcher(None, a[head : len(a) - tail], b[head : len(b) - tail], autojunk=False)
    return [
        (places[head + i], places[head + j], "".join(b[head + k : head + m]))
        for tag, i, j, k, m in ops.get_opcodes()
        if tag != "equal"
    ]


def apply(base: str, edit: list[Span]) -> str:
    out, last = [], 0
    for a, b, new in sorted(edit):
        out += [base[last:a], new]
        last = b
    return "".join(out) + base[last:]


def clash(one: list[Span], other: list[Span]) -> bool:
    """Whether two edits touch the same or neighbouring text."""
    return any(a <= d and c <= b for a, b, _ in one for c, d, _ in other)


def move(edit: list[Span], taken: list[Span]) -> list[Span]:
    """The same edit after `taken` went into the program."""
    return [
        (a + (d := sum(len(new) - (y - x) for x, y, new in taken if y < a)), b + d, s)
        for a, b, s in edit
    ]


def draw(rng, clashes: np.ndarray, p: np.ndarray, count: int) -> np.ndarray:
    """Which edits each program carries. Of two that clash, a random one stays out."""
    x = rng.random((count, len(p))) < p
    for row in x:
        chosen = rng.permutation(np.flatnonzero(row))
        for n, i in enumerate(chosen):
            if clashes[i, chosen[:n][row[chosen[:n]]]].any():
                row[i] = False
    return x


def update(a: np.ndarray, b: np.ndarray, x: np.ndarray, y: np.ndarray, group: np.ndarray) -> None:
    """Add results to a linear model of the edits. Only differences within a group count."""
    x, y = x.astype(float), y.astype(float).copy()
    free = len(y)
    for g in np.unique(group):
        own = group == g
        x[own] -= x[own].mean(0)
        y[own] -= y[own].mean()
        free -= 1
    noise = (y**2).sum() / max(free, 1)
    a += x.T @ x / noise
    b += x.T @ y / noise


def solve(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.linalg.inv(a)
    return v @ b, np.sqrt(np.diag(v))


def shares(m: np.ndarray, s: np.ndarray, each: float) -> np.ndarray:
    """How often to try each edit, so that a program carries about `each`. Promising ones come more often."""
    hope = np.exp(np.clip(m / s, -5, 3))
    return np.minimum(hope / hope.sum() * each, 0.5)


def fight(workers, rows: list[tuple], limit: float = 600) -> np.ndarray:
    """Each program's win rate in percent on each of its slots. A program that breaks a rule gets NaN."""
    asked = [
        dict(
            job="match", rules=slots[0]["rules"], turns=300, player=str(player), against=against,
            games=[
                g for s in slots
                for g in (dict(team=s["x"], rival=s["y"], seed=s["seed"]),
                          dict(team=s["y"], rival=s["x"], seed=s["seed"]))
            ],
        )
        for player, against, slots in rows
    ]  # fmt: skip
    out = []
    for q, r in zip(asked, workers.ask(asked, limit), strict=True):
        if r.get("fault") == 1:
            raise RuntimeError(f"Opponent {q['against']} failed: {r['error']}")
        won = [w for w, *_ in r["ok"]] if "ok" in r else [np.nan] * len(q["games"])
        out.append([50 * (won[i] + won[i + 1]) for i in range(0, len(won), 2)])
    return out


class Arena(World):
    """Leaders and old players, with the slots in which edited programs are compared."""

    def slots(self, rng, teams: dict, weights: np.ndarray, count: int) -> list[dict]:
        """Opponents, teams and luck. Half the teams are today's, half are random."""
        out = []
        for k in range(count):
            t = teams[battles.GAMES[k % len(teams)]]
            pair = t.now[rng.choice(len(t.now), 2, replace=False)] if k % 4 < 2 else t.draw(rng, 2)
            x, y = (t.pool.team(p) for p in pair)
            out.append(
                dict(rules=t.pool.spec["rules"]["simulator"], x=x, y=y,
                     seed=rng.integers(0, 65536, 4).tolist(),
                     rival=int(rng.choice(len(weights), p=weights)))
            )  # fmt: skip
        return out

    def scores(self, players: list[Path], slots: list[dict]) -> np.ndarray:
        """Every player on every slot, one row per player."""
        return self.each([(p, slots) for p in players])

    def each(self, games: list[tuple[Path, list[dict]]]) -> np.ndarray:
        rows, where = [], []
        for n, (p, slots) in enumerate(games):
            kinds: dict = {}
            for k, s in enumerate(slots):
                kinds.setdefault((s["rival"], s["rules"]), []).append(k)
            for (rival, _), ks in kinds.items():
                for i in range(0, len(ks), 20):
                    part = ks[i : i + 20]
                    rows.append((p, self.path(rival), [slots[k] for k in part]))
                    where.append((n, part))
        out = np.full((len(games), max(len(s) for _, s in games)), np.nan)
        for (n, part), won in zip(where, fight(self.workers, rows), strict=True):
            out[n, part] = won
        return out


def rivals(world: World, leaders: dict) -> np.ndarray:
    """Half the contests are against the starting and old players, a quarter against today's leaders and a quarter against past ones."""
    p = np.zeros(len(world.players))
    old = [i for i, x in enumerate(world.players) if x["how"] in ("anchor", "start")]
    now = list(leaders.values())
    past = [i for i in range(len(p)) if i not in old and i not in now] or now
    for some, share in ((old, 0.5), (now, 0.25), (past, 0.25)):
        p[some] += share / len(some)
    return p


def acts(world: World, states: Path, files: list[Path]) -> list:
    """What each program chooses in the same positions, or its error."""
    parts = [files[i : i + 8] for i in range(0, len(files), 8)]
    asked = [dict(job="choices", states=str(states), players=list(map(str, p))) for p in parts]
    return [
        x
        for part, r in zip(parts, world.workers.ask(asked), strict=True)
        for x in r.get("ok", ["stopped"] * len(part))
    ]


def supply(world: World, rng, teams: dict, leader: int, others: list[int], old: list) -> list[dict]:
    """A full bank: edits that were not settled last time, then new ones that run and act differently."""
    base, bank = world.source(leader), list(old)
    states, trial = coevolve.meet(world, rng, teams, leader, WATCH), world.out / "trial"
    trial.mkdir(exist_ok=True)
    seen: set = set()
    waiting, bank = bank, []
    for _ in range(8):
        want = BANK - len(bank)
        if want <= 0:
            break
        # About one in five moves a number. The others change the syntax tree, and may copy a part of another line's leader.
        asks = [
            dict(how="change", mother=base, seed=int(rng.integers(2**31)), times=1,
                 father=world.source(int(rng.choice(others))) if others else base)
            for _ in range(2 * want)
        ]  # fmt: skip
        new = [
            dict(edit=spans(base, x["child"]), did=x["did"], m=MEAN, s=SPREAD)
            for x in trees(asks) if x.get("did")
        ]  # fmt: skip
        places = tune.genes(base)
        for k in rng.integers(0, len(places), want // 2 if places else 0):
            a, b = places[k]
            value = f"{float(base[a:b]) * float(np.exp(rng.normal(0, 0.5))):.4g}"
            did = [dict(edit="number", old=base[a:b], new=value)]
            new.append(dict(edit=[(a, b, value)], did=did, m=-0.5, s=1.5))
        rng.shuffle(new)
        tries, waiting = waiting + new, []
        files = [trial / f"s{k}.js" for k in range(len(tries))]
        for f, x in zip(files, tries, strict=True):
            f.write_text(apply(base, x["edit"]))
        own, *all_acts = acts(world, states, [Path(world.path(leader)), *files])
        assert isinstance(own, list), own
        for x, p in zip(tries, all_acts, strict=True):
            if not isinstance(p, list) or not x["edit"] or str(p) in seen:
                continue
            moved = float(np.mean([i != j for i, j in zip(own, p, strict=True)]))
            if 0 < moved <= REACH and len(bank) < BANK:
                seen.add(str(p))
                bank.append(x | dict(moved=round(moved, 4)))
    return bank


def cycle(world: Arena, rng, teams: dict, leaders: dict, name: str, old: list, number: int) -> list:
    """Judge one line's bank, then try the good edits together. Returns the edits worth keeping in the bank."""
    leader = leaders[name]
    base, weights = world.source(leader), rivals(world, leaders)
    bank = supply(world, rng, teams, leader, [i for n, i in leaders.items() if n != name], old)
    edits = [x["edit"] for x in bank]
    clashes = np.array([[i != j and clash(e, f) for j, f in enumerate(edits)] for i, e in enumerate(edits)])  # fmt: skip
    m, s = np.array([x["m"] for x in bank]), np.array([x["s"] for x in bank])
    a, b = np.diag(1 / s**2), m / s**2
    trial, crashes = world.out / "trial", 0
    for r in range(ROUNDS):
        # The first round knows little, so it tries every edit about equally often.
        p = shares(m if r else m * 0, s, 3 + 1.5 * r)
        x = draw(rng, clashes, p, GROUPS * GROUP)
        files = [trial / f"{name}-{k}.js" for k in range(len(x))]
        for f, row in zip(files, x, strict=True):
            f.write_text(apply(base, [t for i in np.flatnonzero(row) for t in edits[i]]))
        fields = [world.slots(rng, teams, weights, SLOTS) for _ in range(GROUPS)]
        group = np.repeat(np.arange(GROUPS), GROUP)
        y = world.each([(f, fields[g]) for f, g in zip(files, group, strict=True)]).mean(1)
        fine = ~np.isnan(y)
        crashes += int((~fine).sum())
        update(a, b, x[fine], y[fine], group[fine])
        m, s = solve(a, b)
    # Longer programs pay for their length, as in P126.
    cost = [100 * PRICE * (size(apply(base, e)) - size(base)) / 1000 for e in edits]
    take: list[int] = []
    for i in np.argsort(-(m - cost) / s):
        if m[i] - cost[i] > s[i] and not clashes[i, take].any():
            take.append(int(i))
    row: dict = dict(cycle=number, line=name, leader=leader, bank=len(bank), crashes=crashes,
                     spread=float(m.std()), error=float(s.mean()), hoped=float(m[take].sum()),
                     taken=[bank[i]["did"] for i in take], won=False)  # fmt: skip
    while take:
        # Edits that run alone can break together. Leave out the least promising until they run.
        file = trial / f"{name}-new.js"
        file.write_text(apply(base, [t for i in take for t in edits[i]]))
        if isinstance(acts(world, world.out / "states.json", [file])[0], list):
            break
        take.pop()
    if take:
        both = world.scores(
            [file, Path(world.path(leader))], world.slots(rng, teams, weights, CHECK)
        )
        gap = both[0] - both[1]
        gap = gap[~np.isnan(gap)]
        gain, error = float(gap.mean()), float(gap.std() / len(gap) ** 0.5)
        row |= dict(gain=gain, gain_error=error, won=gain > error, crashed=len(gap) < CHECK)
        row["won"] = row["won"] and not row["crashed"]
    left = [i for i in range(len(bank)) if m[i] > 0]
    if row["won"]:
        leaders[name] = world.add(
            file.read_text(), born=number, parents=[leader], how="tree", line=name
        )
        taken = [t for i in take for t in edits[i]]
        left = [i for i in left if i not in take and not clashes[i, take].any()]
        edits = [move(e, taken) for e in edits]
    row |= dict(new=leaders[name], size=size(world.source(leaders[name])))
    with (world.out / "log.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    with (world.out / "edits.jsonl").open("a") as f:
        for i, x in enumerate(bank):
            facts = dict(
                cycle=number, line=name, m=round(m[i], 2), s=round(s[i], 2), taken=i in take
            )
            f.write(json.dumps(x | facts) + "\n")
    print(number, name, {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items() if k != "taken"}, f"took {len(take)}", flush=True)  # fmt: skip
    # What was learnt is kept, a little less sure, because the program around the edit has changed.
    return [
        bank[i] | dict(edit=edits[i], m=float(m[i]), s=float((s[i] ** 2 + 1) ** 0.5)) for i in left
    ]


def begin(out: Path, start: Path, label: int) -> dict:
    (out / "players").mkdir(parents=True, exist_ok=True)
    world, rng = Arena(out), np.random.default_rng(label)
    for name in coevolve.ANCHORS:
        world.add("", old=name, how="anchor", parents=[])
    leaders, banks = {}, {}
    for name, x in json.loads(start.read_text()).items():
        first, *copies = trees(
            [dict(how="clean", mother=Path(p).read_text()) for p in (x["program"], *x["edits"])]
        )
        leaders[name] = world.add(first["child"], how="start", parents=[], name=name, line=name)
        banks[name] = [
            dict(edit=spans(first["child"], c["child"]), did=[dict(edit="model", new=Path(p).stem)], m=MEAN, s=SPREAD)
            for p, c in zip(x["edits"], copies, strict=True) if "child" in c
        ]  # fmt: skip
    teams = {g: Teams(g, rng) for g in battles.GAMES}
    return dict(world=world, rng=rng, leaders=leaders, banks=banks, teams=teams, cycle=0)


def run(out: Path, start: Path, until: int, count: int, label: int = 130) -> None:
    """Continue a run to cycle `until`. The state is saved after every cycle."""
    saved = out / "state.pkl"
    s = pickle.loads(saved.read_bytes()) if saved.exists() else begin(out, start, label)
    world = s["world"]
    world.out = out
    for number in range(s["cycle"], until):
        world.workers = battles.Workers(out, count)
        for name in s["leaders"]:
            s["banks"][name] = cycle(
                world, s["rng"], s["teams"], s["leaders"], name, s["banks"][name], number
            )
        # Teams evolve with today's leaders playing them, each leader on both sides.
        weights = np.zeros(len(world.players))
        weights[list(s["leaders"].values())] = 1 / len(s["leaders"])
        for t in s["teams"].values():
            for _ in range(BREEDS):
                evolve_teams(world, s["rng"], t, weights, number)
        s["cycle"] = number + 1
        world.workers = None
        (out / "state.tmp").write_bytes(pickle.dumps(s))
        (out / "state.tmp").replace(saved)


if __name__ == "__main__":
    os.nice(19)
    # The saved state must name this module, not `__main__`, so that other programs can open it.
    from pokemon.evolve.bank import run

    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int((sys.argv[4:] or [3])[0]))
