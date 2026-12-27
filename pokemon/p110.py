"""P110. Evolve teams by knockouts, then test them on a frozen strong field.

python -m pokemon.p110 search|field|name|test --out DIR [--runs N] [--battles N] [--seed LABEL]
"""

import argparse
import json
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from pokemon import tournament
from pokemon.evolve import battles
from pokemon.search_design import fit, search
from pokemon.tournament_run import Worker, entry
from pokemon.tournament_teams import candidates

HERE = Path(__file__).parent
SWIFT = HERE / "evolve/programs/final.js"
HAND = dict(
    blue=("attack", "setup"),
    gold=("setup", "attack"),
    sapphire=("core", "iridescence"),
    emerald=("core", "iridescence"),
    platinum=("core", "iridescence"),
)
PLAYERS = {"swift": str(SWIFT), "plan": "plan", "estimate": "estimate", "gen3": "gen3"}
# What a member holds when a teammate already has its item, best first.
SPARE = dict(
    emerald=("Leftovers", "Lum Berry", "Quick Claw", "Bright Powder"),
    gold=("Leftovers", "Miracle Berry", "Quick Claw", "Bright Powder"),
    blue=(),
)
SPARE |= dict.fromkeys(("sapphire", "platinum"), SPARE["emerald"])
# The natures that change a stat. The rest do nothing.
NATURES = (
    "Lonely Brave Adamant Naughty Bold Relaxed Impish Lax Timid Hasty Jolly Naive Modest Mild "
    "Quiet Rash Calm Gentle Sassy Careful"
).split()
ONLINE = Path.home() / "Data/Pokemon/Online"
METHODS = ("knockout", "mixed", "random")


class Line:
    """One battle process that stays open."""

    def __init__(self):
        self.command = battles.Workers(HERE).command
        self.process = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def ask(self, **request):
        assert self.process.stdin and self.process.stdout
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        reply = json.loads(self.process.stdout.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["ok"]


class Pool:
    """One set per species: a hand-written one where we have it, else the public generator's."""

    def __init__(self, game):
        self.game, self.spec = game, tournament.load(f"{game}-climb")
        sets = candidates(self.spec, battles.DEPS, 110)
        for team in HAND[game][::-1]:
            sets |= {m["species"]: m for m in entry(f"{game}-{team}", self.spec)}
        self.names = sorted(sets)
        self.sets = [sets[n] for n in self.names]

    def team(self, trio):
        """Build a legal team. Earlier members keep their item when two want the same one."""
        out, held = [], {"Soul Dew"}
        for i in trio:
            item = self.sets[i]["item"]
            if item in held:
                item = next(x for x in SPARE[self.game] if x not in held)
            held.add(item) if item else None
            out.append(self.sets[i] | dict(item=item))
        return tournament.check_team(self.spec, out)

    @property
    def kin(self):
        """The species of each set, as a number. A pool starts with one set per species."""
        return np.unique(self.names, return_inverse=True)[1]

    def vary(self, rng, i, worker, tries=20):
        """Add a legal set that differs from set `i` in one way, and return its place.

        The change is a move or an item that some set in the pool uses, or where the effort
        values and the nature go. A set that no change fits is returned as it is.
        """
        old, rules = self.sets[i], self.spec["rules"]["simulator"]
        for _ in range(tries):
            donor = self.sets[rng.integers(len(self.sets))]
            new, how = old | {}, rng.integers(2 + (tournament.GAMES[self.game]["generation"] > 2))
            if how == 0:
                move, moves = donor["moves"][rng.integers(len(donor["moves"]))], [*old["moves"]]
                moves[rng.integers(len(moves))] = move
                new["moves"] = moves
                if move.startswith("Hidden Power"):
                    new["ivs"] = donor["ivs"]
            elif how == 1:
                new["item"] = donor["item"]
            else:
                # Two stats in full, as nearly every published set has them, and any nature.
                full = rng.choice(6, 2, replace=False)
                new["evs"] = {s: 252 * int(k in full) for k, s in enumerate(old["evs"])}
                new["nature"] = NATURES[rng.integers(len(NATURES))]
            if new == old or len(set(new["moves"])) < len(new["moves"]):
                continue
            if new in self.sets:
                return self.sets.index(new)
            if not worker.ask(job="legal", rules=rules, team=[new]):
                self.names.append(new["species"])
                self.sets.append(new)
                return len(self.sets) - 1
        return i

    def index(self, name):
        return [self.names.index(m["species"]) for m in entry(f"{self.game}-{name}", self.spec)]


# Attack and defence values, out of 15, that give Hidden Power its type in Gold.
HIDDEN = dict(
    Bug=(13, 13), Dark=(15, 15), Dragon=(15, 14), Electric=(14, 15), Fighting=(12, 12),
    Fire=(14, 12), Flying=(12, 13), Ghost=(13, 14), Grass=(14, 14), Ground=(12, 15),
    Ice=(15, 13), Poison=(12, 14), Rock=(13, 12), Steel=(13, 15), Water=(14, 13),
)  # fmt: skip


def filled(game, m):
    """A published set with what the page leaves out: level 50 and the usual best values."""
    stats, top = ("hp", "atk", "def", "spa", "spd", "spe"), 31 if game == "emerald" else 30
    ivs, evs = dict.fromkeys(stats, top), dict.fromkeys(stats, 0 if game == "emerald" else 252)
    if game == "gold":
        kind = next((x.split()[-1] for x in m["moves"] if x.startswith("Hidden Power")), "Dark")
        a, d = HIDDEN[kind]
        ivs |= {"atk": 2 * a, "def": 2 * d, "hp": 2 * (a % 2 * 8 + d % 2 * 4 + 3)}
    keep = {k: m[k] for k in ("species", "moves", "ability") if m.get(k)}
    return keep | dict(
        item=m.get("item") or "",
        nature=m.get("nature") or "Serious",
        ivs=ivs | (m.get("ivs") or {}),
        evs=evs | (m.get("evs") or {}),
        level=50,
        gender="",
    )


def human(pool, worker):
    """Teams that real players did well with. Emerald: Battle Tower teams with a stated
    streak and full spreads. Gold: four threes from each cup finalist's six, without the
    few sets that need a level above 50."""
    game, rules, out = pool.game, pool.spec["rules"]["simulator"], []

    def legal(m):
        return not worker.ask(
            job="legal",
            rules=rules,
            team=worker.ask(job="complete", rules=rules, team=[filled(game, m)]),
        )

    if game == "emerald":
        found = json.loads((ONLINE / "Battle-Facility-Teams/gen3-emerald-teams.json").read_text())
        trios = [
            (t["id"], t["team"])
            for t in found
            if t.get("streak_wins")
            and all(sum((m["evs"] or {}).values()) and len(m["moves"]) == 4 for m in t["team"])
        ]
    else:
        found = json.loads((ONLINE / "Historia-Cup/gen2-pick3-finalists.json").read_text())
        banned, trios = set(pool.spec["teams"]["banned"]), []
        for t in found:
            fine = [m for m in t["team"] if m["species"] not in banned and legal(m)]
            threes = list(combinations(fine, 3))
            for x in random.Random(f"p110-human-{t['id']}").sample(threes, 4):
                trios.append((t["id"], list(x)))
    for name, trio in trios:
        team = worker.ask(job="complete", rules=rules, team=[filled(game, m) for m in trio])
        if not all(legal(m) for m in trio):
            raise ValueError(f"{name} is not legal")
        out.append((name, tournament.check_team(pool.spec, team)))
    return out


class Real:
    """Real battles behind the same three calls that the simulated search uses."""

    def __init__(self, pool, line):
        self.pool, self.line, self.n, self.log = pool, line, len(pool.sets), []
        self.kin = pool.kin

    def draw(self, rng, k):
        return np.array([rng.choice(self.n, 3, replace=False) for _ in range(k)])

    def play(self, rng, a, b):
        games = [
            dict(
                team=self.pool.team(x),
                rival=self.pool.team(y),
                seed=rng.integers(0, 65536, 4).tolist(),
            )
            for x, y in zip(a, b, strict=True)
        ]
        rows = self.line.ask(
            job="match",
            rules=self.pool.spec["rules"]["simulator"],
            turns=300,
            player=str(SWIFT),
            against=str(SWIFT),
            games=games,
        )
        won = np.array([r[0] for r in rows])
        won = np.where(won == 0.5, rng.random(len(won)) < 0.5, won > 0.5)
        self.log.append((np.array(a), np.array(b), won))
        return won


def one_search(pool, line, method, label, count):
    rng = np.random.default_rng(list(f"{label}-{pool.game}-{method}".encode()))
    world = Real(pool, line)
    champion, named = search(method, world, rng, count)
    w, _ = fit(world.n, world.log)
    tried = {tuple(sorted(t)): t for a, b, _ in world.log for t in (*a.tolist(), *b.tolist())}
    best = sorted(tried.values(), key=lambda t: -w[list(t)].sum())[:50]
    return dict(
        champion=champion.tolist(),
        named=named.tolist(),
        best=[list(t) for t in best],
        battles=sum(len(x[2]) for x in world.log),
    )


def spread(jobs, work, count):
    """Run jobs on `count` open battle processes and keep their order."""
    lines, free = [Line() for _ in range(count)], []
    free.extend(lines)

    def one(job):
        line = free.pop()
        try:
            return work(line, job)
        finally:
            free.append(line)

    try:
        with ThreadPoolExecutor(count) as threads:
            yield from threads.map(one, jobs)
    finally:
        for line in lines:
            line.process.kill()


def searches(pools, out, methods, runs, count, label, workers):
    """Searches saved as they finish. A rerun skips the finished ones."""
    done = {tuple(json.loads(x)["job"]) for x in out.open()} if out.exists() else set()
    jobs = [(g, m, r) for r in range(runs) for g in pools for m in methods]
    jobs = [j for j in jobs if j not in done]
    work = lambda line, j: (j, one_search(pools[j[0]], line, j[1], f"{label}-{j[2]}", count))  # noqa: E731
    for job, result in spread(jobs, work, workers):
        with out.open("a") as f:
            f.write(json.dumps(dict(job=job, **result)) + "\n")
        print(*job, [pools[job[0]].names[i] for i in result["named"]], flush=True)


def rates(pool, teams, rivals, player, repeats, label, workers):
    """Win rate of each team (row) against each rival (column), both sides on the same luck.
    Teams and rivals are complete sets, not places in the pool."""
    pairs = [(i, j) for i in range(len(teams)) for j in range(len(rivals))]
    chunks = [pairs[k : k + 40] for k in range(0, len(pairs), 40)]

    def work(line, chunk):
        games = []
        for i, j in chunk:
            # Every team meets a rival on the same seeds.
            rng = random.Random(f"{label}-{pool.game}-{j}")
            for _ in range(repeats):
                seed, a, b = [rng.getrandbits(16) for _ in range(4)], teams[i], rivals[j]
                games += [dict(team=a, rival=b, seed=seed), dict(team=b, rival=a, seed=seed)]
        who = PLAYERS[player]
        rows = line.ask(
            job="match",
            rules=pool.spec["rules"]["simulator"],
            turns=300,
            player=who,
            against=who,
            games=games,
        )
        won = np.array([r[0] for r in rows]).reshape(len(chunk), repeats, 2)
        return (won[:, :, 0] + 1 - won[:, :, 1]).mean(1) / 2

    return np.concatenate(list(spread(chunks, work, workers))).reshape(len(teams), len(rivals))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("part", choices=("search", "field", "name", "test"))
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--runs", type=int, default=20)
    a.add_argument("--battles", type=int, default=2560)
    a.add_argument("--seed", default="p110")
    a.add_argument("--workers", type=int, default=3)
    q = a.parse_args()
    os.nice(19)
    q.out.mkdir(parents=True, exist_ok=True)
    pools = {g: Pool(g) for g in battles.TWO_GAMES}
    if q.part == "search":
        searches(pools, q.out / "searches.jsonl", METHODS, q.runs, q.battles, q.seed, q.workers)
    if q.part == "field":
        searches(
            pools,
            q.out / "field.jsonl",
            ("knockout", "mixed"),
            max(1, q.runs // 5),
            q.battles,
            q.seed + "-field",
            q.workers,
        )
    if q.part in ("name", "test"):
        load = lambda name: [json.loads(x) for x in (q.out / name).open()]  # noqa: E731
        found, field, report = load("searches.jsonl"), load("field.jsonl"), {}
        for g, pool in pools.items():
            # At most one field team per trio of species.
            strong = list(
                {tuple(sorted(t)): t for r in field if r["job"][0] == g for t in r["best"]}.values()
            )
            named = [r["named"] for r in found if r["job"][0] == g]
            built = [pool.team(t) for t in named]
            if q.part == "name":
                table = {
                    p: rates(pool, built, built, p, 1, q.seed + "-name", q.workers) for p in PLAYERS
                }
                for t in table.values():
                    np.fill_diagonal(t, np.nan)
                score = {p: np.nanmean(t, 1) for p, t in table.items()}
                worst = np.min([score[p] for p in PLAYERS], 0)
                report[g] = dict(
                    swift=named[int(np.argmax(score["swift"]))],
                    anyone=named[int(np.argmax(worst))],
                    scores={p: s.round(4).tolist() for p, s in score.items()},
                    jobs=[r["job"] for r in found if r["job"][0] == g],
                )
            else:
                picks = json.loads((q.out / "name.json").read_text())[g]
                teams = {n: pool.team(picks[n]) for n in ("swift", "anyone")}
                teams |= {h: entry(f"{g}-{h}", pool.spec) for h in HAND[g]}
                runs = [r["job"] for r in found if r["job"][0] == g]
                every = teams | {f"{m}/{k}": t for (_, m, k), t in zip(runs, built, strict=True)}
                worker = Worker(battles.DEPS)
                people = human(pool, worker)
                worker.close()
                fields = dict(evolved=[pool.team(t) for t in strong], human=[t for _, t in people])
                report[g] = dict(
                    people=[n for n, _ in people],
                    teams={n: [m["species"] for m in t] for n, t in every.items()},
                    fields={n: [[m["species"] for m in t] for t in f] for n, f in fields.items()},
                    rates={},
                )
                for name, rivals in fields.items():
                    for p in PLAYERS:
                        # Only the named and hand-written teams meet every player.
                        some = every if p == "swift" else teams
                        x = rates(
                            pool, list(some.values()), rivals, p, 2, f"{q.seed}-{name}", q.workers
                        )
                        report[g]["rates"][f"{name}/{p}"] = {
                            n: x[k].tolist() for k, n in enumerate(some)
                        }
            print(g, "done", flush=True)
        (q.out / f"{q.part}.json").write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
