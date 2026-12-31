"""Small NumPyro programs that together say how strong a team is, and what they expect of new ones.

A program is a file with one function, `strength(t, belief)`: from the teams `t` and its own unknown
numbers it gives each team a number, and the numbers of all programs add up to a strength in log-odds.
`belief(name, keys, spread)` makes one unknown number a key. It starts at 0, or, with a memory, at
what earlier runs taught. The battles are compared with the strengths here, outside the programs, and
forecasts are scored on real results, so no program can score well by changing how it is judged.
"""

import ast
import json
from collections.abc import Callable
from functools import partial
from importlib import import_module
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

# This project's own environment has neither, so its checks cannot resolve a plain import.
jax: Any = import_module("jax")
jnp: Any = import_module("jax.numpy")
numpyro: Any = import_module("numpyro")
dist: Any = import_module("numpyro.distributions")
infer: Any = import_module("numpyro.infer")
guides: Any = import_module("numpyro.infer.autoguide")

HERE = Path(__file__).parent
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
STEPS, DRAWS = 1200, 100
DRIFT = 0.1  # how far a number may have moved since the runs that a memory is from
ALLOWED = {"jax.numpy", "numpyro.distributions"}

Program = Callable[[Any, Any], Any]
Memory = dict[str, dict[str, tuple[float, float]]]


class World:
    """What all runs have in common: every name that occurs, and the facts of the game."""

    def __init__(self, runs: list[dict], facts: dict):
        self.facts = facts
        self.species = {s["name"]: s for s in facts["species"]}
        members = [m for r in runs for team in r["teams"].values() for m in team]
        teams = [team for r in runs for team in r["teams"].values()]
        names: dict[str, set[str]] = dict(
            species={m["species"] for m in members},
            move={x for m in members for x in m["moves"]},
            pair={x for team in teams for x in self.pairs(team)},
        )
        for k in ("item", "ability", "nature"):
            names[k] = {m[k] for m in members}
            names[f"species_{k}"] = {f"{m['species']}+{m[k]}" for m in members}
        names["species_move"] = {f"{m['species']}+{x}" for m in members for x in m["moves"]}
        self.names = {k: sorted(v) for k, v in names.items()}
        self.at = {k: {x: i for i, x in enumerate(v)} for k, v in self.names.items()}
        self.types = sorted({x for s in facts["species"] for x in s["types"]})
        attack = [facts["attacks"].get(m) for m in self.names["move"]]
        self.power = np.array([a["power"] if a else 0 for a in attack], np.float32)
        self.physical = np.array([bool(a) and a["stat"] == "atk" for a in attack])
        self.kind = np.array([self.types.index(a["type"]) if a else -1 for a in attack])
        # What a move does beside damage, and how likely: rules of the game, for programs to weigh.
        known = facts.get("effects", {})
        self.effects = sorted({e for m in self.names["move"] for e in known.get(m, {})})
        self.effect = np.array(
            [[known.get(m, {}).get(e, 0.0) for e in self.effects] for m in self.names["move"]],
            np.float32,
        ).reshape(len(self.names["move"]), len(self.effects))
        self.chart = np.array([[facts["chart"][a][b] for b in self.types] for a in self.types])
        self.scale: tuple[Any, Any] = (0.0, 1.0)
        x = self.teams(teams).numbers
        self.scale = x.mean(0), x.std(0) + 1e-6

    @staticmethod
    def pairs(team: list[dict]) -> list[str]:
        return ["+".join(x) for x in combinations(sorted(m["species"] for m in team), 2)]

    def stats(self, m: dict) -> list[float]:
        """What the game makes of species, nature, training and inborn values at level 100."""
        base, bend, out = self.species[m["species"]]["stats"], self.facts["bends"][m["nature"]], []
        for s in STATS:
            x = 2 * base[s] + m["ivs"][s] + m["evs"][s] // 4 + 5
            tilt = 1 + 0.1 * ((s == bend.get("plus")) - (s == bend.get("minus")))
            out.append(x + 105 if s == "hp" else x * tilt)
        return out

    def teams(self, some: list[list[dict]]) -> SimpleNamespace:
        """Teams as arrays: [team], then [member], then [move] or [stat]."""
        at, n = self.at, len(some)
        each = lambda f: np.array([[f(m) for m in team] for team in some])  # noqa: E731
        t: dict[str, Any] = dict(
            n=n, names=self.names, types=self.types, chart=self.chart.astype(np.float32)
        )
        t["species"] = each(lambda m: at["species"][m["species"]])
        t["move"] = each(lambda m: [at["move"][x] for x in m["moves"]])
        t["species_move"] = each(
            lambda m: [at["species_move"][f"{m['species']}+{x}"] for x in m["moves"]]
        )
        for k in ("item", "ability", "nature"):
            t[k] = each(lambda m, k=k: at[k][m[k]])
            joined = f"species_{k}"
            t[joined] = each(lambda m, k=k, j=joined: at[j][f"{m['species']}+{m[k]}"])
        t["pair"] = np.array([[at["pair"][x] for x in self.pairs(team)] for team in some])
        t["stats"] = each(self.stats).astype(np.float32)
        kinds = lambda m: [self.types.index(x) for x in self.species[m["species"]]["types"]]  # noqa: E731
        t["type"] = each(lambda m: (kinds(m) * 2)[:2])
        moves = t["move"]
        t["power"], t["physical"], t["kind"] = (
            x[moves] for x in (self.power, self.physical, self.kind)
        )
        t["effect"], t["effects"] = self.effect[moves], self.effects
        own = (t["kind"][..., None] == t["type"][:, :, None]).any(-1)
        attack = np.where(t["physical"], t["stats"][..., 1:2], t["stats"][..., 3:4])
        t["hit"] = (t["power"] * attack * np.where(own, 1.5, 1)).astype(np.float32)
        rows = [t["stats"], t["hit"].max(-1, keepdims=True), t["hit"].mean(-1, keepdims=True)]
        rows.append((t["hit"] > 0).sum(-1, keepdims=True))
        middle, width = self.scale
        t["numbers"] = ((np.concatenate(rows, -1).mean(1) - middle) / width).astype(np.float32)
        return SimpleNamespace(**t)


def program(source: str) -> Program:
    """The function `strength` of a program, which may only do arithmetic."""
    tree = ast.parse(source)
    for x in ast.walk(tree):
        if isinstance(x, ast.Import):
            bad = {a.name for a in x.names} - ALLOWED
        elif isinstance(x, ast.ImportFrom):
            bad = {x.module}
        elif isinstance(x, ast.Attribute):
            bad = {x.attr} if x.attr.startswith("_") else set()
        elif isinstance(x, ast.Name):
            bad = {x.id} if x.id.startswith("__") else set()
        else:
            bad = set()
        if bad:
            raise ValueError(f"a program may not use {', '.join(map(str, bad))}")
    builtins: dict[str, Any] = {
        f.__name__: f for f in (range, len, sum, min, max, abs, zip, enumerate, float, int)
    }
    builtins |= dict(tuple=tuple, list=list, dict=dict)

    def load(name: str, *_: Any) -> Any:
        if name not in ALLOWED:
            raise ImportError(name)
        return import_module(name.split(".")[0])

    space: dict[str, Any] = dict(__builtins__=builtins | dict(__import__=load))
    exec(compile(tree, "program", "exec"), space)  # noqa: S102
    return space["strength"]


def programs(folder: Path = HERE / "programs") -> dict[str, str]:
    return {p.stem: p.read_text() for p in sorted(folder.glob("*.py"))}


class Belief:
    """The unknown numbers of one program."""

    def __init__(self, owner: str, memory: Memory):
        self.owner, self.memory = owner, memory

    def __call__(self, name: str, keys: Any, spread: float = 0.3) -> Any:
        keys = [str(k) for k in (range(keys) if isinstance(keys, int) else keys)]
        site = f"{self.owner}/{name}"
        width = numpyro.sample(f"{site}/width", dist.LogNormal(np.log(spread), 0.7))
        free = numpyro.sample(f"{site}/free", dist.Normal(0, 1).expand([len(keys)]).to_event(1))
        if known := self.memory.get(site):
            # A number that no earlier run had starts as wide as those runs found the numbers to be.
            wide = known.get("", (0.0, spread))[1]
            rows = np.array([known.get(k, (0.0, wide)) for k in keys], np.float32)
            value = rows[:, 0] + free * jnp.sqrt(rows[:, 1] ** 2 + (DRIFT * width / spread) ** 2)
        else:
            value = free * width
        return numpyro.deterministic(site, value)


def model(shards: dict[str, Program], memory: Memory, humans: int, old: int, t: Any, who: Any, foe: Any, won: Any = None, real: Any = 1.0) -> None:  # fmt: skip
    """Battles of `who` against human team `foe`. The first `old` teams have played before."""
    total = jnp.zeros(t.n)
    for name, f in shards.items():
        total = total + jnp.broadcast_to(f(t, Belief(name, memory)), (t.n,))
    rest = numpyro.sample("rest", dist.HalfNormal(0.3))
    luck = numpyro.sample("luck", dist.Normal(0, 1).expand([old]).to_event(1))
    # What the programs cannot tell of a team shows in its battles. Of a new one nothing has shown.
    numpyro.deterministic("strength", total)
    total = total.at[:old].add(rest * luck)
    theirs = Belief("harness", memory)("human", humans, 1.0)
    odds = total[who] - theirs[foe]
    if won is not None:
        told = won * jax.nn.log_sigmoid(odds) + (1 - won) * jax.nn.log_sigmoid(-odds)
        numpyro.factor("battles", (told * real).sum())


class Case:
    """The question of one point in one run, or of several runs together, as arrays."""

    def __init__(self, world: World, run: dict, learn: list, ask: list, rows: int = 0):
        old = list(dict.fromkeys(i for i, _, _ in learn))
        new = list(dict.fromkeys(i for i, _, _ in ask))
        at = {i: k for k, i in enumerate(old + new)}
        self.old, self.new = len(old), new
        self.t = world.teams([run["teams"][str(i)] for i in old + new])
        self.who, self.foe = (np.array([f(r) for r in learn]) for f in (lambda r: at[r[0]], lambda r: r[1]))  # fmt: skip
        self.won = np.array([r[2] for r in learn], np.float32)
        self.real = np.ones(len(learn), np.float32)
        if rows > len(learn):  # equal shapes, so that the work is compiled once for all cases
            pad = rows - len(learn)
            self.who, self.foe, self.won, self.real = (np.pad(x, (0, pad)) for x in (self.who, self.foe, self.won, self.real))  # fmt: skip
        self.ask_who = np.array([at[r[0]] for r in ask], int)
        self.ask_foe = np.array([r[1] for r in ask], int)
        self.came = np.array([r[2] for r in ask], np.float32)


def arrays(t: SimpleNamespace) -> tuple[dict, dict]:
    parts = vars(t)
    moving = {k: v for k, v in parts.items() if isinstance(v, np.ndarray)}
    return moving, {k: v for k, v in parts.items() if k not in moving}


class Fitter:
    """Fits a set of programs to cases, compiling once for each shape."""

    def __init__(self, sources: dict[str, str], memory: Memory | None = None, humans: int = 200):
        self.shards = {k: program(v) for k, v in sources.items()}
        self.memory, self.humans = memory or {}, humans
        self.done: dict[tuple, Any] = {}

    def run(self, case: Case, steps: int = STEPS) -> dict[str, np.ndarray]:
        """Draws of every number that the programs, the human teams and the strengths have."""
        moving, still = arrays(case.t)
        key = (case.old, case.t.n, len(case.who), steps)
        if key not in self.done:
            self.done[key] = jax.jit(partial(self.fit, still, case.old, steps))
        got = self.done[key](moving, case.who, case.foe, case.won, case.real)
        return {k: np.asarray(v) for k, v in got.items()}

    def fit(self, still: dict, old: int, steps: int, moving: dict, who: Any, foe: Any, won: Any, real: Any) -> dict:  # fmt: skip
        t = SimpleNamespace(**still, **moving)
        full = partial(model, self.shards, self.memory, self.humans, old, t, who, foe)
        # Random starting values, NumPyro's default, now and then left a fit far from settled: one
        # start in three scored 1 to 3 hundredths worse. From the middle of the priors all agree.
        guide = guides.AutoNormal(full, init_scale=0.1, init_loc_fn=infer.init_to_median)
        rate = lambda i: 0.02 * jnp.minimum(1.0, 2.5 * (1 - i / steps))  # noqa: E731
        svi = infer.SVI(full, guide, numpyro.optim.Adam(rate), infer.Trace_ELBO())
        key, other = jax.random.split(jax.random.PRNGKey(0))
        start = svi.init(key, won=won, real=real)
        end, losses = jax.lax.scan(lambda s, _: svi.update(s, won=won, real=real), start, None, steps)  # fmt: skip
        params = svi.get_params(end)
        draws = guide.sample_posterior(other, params, sample_shape=(DRAWS,))
        got = infer.Predictive(full, draws)(key, won=None)
        keep = {k: v for k, v in got.items() if k == "strength" or ("/" in k and not k.endswith(("free", "width")))}  # fmt: skip
        return keep | dict(rest=draws["rest"], losses=losses)

    def remember(self, case: Case) -> Memory:
        """What a fit taught, to start the next one from."""
        got = self.run(case)
        out: Memory = {}
        for site, values in got.items():
            if "/" not in site:
                continue
            mean, sd = values.mean(0), values.std(0)
            names = self.names(site, len(mean), case)
            out[site] = {k: (float(m), float(s)) for k, m, s in zip(names, mean, sd, strict=True)}
            out[site][""] = (0.0, float(np.sqrt(np.mean(mean**2 + sd**2))))
        return out

    def names(self, site: str, size: int, case: Case) -> list[str]:
        """The keys a program gave to a site."""
        found: dict[str, list[str]] = {}

        class Listen(Belief):
            def __call__(self, name: str, keys: Any, spread: float = 0.3) -> Any:
                found[f"{self.owner}/{name}"] = [str(k) for k in (range(keys) if isinstance(keys, int) else keys)]  # fmt: skip
                return super().__call__(name, keys, spread)

        owner = site.split("/")[0]
        if owner == "harness":
            return [str(k) for k in range(size)]
        with numpyro.handlers.seed(rng_seed=0):
            self.shards[owner](case.t, Listen(owner, {}))
        return found[site]


def chances(case: Case, got: dict[str, np.ndarray]) -> np.ndarray:
    """The chance that each new team wins each of its battles, over all that is still in doubt."""
    rng = np.random.default_rng(0)
    luck = rng.normal(size=(len(got["rest"]), case.t.n)) * got["rest"][:, None]
    odds = (got["strength"] + luck)[:, case.ask_who] - got["harness/human"][:, case.ask_foe]
    return (1 / (1 + np.exp(-odds))).mean(0)


def loss(chance: np.ndarray, came: np.ndarray) -> float:
    """Log loss a battle. Half a win counts as half of each."""
    p = np.clip(chance, 1e-4, 1 - 1e-4)
    return float(-(came * np.log(p) + (1 - came) * np.log(1 - p)).mean())


def pooled(world: World, runs: list[dict], ask: bool = False) -> Case:
    """All battles of some runs as one case, to learn a memory from."""
    teams, learn = {}, set()
    for k, r in enumerate(runs):
        teams |= {f"{k}.{i}": team for i, team in r["teams"].items()}
        for cut in r["cuts"]:
            learn |= {(f"{k}.{i}", h, w) for i, h, w in cut["learn"] + (cut["ask"] if ask else [])}
    return Case(world, dict(teams=teams), sorted(learn), [])


def load(folder: Path, names: list[str]) -> list[dict]:
    return [json.loads((folder / f"{n}.json").read_text()) for n in names]
