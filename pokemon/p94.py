"""P94. Final tournament runs and their analysis. See experiments/plans/P94.md."""

import argparse
import json
from pathlib import Path

import numpy as np

from pokemon import tournament
from pokemon.frontier_setup import verified_inputs
from pokemon.tournament_run import enter, entry, robin

HERE = Path(__file__).parent
HAND = dict(
    blue=("setup", "attack"),
    gold=("setup", "attack"),
    sapphire=("iridescence", "core"),
    emerald=("iridescence", "core"),
    platinum=("iridescence", "core"),
)
CREW = ("estimate", "estimate~20", "plan", "plan~20", "search")
MAIN = ("blue", "gold", "emerald", "platinum")


def teams(game):
    return [
        f"{game}-{k}"
        for k in (*HAND[game], "found")
        if (HERE / f"tournaments/entries/{game}-{k}.json").exists()
    ]


def play(name, entrants, runs, deps, workers, limit=300):
    """Streaks by entry, with what ended each one."""
    spec = tournament.load(name)
    pairs = [(entry(t, spec), p) for t, p in entrants]
    table = enter(spec, deps, pairs, [f"final-{i}" for i in range(runs)], limit, workers)
    return [
        dict(
            team=t,
            player=p,
            wins=[tournament.streak(r) for r in rows],
            alive=sum(tournament.streak(r) == limit for r in rows),
            turn_limits=sum(r[-1]["capped"] for r in rows),
            ended_by=[r[-1]["by"] if tournament.streak(r) < len(r) else None for r in rows],
        )
        for (t, p), rows in zip(entrants, table, strict=True)
    ]


def paired(x, seed=94):
    """Mean of paired differences, a bootstrap interval and a sign-flip p value."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(0, len(x), (10000, len(x)))].mean(axis=1)
    flips = rng.choice([-1, 1], (100000, len(x))) @ x / len(x)
    p = (1 + np.sum(np.abs(flips) >= abs(x.mean()) - 1e-12)) / 100001
    return dict(gap=x.mean(), low=np.percentile(boot, 2.5), high=np.percentile(boot, 97.5), p=p)


def holm(ps):
    order, out, high = np.argsort(ps), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        high = max(high, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = high
    return out


def separation(rows):
    """Share of one run's variance that lies between entries."""
    w = np.array([r["wins"] for r in rows], float)
    within = w.var(axis=1, ddof=1).mean()
    between = max(0.0, w.mean(axis=1).var(ddof=1) - within / w.shape[1])
    return between / (between + within) if between + within else 0.0


def crossed(climb, lineup, crew=CREW):
    """How a ranking of teams moves when the player changes.

    `reversal` is Cantelli's bound sd^2 / (sd^2 + mean^2) on the chance that a player
    drawn from a population with this mean and SD of the gap would not favor the leader.
    """
    runs = np.array([[climb[t, p] for p in crew] for t in lineup], float)
    cell = runs.mean(axis=2)
    noise = (runs.var(axis=2, ddof=1) / runs.shape[2]).mean()
    grand, team, player = cell.mean(), cell.mean(axis=1), cell.mean(axis=0)
    rest = cell - team[:, None] - player[None] + grand
    n, k = cell.shape
    parts = dict(
        team=team.var(ddof=1) - (rest**2).sum() / ((n - 1) * (k - 1)) / k,
        player=player.var(ddof=1) - (rest**2).sum() / ((n - 1) * (k - 1)) / n,
        pairing=(rest**2).sum() / ((n - 1) * (k - 1)) - noise,
    )
    parts = {a: max(0.0, float(b)) for a, b in parts.items()}
    total = sum(parts.values()) or 1.0
    pairs = []
    for a in range(n):
        for b in range(a + 1, n):
            i, j = (a, b) if team[a] >= team[b] else (b, a)
            gap = cell[i] - cell[j]
            mean, sd = gap.mean(), gap.std(ddof=1)
            pairs.append(
                dict(
                    ahead=lineup[i],
                    behind=lineup[j],
                    gaps=dict(zip(crew, map(float, gap), strict=True)),
                    mean=mean,
                    sd=sd,
                    every_player=bool((gap > 0).all()),
                    reversal=sd**2 / (sd**2 + mean**2) if mean else 1.0,
                )
            )
    order = {p: [lineup[i] for i in np.argsort(-cell[:, c])] for c, p in enumerate(crew)}
    return dict(order=order, shares={a: b / total for a, b in parts.items()}, pairs=pairs)


def analyze(data):
    climb = {
        g: {(r["team"], r["player"]): np.array(r["wins"]) for r in data["climb"][g]}
        for g in data["climb"]
    }
    ahead, found = [], []
    for g in MAIN:
        c = climb[g]
        ahead.append(paired(np.mean([c[t, "search"] - c[t, "plan"] for t in teams(g)], axis=0)))
        rival = max((f"{g}-{k}" for k in HAND[g]), key=lambda t: c[t, "search"].mean())
        found.append(dict(paired(c[f"{g}-found", "search"] - c[rival, "search"]), rival=rival))
    for group in (ahead, found):
        for row, p in zip(group, holm([r["p"] for r in group]), strict=True):
            row["holm"] = p
    tower = {(r["team"], r["player"]): np.array(r["wins"]) for r in data["native"]["emerald"]}
    cheap = {
        f: {
            g: separation(
                [
                    r
                    for r in rows
                    if r["player"] in ("estimate", "plan") and not r["team"].endswith("found")
                ]
            )
            for g, rows in data[f].items()
        }
        for f in ("native", "climb")
    }
    return dict(
        ahead=dict(zip(MAIN, ahead, strict=True)),
        found=dict(zip(MAIN, found, strict=True)),
        expert=paired(tower["emerald-iridescence", "plan"] - tower["emerald-iridescence", "gen3"]),
        separation=cheap,
        players={g: crossed(climb[g], teams(g)) for g in MAIN},
    )


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [plain(v) for v in x]
    return round(float(x), 5) if isinstance(x, (float, np.floating)) else x


def part(out, name, make):
    path = out / f"{name}.json"
    if not path.exists():
        value = make()
        path.write_text(json.dumps(value) + "\n")
    return json.loads(path.read_text())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deps", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    deps = args.deps.expanduser().resolve()
    _, _, engine = verified_inputs(deps)
    args.out.mkdir(parents=True, exist_ok=True)
    data: dict = dict(engine=engine, climb={}, native={}, robin={})
    for game in tournament.GAMES:
        third = tournament.GAMES[game]["generation"] == 3
        cheap = ("estimate", "gen3", "plan") if third else ("estimate", "plan")
        full = (*cheap, "estimate~20", "plan~20", "search") if game in MAIN else cheap
        lineup = [(t, p) for t in teams(game) for p in full]
        data["climb"][game] = part(
            args.out,
            f"{game}-climb",
            lambda g=game, e=lineup: play(f"{g}-climb", e, 32, deps, args.workers),
        )
        # The found teams have no League version, and Emerald's repeats an item.
        absent = game in ("blue", "gold", "emerald")
        lineup = [
            (t, p) for t in teams(game) if not (absent and t.endswith("found")) for p in cheap
        ]
        data["native"][game] = part(
            args.out,
            f"{game}-native",
            lambda g=game, e=lineup: play(f"{g}-native", e, 64, deps, args.workers),
        )
        spec = tournament.load(f"{game}-round-robin")
        field = teams(game)
        data["robin"][game] = part(
            args.out,
            f"{game}-robin",
            lambda s=spec, f=field: dict(
                teams=f,
                share={
                    p: robin(s, deps, [entry(t, s) for t in f], p, 50, "final", args.workers)
                    for p in ("estimate", "plan")
                },
            ),
        )
        print(game, flush=True)
    data["analysis"] = analyze(data)
    (HERE / "results/p94.json").write_text(json.dumps(plain(data), indent=1) + "\n")
    print(json.dumps(plain(data["analysis"]), indent=1))
