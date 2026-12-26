"""Score a version of the whole evolution loop on saved cases.

python -m pokemon.evolve.bench make BENCH PLANNER.js [RUN]
python -m pokemon.evolve.bench play BENCH CODE OUT [--cases A B] [--model haiku] [--repeats 2] [--workers 5]
python -m pokemon.evolve.bench compare OLD_OUT NEW_OUT

A case is a folder with a program to start from, the settings of a short run, and battles that no run ever sees.
`play` lets the loop in CODE (a folder with a copy of `pokemon/`) run on it, then this module, not the tested version,
plays the last leader against the program it started from in those battles. So every version answers the same questions.

There are two kinds of cases. In a repair case one place of a good program was broken on purpose, and `regained` is the share of
the loss that came back. In an improve case the program is the best we have.
A loop can also fool itself, so `claimed` holds the gain that the run believed in, to be compared with the real `gain`.
"""

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pokemon import p110
from pokemon.evolve import bank, battles, coevolve
from pokemon.evolve.bank_final import summary

RACE = battles.HERE / "general/race.js"
# One changed place in a good program each. Every one costs at least 4 points or so; of 22 that were tried, most cost too little to
# tell versions apart. Random edits can mend a sign or a number alone, so in most of these a rule is missing or uses the wrong side.
FAULTS = {
    "race-sign": ("race", "Math.ceil(die) - Math.ceil(kill)", "Math.ceil(kill) - Math.ceil(die)"),
    "race-damage": (
        "race",
        "a.accuracy * (1.4 * a.knockout + (1 - a.knockout) * Math.min(1, a.damage / Math.max(0.05, foe.hp)))",
        "0.5 * a.accuracy",
    ),
    "planner-sign": ("planner", "(last - need + f - 0.5)", "(need - last + f - 0.5)"),
    "planner-side": ("planner", "const need = Math.max(1, b.hp / g + HURRY) + a.nap", "const need = Math.max(1, b.hp / t + HURRY) + a.nap"),
    "planner-bench": ("planner", "w = Math.max(w, fight(A2, B2, x, n, deep - 1))", "w = Math.max(w, 0.1)"),
    "planner-entry": ("planner", 'if (a.kind === "switch") v.hp = Math.max(0, A[k].hp - hit * foeScale);', 'if (a.kind === "switch") v.hp = A[k].hp;'),
}  # fmt: skip
# A run of a few minutes. Smaller runs find almost nothing, so they cannot tell versions apart.
SHORT = dict(
    BANK=40, BATTLES=6000, AGAIN=300, CHECK=400, WATCH=30, TALK=600, PAIRS=8, TUNING=40, BREEDS=3, OUTSIDE=0, AHEAD=2,
    THINK=dict(guesses=2, turns=3, margin=0.05, slip=0.2, sure=1.0),
)  # fmt: skip
LONGER = SHORT | dict(BANK=60, BATTLES=12000, AGAIN=1000, CHECK=2000, TALK=1500, PAIRS=16)

# Both run with the tested version's code, which alone can read its own saved state.
RUN = """
import os, sys
from pathlib import Path
from pokemon.evolve import bank
os.nice(19)
bank.run(Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:]))
"""
END = """
import json, pickle, sys
from pathlib import Path
from pokemon.evolve import bank
out = Path(sys.argv[1])
s = pickle.loads((out / "state.pkl").read_bytes())
s["world"].out = out
teams = {g: [t.pool.team(x) for x in t.now] for g, t in s["teams"].items()}
(out / "end.json").write_text(json.dumps(dict(leaders={k: s["world"].path(i) for k, i in s["leaders"].items()}, teams=teams)))
"""


def make(
    folder: Path, program: str, right: str | None, settings: dict, *, until: int, contests: int, seed: int,
    line: str, games: list[str], found: dict | None = None,
) -> Path:  # fmt: skip
    """Write one case. `right` is the program without its fault.

    Half or more of the battles have random teams. `found` may add other kinds of teams: {kind: {game: teams}}.
    """
    folder.mkdir(parents=True)
    (folder / "first.js").write_text(program)
    if right:
        (folder / "right.js").write_text(right)
    rng, pools = np.random.default_rng(seed), {g: coevolve.Pool(g) for g in games}
    rivals, slots = [*coevolve.ANCHORS, "right.js" if right else "first.js"], []
    for k in range(contests):
        pool = pools[game := games[k % len(games)]]
        others = [n for n, teams in (found or {}).items() if teams.get(game)]
        turn = k // len(games)
        kind = others[turn // 2 % len(others)] if others and turn % 2 else "random"
        if kind != "random":
            good = found[kind][game]
            x, y = (good[i] for i in rng.choice(len(good), 2, replace=False))
        else:
            first = len(set(pool.names))
            x, y = (pool.team(rng.choice(first, 3, replace=False)) for _ in range(2))
        slots.append(
            dict(game=game, kind=kind, rules=pool.spec["rules"]["simulator"], x=x, y=y,
                 seed=rng.integers(0, 65536, 4).tolist(), rival=rivals[rng.integers(len(rivals))])
        )  # fmt: skip
    (folder / "slots.json").write_text(json.dumps(slots))
    (folder / "settings.json").write_text(json.dumps(settings | dict(GAMES=games), indent=1))
    (folder / "case.json").write_text(json.dumps(dict(line=line, until=until, seed=seed), indent=1))
    return folder


def lost(case: Path, count: int) -> dict:
    """What the fault of a repair case costs."""
    slots, workers = held_out(case), battles.Workers(case, count)
    first, right = won(workers, [case / "first.js", case / "right.js"], slots)
    return summary(right - first)


def held_out(case: Path) -> list[dict]:
    slots = json.loads((case / "slots.json").read_text())
    for s in slots:
        if s["rival"].endswith(".js"):
            s["rival"] = str(case / s["rival"])
    return slots


def won(workers, players: list[Path], slots: list[dict]) -> np.ndarray:
    """Each player's win rate in percent on each slot."""
    groups: dict = {}
    for k, s in enumerate(slots):
        groups.setdefault((s["rival"], s["rules"]), []).append(k)
    parts = [ks[i : i + 20] for ks in groups.values() for i in range(0, len(ks), 20)]
    rows = [(p, slots[ks[0]]["rival"], [slots[k] for k in ks]) for p in players for ks in parts]
    out = np.full((len(players), len(slots)), np.nan)
    for n, result in enumerate(bank.fight(workers, rows)):
        out[n // len(parts), parts[n % len(parts)]] = result
    return out


def play(code: Path, case: Path, out: Path, label: int, count: int, model: str) -> dict:
    """Let one version run on one case, and score the result. A run that was scored before is only read."""
    done = out / "score.json"
    if done.exists():
        return json.loads(done.read_text())
    facts = json.loads((case / "case.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(case / "first.js", out / "first.js")
    settings = json.loads((case / "settings.json").read_text()) | dict(MODEL=model)
    (out / "settings.json").write_text(json.dumps(settings))
    (out / "start.json").write_text(json.dumps({facts["line"]: dict(program=str(out / "first.js"), edits=[])}))  # fmt: skip
    env, began = os.environ | dict(PYTHONPATH=str(code)), time.monotonic()
    with (out / "run.out").open("a") as f:
        for script, args in (
            (RUN, [out, out / "start.json", facts["until"], count, label]),
            (END, [out]),
        ):
            subprocess.run([sys.executable, "-c", script, *map(str, args)], env=env, cwd=code, stdout=f, stderr=f, check=True)  # fmt: skip
    seconds = time.monotonic() - began
    row = dict(case=case.name, version=code.name, label=label, model=model, seconds=round(seconds))
    row |= score(case, out, count, facts["line"], label)
    done.write_text(json.dumps(row, indent=1))
    return row


def score(case: Path, out: Path, count: int, line: str, label: int) -> dict:
    """The last leader and the last teams, in battles that the run never saw."""
    end, slots = json.loads((out / "end.json").read_text()), held_out(case)
    workers = battles.Workers(case, count)
    # The workers may only read the case, so the leader is copied there.
    last, right = case / f"last-{out.name}-{os.getpid()}-{label}.js", case / "right.js"
    shutil.copy(end["leaders"][line], last)
    try:
        both = won(workers, [case / "first.js", last, *([right] if right.exists() else [])], slots)
    finally:
        last.unlink()
    gap = both[1] - both[0]
    row = summary(gap) | dict(kinds={})
    for part in ("game", "kind"):
        for name in sorted({s[part] for s in slots}):
            row["kinds"][name] = summary(gap[[s[part] == name for s in slots]])
    if right.exists():
        row["fault"] = summary(both[2] - both[0])["gain"]
        row["regained"] = round(float(gap.mean() / (both[2] - both[0]).mean()), 2)
    row["teams"] = {g: teams_gain(workers, case, slots, g, t) for g, t in end["teams"].items() if any(s["game"] == g for s in slots)}  # fmt: skip
    log = [json.loads(x) for x in (out / "log.jsonl").open()]
    costs = [json.loads(x) for x in (out / "costs.jsonl").open()]
    row["claimed"] = round(sum(x["gain"] for x in log if x["won"]), 2)
    row["cpu_minutes"] = round(sum(x["cpu"] for x in costs) / 60, 1)
    row["tokens"] = sum(x.get("output_tokens", 0) for x in costs)
    return row


def teams_gain(workers, case: Path, slots: list[dict], game: str, teams: list) -> dict:
    """How much more the run's last teams win than random ones, against the same opponents and with one player on both sides."""
    player = case / ("right.js" if (case / "right.js").exists() else "first.js")
    old = [s | dict(rival=str(player)) for s in slots if (s["game"], s["kind"]) == (game, "random")]
    new = [s | dict(x=teams[k % len(teams)]) for k, s in enumerate(old)]
    got = won(workers, [player], old + new)[0]
    return summary(got[len(old) :] - got[: len(old)])


def compare(rows: list[dict], old: str, new: str, key: str = "gain") -> dict:
    """How much better `new` does than `old`, over the cases that both played.

    Cases differ far more than versions do, so each case is compared with itself. The error comes from how much repeats differ.
    """
    by: dict = {}
    for x in rows:
        if x.get(key) is not None:
            by.setdefault(x["case"], {}).setdefault(x["version"], []).append(x[key])
    cases = {}
    for name, x in by.items():
        if old in x and new in x:
            a, b = np.array(x[old]), np.array(x[new])
            spread = [v.var(ddof=1) / len(v) if len(v) > 1 else np.nan for v in (a, b)]
            cases[name] = dict(old=float(a.mean()), new=float(b.mean()), gain=float(b.mean() - a.mean()), error=float(sum(spread) ** 0.5))  # fmt: skip
    if not cases:
        raise ValueError(f"{old} and {new} have no case in common")
    gain, error = (np.array([x[k] for x in cases.values()]) for k in ("gain", "error"))
    if np.isnan(error).any():
        # Without repeats, only the differences between the cases tell how sure the mean is.
        total = float(gain.std(ddof=1) / len(gain) ** 0.5) if len(gain) > 1 else float("nan")
    else:
        total = float((error**2).sum() ** 0.5 / len(error))
    return dict(gain=float(gain.mean()), error=total, cases=cases)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    todo = p.add_subparsers(dest="todo", required=True)
    q = todo.add_parser("make")
    q.add_argument("bench", type=Path)
    q.add_argument("planner", type=Path)
    q.add_argument("run", type=Path, nargs="?", help="a run whose evolved teams join the held out battles")  # fmt: skip
    q = todo.add_parser("play")
    for name in ("bench", "code", "out"):
        q.add_argument(name, type=Path)
    q.add_argument("--cases", nargs="*")
    q.add_argument("--model", default="haiku")
    q.add_argument("--repeats", type=int, default=2)
    q.add_argument("--workers", type=int, default=5)
    q = todo.add_parser("compare")
    q.add_argument("old", type=Path)
    q.add_argument("new", type=Path)
    a = p.parse_args()
    if a.todo == "make":
        make_all(a.bench.resolve(), a.planner, a.run)
    elif a.todo == "play":
        for label in range(1, a.repeats + 1):
            for case in sorted(x.parent for x in a.bench.resolve().glob("*/case.json")):
                if not a.cases or case.name in a.cases:
                    row = play(a.code.resolve(), case, a.out.resolve() / f"{case.name}-{label}", label, a.workers, a.model)  # fmt: skip
                    print(json.dumps({k: v for k, v in row.items() if k not in ("kinds", "teams")}), flush=True)  # fmt: skip
    else:
        rows = [json.loads(f.read_text()) | dict(version=str(v)) for v in (a.old, a.new) for f in v.glob("*/score.json")]  # fmt: skip
        for key in ("gain", "cpu_minutes", "tokens"):
            got = compare(rows, str(a.old), str(a.new), key)
            print(f"{key}: {got['gain']:+.2f} ± {got['error']:.2f}")
            for name, x in got["cases"].items():
                print(f"  {name}: {x['old']:.2f} to {x['new']:.2f}, {x['gain']:+.2f} ± {x['error']:.2f}")  # fmt: skip


def people() -> dict:
    """Teams that people did well with. No run ever draws them, so a program that only learned our own teams shows here."""
    worker = p110.Worker(battles.DEPS)
    try:
        return {g: [team for _, team in p110.human(coevolve.Pool(g), worker)] for g in ("emerald", "gold")}  # fmt: skip
    finally:
        worker.close()


def make_all(folder: Path, planner: Path, run: Path | None) -> None:
    programs, found = dict(race=RACE.read_text(), planner=planner.read_text()), {"human": people()}
    if run:
        s = pickle.loads((run / "state.pkl").read_bytes())
        found["strong"] = {g: [t.pool.team(x) for x in t.now] for g, t in s["teams"].items()}
    games = [*bank.GAMES]
    for n, (name, (program, old, new)) in enumerate(FAULTS.items()):
        source = programs[program]
        if source.count(old) != 1:
            raise ValueError(f"{name}: its place occurs {source.count(old)} times")
        # Two games per case, so that the cases together cover all.
        two = [games[n % len(games)], games[(n + 2) % len(games)]]
        case = make(folder / name, source.replace(old, new), source, SHORT, until=2, contests=1200, seed=9000 + n, line=program, games=two, found=found)  # fmt: skip
        print(name, two, "costs", lost(case, 5), flush=True)
    for n, (name, source) in enumerate(programs.items()):
        make(folder / f"{name}-improve", source, None, LONGER, until=2, contests=3000, seed=9100 + n, line=name, games=games, found=found)  # fmt: skip


if __name__ == "__main__":
    os.nice(19)
    main()
