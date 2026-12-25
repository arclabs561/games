"""Seeded singles practice. Pair a team with a controller, then play every pair both ways."""

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

from pokemon import tournament
from pokemon.emerald_streak import Streak
from pokemon.frontier_setup import verified_inputs
from pokemon.gallery_login import STORE, atomic
from pokemon.tournament_run import ENTRIES, HERE, PLAYERS, Worker, words

BUILTINS = (*PLAYERS, "random")
DEFAULT_DEPS = Path.home() / "Data/Pokemon/Simulator"


def number(value, label, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer from {low} to {high}")
    return value


def schedule(seed, repeats):
    """Every pairing sees these same draws. Each seed is replayed after swapping seats."""
    rng = random.Random(f"practice-v1-{seed}")
    return [
        dict(seed=words(rng, 4), aiSeed=rng.getrandbits(32), rivalAiSeed=rng.getrandbits(32))
        for _ in range(repeats)
    ]


def resolve(team, game, podium):
    if isinstance(team, list):
        return team
    if not isinstance(team, str) or not team.strip():
        raise ValueError("Use a guide number, a Showdown export or a list of sets")
    if team.startswith("p80:"):
        if game != "emerald" or not re.fullmatch(r"p80:[1-9][0-9]{0,4}", team):
            raise ValueError("Use an Emerald guide position such as p80:1")
        pos = number(int(team[4:]), "Guide position", 1, len(podium))
        return podium[pos - 1]
    if re.fullmatch(game + r"-[a-z0-9-]+", team):
        path = ENTRIES / (team + ".json")
        if not path.is_file():
            raise ValueError("Unknown tournament roster")
        return json.loads(path.read_bytes())["team"]
    return team


def settings(request, *, web=False, plugins=None):
    if (
        not isinstance(request, dict)
        or not {"entries", "seed", "repeats"} <= request.keys()
        or request.keys()
        - {
            "entries",
            "game",
            "seed",
            "repeats",
            "level",
            "size",
            "repeatItems",
            "against",
            "window",
        }
    ):
        raise ValueError("Expected entries, repeats, seed and optional game, level and size")
    game = request.get("game", "emerald")
    if not isinstance(game, str) or game not in tournament.GAMES:
        raise ValueError("Unknown game")
    spec = tournament.load(f"{game}-round-robin")
    level = number(request.get("level", 50), "Level", 1, 100)
    size = number(request.get("size", 3), "Party size", 1, 6)
    number(request["seed"], "Seed", 0, 2**32 - 1)
    repeats = number(request["repeats"], "Repeats per seat", 1, 1_000_000)
    repeat_items = request.get("repeatItems", game in ("blue", "gold"))
    if type(repeat_items) is not bool:
        raise ValueError("repeatItems must be true or false")
    entries = request["entries"]
    outside = request.get("against", [])
    if (
        not isinstance(outside, list)
        or not all(
            isinstance(p, str) and (p in (*BUILTINS, "tower") or p in (plugins or {}))
            for p in outside
        )
        or len(set(outside)) != len(outside)
    ):
        raise ValueError("Choose distinct opposing programs")
    if ("against" in request or "window" in request) and (
        not outside
        or request.get("window", "late") not in ("late", "all")
        or game != "emerald"
        or size != 3
        or level != 50
    ):
        raise ValueError("Outside teams need opposing programs and Emerald level 50 trios")
    if not isinstance(entries, list) or len(entries) < (1 if outside else 2):
        raise ValueError("Choose at least two team and player combinations")
    if web and (game != "emerald" or size != 3 or level != 50 or plugins):
        raise ValueError("The gallery supports Emerald level 50 trios")
    for e in entries:
        if not isinstance(e, dict) or set(e) != {"team", "player"}:
            raise ValueError("Each entry needs a team and a player")
        p = e["player"]
        if not isinstance(p, str) or (p not in BUILTINS and p not in (plugins or {})):
            raise ValueError("Unknown player")
        if p == "gen3" and tournament.GAMES[game]["generation"] != 3:
            raise ValueError("gen3 needs Emerald or Sapphire")
    total = len(entries) * (2 * len(outside) if outside else len(entries) - 1) * repeats
    if web:
        limit = 8 if "search" in outside or any(e["player"] == "search" for e in entries) else 256
        if len(entries) > 12 or total > limit:
            raise ValueError(
                f"Use up to 12 entries and {limit} battles here. Use the CLI for more."
            )
    return dict(
        game=game,
        rules=spec["rules"]["simulator"],
        turns=spec["rules"]["turns"],
        banned=spec["teams"]["banned"],
        uniqueItems=not repeat_items,
        level=level,
        size=size,
        battles=total,
    )


def prepare(worker, request, config):
    study = json.loads((HERE / "results/p80.json").read_bytes())
    podium = [study["teams"][r["index"]] for r in study["summary"]["ranked"]]
    entries = []
    for i, e in enumerate(request["entries"], 1):
        try:
            sets = resolve(e["team"], config["game"], podium)
            party = worker.ask(job="prepare", team=sets, **config)
        except (RuntimeError, ValueError) as exc:
            # Show the validation message without the JS stack or local paths.
            message = str(exc).splitlines()[0][:400]
            raise ValueError(f"Entry {i}. {message}") from None
        entries.append(dict(player=e["player"], team=party))
    return entries


def opponents(worker, root, draws, seed, window):
    """Independently sample a battle position, then its whole seven-trainer block."""
    tower = Streak(root)
    rng = random.Random(f"practice-tower-v1-{seed}-{window}")
    for draw in draws:
        position = rng.randint(43 if window == "late" else 1, 70)
        offset = (position - 1) % 7
        trainer, party = tower.block(rng, position - 1 - offset)[offset]
        team = worker.ask(job="complete", rules="gen3", team=party)
        draw.update(position=position, trainer=trainer, team=team)


def match(worker, entries, a, b, draws, config, plugins):
    record: dict = dict(a=a, b=b, wins=0, losses=0, draws=0, caps=0, fallbacks=[0, 0], results=[])
    for k, draw in enumerate(draws):
        opponents_team = draw["team"] if "team" in draw else entries[b]["team"]
        teams = (entries[a]["team"], opponents_team)
        for seat, (left, right) in enumerate(((a, b), (b, a))):
            trace = k == seat == 0
            battle = worker.ask(
                job="play",
                choices="entrant",
                team=teams[seat],
                rival=teams[1 - seat],
                player=entries[left]["player"],
                rivalPlayer=entries[right]["player"],
                trace=trace,
                audit=True,
                localPlayers=plugins,
                **config,
                seed=draw["seed"],
                aiSeed=draw["aiSeed"],
                rivalAiSeed=draw["rivalAiSeed"],
            )
            if trace:
                record["log"] = battle["log"]
            for index, count in enumerate(battle["fallbacks"]):
                record["fallbacks"][index ^ seat] += count
            if battle["capped"]:
                result = "caps"
            elif not battle["winner"]:
                result = "draws"
            else:
                winner = {"p1": left, "p2": right}[battle["winner"]]
                result = "wins" if winner == a else "losses"
            record[result] += 1
            record["results"].append(result[0])
    record["results"] = "".join(record["results"])
    return record


def simulate(request, deps, *, workers=1, plugins=None, web=False, node="node"):
    """Resolve and validate the entire field before playing the first battle."""
    plugins = plugins or {}
    cfg = settings(request, web=web, plugins=plugins)
    number(workers, "Workers", 1, 64)
    try:
        root, _, compiled = verified_inputs(deps)
    except (ValueError, subprocess.SubprocessError) as exc:
        if web:
            raise ValueError("The simulator failed its dependency check.") from exc
        raise
    draws = schedule(request["seed"], request["repeats"])
    n = len(request["entries"])
    against = request.get("against", [])
    window = request.get("window", "late") if against else None
    jobs = (
        [(a, n + j) for a in range(n) for j in range(len(against))]
        if against
        else list(combinations(range(n), 2))
    )
    count = min(workers, len(jobs))
    with ExitStack() as stack:
        pool = []
        for _ in range(count):
            w = Worker(deps, node=node)
            stack.callback(w.close)
            pool.append(w)
            if web:
                timer = threading.Timer(80, w.process.kill)
                timer.start()
                stack.callback(timer.cancel)
        entries = prepare(pool[0], request, cfg)
        if against:
            opponents(pool[0], root, draws, request["seed"], window)
        field = entries + [dict(player=p) for p in against]

        def run(i):
            return [match(pool[i], field, a, b, draws, cfg, plugins) for a, b in jobs[i::count]]

        with ThreadPoolExecutor(count) as executor:
            pairs = sorted(
                (p for group in executor.map(run, range(count)) for p in group),
                key=lambda p: (p["a"], p["b"]),
            )
    files = [
        HERE / f
        for f in (
            "practice.py",
            "emerald_streak.py",
            "emerald_script.js",
            "p12_panel.py",
            "tournament_worker.js",
            "search_player.js",
            "generation_policy.js",
            "emerald_player.js",
            "tactical_retaliation.js",
            "plan_player.js",
            "policy_v2.js",
            "tournament_run.py",
        )
    ]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    hashes.update(
        {
            name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for name, path in plugins.items()
        }
    )
    summary = []
    for i in range(n):
        played = [p for p in pairs if i in (p["a"], p["b"])]
        summary.append(
            dict(
                wins=sum(p["wins"] if p["a"] == i else p["losses"] for p in played),
                battles=len(played) * 2 * len(draws),
            )
        )
    return dict(
        **cfg,
        against=against,
        window=window,
        summary=summary,
        seed=request["seed"],
        repeats=request["repeats"],
        entries=entries,
        pairs=pairs,
        draws=draws,
        compiled=compiled,
        code=hashes,
        pp="ordinary",
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("request", nargs="?", type=Path, help="JSON with entries, repeats and seed")
    cli.add_argument("--deps", type=Path, default=DEFAULT_DEPS)
    cli.add_argument("--game", choices=list(tournament.GAMES), default="emerald")
    cli.add_argument(
        "--against", action="append", help="Opponent program for fresh shared Tower teams"
    )
    cli.add_argument("--window", choices=("late", "all"), default="late")
    cli.add_argument(
        "--team", action="append", default=[], help="p80:N, tournament name or local file"
    )
    cli.add_argument(
        "--player", action="append", default=[], help="Cross each player with every team"
    )
    cli.add_argument(
        "--plugin", action="append", default=[], help="Trusted local JavaScript factory NAME=FILE"
    )
    cli.add_argument("--repeats", type=int, default=4)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--size", type=int, default=3)
    cli.add_argument("--level", type=int, default=50)
    cli.add_argument(
        "--repeat-items", action="store_true", help="Allow two teammates to hold the same item"
    )
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--out", type=Path, help="Write a new JSON report with sets, seeds and logs")
    cli.add_argument(
        "--enable-gallery",
        metavar="ORIGIN",
        help="Enable built-in practice on this registered mirror",
    )
    args = cli.parse_args()
    deps = args.deps.expanduser().resolve()
    if args.enable_gallery:
        if (
            not re.fullmatch(r"https://[a-z0-9.-]+(:[0-9]+)?", args.enable_gallery)
            or not (STORE / "current").is_file()
        ):
            cli.error("Use the registered private gallery's HTTPS origin")
        node = shutil.which("node")
        if not node:
            cli.error("Node is required")
        verified_inputs(deps)
        atomic(
            STORE / "practice.json",
            json.dumps(dict(origin=args.enable_gallery, node=node, deps=str(deps))).encode(),
        )
        return
    plugins = {}
    for binding in args.plugin:
        name, sep, path = binding.partition("=")
        if not sep or not re.fullmatch("[a-zA-Z0-9_-]+", name) or not Path(path).is_file():
            cli.error("Use --plugin NAME=FILE")
        plugins["local:" + name] = str(Path(path).resolve())
    if args.request:
        if args.team or args.player or args.against:
            cli.error("Supply a request or --team/--player flags")
        request = json.loads(args.request.read_bytes())
    else:
        teams = []
        for key in args.team:
            path = Path(key).expanduser()
            value = key
            if path.is_file():
                value = path.read_text()
                if path.suffix == ".json":
                    raw = json.loads(value)
                    value = raw["team"] if isinstance(raw, dict) else raw
            teams.append(value)
        request = dict(
            game=args.game,
            repeatItems=args.repeat_items or args.game in ("blue", "gold"),
            level=args.level,
            size=args.size,
            seed=args.seed,
            repeats=args.repeats,
            entries=[dict(team=t, player=p) for t in teams for p in (args.player or ["plan"])],
        )
        if args.against:
            request.update(against=args.against, window=args.window)
    try:
        result = simulate(request, deps, workers=args.workers, plugins=plugins)
    except (ValueError, RuntimeError) as exc:
        cli.error(str(exc))
    if args.out:
        with args.out.open("x") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
    print(result["game"], "singles ·", result["battles"], "battles · seed", result["seed"])
    for i, e in enumerate(result["entries"], 1):
        print(i, e["player"], " / ".join(m["species"] for m in e["team"]))
    for i, p in enumerate(result["against"], len(result["entries"]) + 1):
        print(i, p, "· shared Tower draws", result["window"])
    print("Pair   Wins by first   Wins by second   Draws   Turn limits   Fallbacks")
    for pair in result["pairs"]:
        print(
            f"{pair['a'] + 1}–{pair['b'] + 1} {pair['wins']:12} {pair['losses']:16} {pair['draws']:7} {pair['caps']:13} {sum(pair['fallbacks']):11}"
        )


if __name__ == "__main__":
    main()
