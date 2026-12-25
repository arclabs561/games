"""Put a program inside the look-ahead player and play it against today's look-ahead player.

python -m pokemon.evolve.inside build PROGRAM OUT | jobs OUT.jsonl MATCHUPS
"""

import json
import random
import sys
from pathlib import Path

from pokemon.evolve import battles


def build(program: Path, out: Path) -> None:
    """Copy the player code and add `fresh`: the same look-ahead, with `program` as its rule player."""
    out.mkdir(parents=True, exist_ok=True)
    source = battles.HERE.parent
    for f in [*source.glob("*.js"), *source.glob("*.json")]:
        (out / f.name).write_bytes(f.read_bytes())
    (out / "plan_fresh.js").write_bytes(program.read_bytes())
    search = (out / "search_player.js").read_text()
    assert search.count('require("./plan_player")') == 1
    (out / "search_fresh.js").write_text(search.replace('require("./plan_player")', 'require("./plan_fresh")'))
    worker = (out / "tournament_worker.js").read_text()
    for old, new in (
        ("const PLAYERS = {", 'const PLAYERS = {\n  fresh: q => require("./search_fresh").player(Battle, {pool: pool(q), seed: q.aiSeed ^ 0x5bd1e995, samples: 8}),'),
        ("mod: rules});", "mod: rules, debug: false});"),
    ):
        assert worker.count(old) == 1, old
        worker = worker.replace(old, new)
    (out / "tournament_worker.js").write_text(worker)


def jobs(count: int) -> list:
    out = []
    for game in battles.GAMES:
        teams, rng = battles.splits(game), random.Random(f"p121-inside-ai-{game}")
        for i, g in enumerate(battles.matchups(teams["test"], count, f"p121-inside-{game}")):
            ai = rng.getrandbits(32) if i % 2 == 0 else ai  # noqa: F821
            out.append(dict(job=[game, i // 2, i % 2], request=dict(job="play", rules=teams["rules"], turns=1000, choices="entrant",
                            player="fresh", rivalPlayer="search", aiSeed=ai, rivalAiSeed=ai ^ 0x55AA55AA, **g)))
    return sorted(out, key=lambda r: r["job"][1])


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        rows = jobs(int(sys.argv[3]))
        Path(sys.argv[2]).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(len(rows), "battles")
