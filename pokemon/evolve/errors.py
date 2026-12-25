"""Where does a program lose? python -m pokemon.evolve.errors PROGRAM.js CODE_DIR OUT.jsonl COUNT [LABEL]"""

import json
import os
import random
import sys
from pathlib import Path

from pokemon.evolve import battles

WITHIN, GUESSES = 40, 48


def prepare(program: Path, code: Path) -> battles.Workers:
    battles.lesson_code(program, code)
    (code / "regret.js").write_bytes((battles.HERE / "regret.js").read_bytes())
    worker = code / "tournament_worker.js"
    text, old = worker.read_text(), "const jobs = {lessons,"
    assert text.count(old) == 1
    worker.write_text(
        text.replace(
            old,
            'const regret = q => require("./regret")({play, stream}, q);\nconst jobs = {regret, lessons,',
        )
    )
    workers = battles.Workers(code)
    workers.command[-3:] = [str(worker), str(battles.DEPS / "showdown/dist/sim")]
    return workers


def main() -> None:
    program, code, out, count = (Path(x) for x in sys.argv[1:5])
    label = (sys.argv[5:] or ["regret"])[0]
    workers, asked = prepare(program, code), []
    for game in battles.GAMES:
        t, rng = battles.splits(game), random.Random(f"{label}-{game}")
        for g in battles.matchups(t["train"], int(str(count)) // 2, f"{label}-{game}"):
            asked.append(
                dict(job="regret", rules=t["rules"], turns=300, game=game, within=WITHIN, guesses=GUESSES,
                     aiSeed=rng.getrandbits(32), rivalAiSeed=rng.getrandbits(32), pick=rng.getrandbits(32), **g)
            )  # fmt: skip
    replies = workers.ask(asked)
    with out.open("a") as f:
        for q, r in zip(asked, replies, strict=True):
            f.write(
                json.dumps(
                    dict(game=q["game"], cpu=r.get("cpu"), **(r.get("ok") or {"error": r["error"]}))
                )
                + "\n"
            )


if __name__ == "__main__":
    os.nice(19)
    main()
