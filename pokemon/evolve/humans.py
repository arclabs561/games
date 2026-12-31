"""What strong people choose, in the general terms that a player sees.

python -m pokemon.evolve.humans DATA SIMULATOR writes humans.json from the tables `battles` and `decisions` that were extracted
from recorded Showdown battles. `rows` then sets a program beside these people in the same situations.

Only battles with dealt teams count, so strong people do not differ by having better Pokémon. Both sides have two or
three left, as in our battles. Within a generation, the best tenth by rating is compared with the lower half on the same
Pokémon. The table holds shares only. Its source is the parsed replay data of Metamon (CC BY-NC 4.0).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from pokemon.evolve import battles

FILE = battles.HERE / "humans.json"
KINDS = ("switch", "attack", "heal", "boost", "use another move")
# The same situation twice: in the recorded battles, and in the state that a player gets.
SITUATIONS = {
    "in all positions": ("true", lambda s, me, foe: True),
    "both have over 90% HP": ("own_hp > 90 and foe_hp > 90", lambda s, me, foe: me["hp"] > 0.9 and foe["hp"] > 0.9),
    "yours has under half its HP": ("own_hp < 50", lambda s, me, foe: me["hp"] < 0.5),
    "the foe has under half its HP": ("foe_hp < 50", lambda s, me, foe: foe["hp"] < 0.5),
    "yours has a status": ("own_status <> ''", lambda s, me, foe: me["status"] not in ("none", "confusion")),
    "the foe has a status": ("foe_status <> ''", lambda s, me, foe: foe["status"] not in ("none", "confusion")),
    "you have fewer Pokémon left": ("own_left < foe_left", lambda s, me, foe: _left(s["mine"]) < _left(s["foes"]) + s["unseen"]),
    "you have more Pokémon left": ("own_left > foe_left", lambda s, me, foe: _left(s["mine"]) > _left(s["foes"]) + s["unseen"]),
}  # fmt: skip
SORT = """
const {Dex} = require(process.argv[1]), out = {};
for (const x of JSON.parse(require("fs").readFileSync(0))) {
  const m = Dex.moves.get(x), up = m.boosts && m.target === "self" && Object.values(m.boosts).some(v => v > 0);
  out[x] = m.category !== "Status" ? "attack" : m.heal || m.id === "rest" || m.id === "wish" ? "heal" : up || m.id === "bellydrum" ? "boost" : "use another move";
}
console.log(JSON.stringify(out));
"""


def _left(some: list[dict]) -> int:
    return sum(not x["fainted"] for x in some)


def kind(action: dict) -> str:
    """The same words as `kind` in worker.js."""
    if action["kind"] == "switch":
        return "switch"
    if action["attack"]:
        return "attack"
    if action["heal"]:
        return "heal"
    return "boost" if any(x > 0 for x in action["myStats"].values()) else "use another move"


def make(data: Path, simulator: Path) -> dict:
    import duckdb  # Only the one who makes the table needs it.

    db = duckdb.connect()
    db.execute("set threads = 3; set memory_limit = '3GB'")
    db.execute(f"""create table x as
        with b as (select battle, side, gen, rating from '{data}/battles.parquet' where format like 'gen%randombattle' and gen <= 4 and rating > 0),
        cut as (select gen, quantile_cont(rating, 0.5) low, quantile_cont(rating, 0.9) high from b group by gen)
        select d.*, gen, rating >= high as strong from '{data}/decisions.parquet' d join b using (battle, side) join cut using (gen)
        where (rating >= high or rating <= low) and own_left between 2 and 3 and foe_left between 2 and 3 and foe <> '' and kind in ('move', 'switch')""")  # fmt: skip
    moves = [r[0] for r in db.execute("select distinct action from x where kind = 'move'").fetchall()]  # fmt: skip
    found = subprocess.run(["node", "-e", SORT, str(simulator)], input=json.dumps(moves), capture_output=True, text=True, check=True)  # fmt: skip
    db.execute("create table m (action varchar, sort varchar)")
    db.executemany("insert into m values (?, ?)", list(json.loads(found.stdout).items()))
    db.execute("create table y as select x.* exclude kind, case when kind = 'switch' then kind else sort end as pick from x left join m using (action)")  # fmt: skip
    out = {}
    for text, (where, _) in SITUATIONS.items():
        parts = ", ".join(f"avg((pick = '{k}')::int) as k{n}" for n, k in enumerate(KINDS))
        # Each Pokémon counts as often in both groups. Choices in one battle hang together, so battles set the error.
        got = db.execute(f"""
            with g as (select gen, own, strong, {parts}, count(*) n, count(distinct battle || side) b from y where {where} group by gen, own, strong)
            select a.n, a.b, w.b, {", ".join(f"a.k{n}, w.k{n}" for n in range(len(KINDS)))}
            from g a join g w using (gen, own) where a.strong and not w.strong""").fetchnumpy()  # fmt: skip
        n, sb, wb, *k = (np.asarray(v, float) for v in got.values())
        share = n / n.sum()
        out[text] = {}
        for name, p, q in zip(KINDS, k[::2], k[1::2], strict=True):
            strong, weak = float(share @ p), float(share @ q)
            error = (strong * (1 - strong) * (share**2 / sb).sum() + weak * (1 - weak) * (share**2 / wb).sum()) ** 0.5  # fmt: skip
            out[text][name] = [round(strong, 3), round(weak, 3), round(float(error), 4)]
    return out


def rows(states: list[dict], picks: list[int], people: dict | None = None) -> str:
    """Where strong people clearly differ from weaker ones, and what the program does there."""
    people = people or json.loads(FILE.read_text())
    free = [(s, s["actions"][k]) for s, k in zip(states, picks, strict=True) if not s["forced"]]
    out = ["| situation | choice | strong people | weaker people | the program |", "|---|---|---|---|---|"]  # fmt: skip
    for text, shares in people.items():
        here = [
            kind(a) for s, a in free
            if SITUATIONS[text][1](s, s["mine"][s["active"]], s["foes"][s["foeActive"]])
        ]  # fmt: skip
        for name, (strong, weak, error) in shares.items():
            if abs(strong - weak) > max(0.02, 3 * error) and len(here) >= 20:
                own = here.count(name) / len(here)
                noise = (own * (1 - own) / len(here)) ** 0.5
                out.append(f"| {text} | {name} | {strong:.0%} | {weak:.0%} | {own:.0%} ± {noise:.0%} |")  # fmt: skip
    return "\n".join(out)


if __name__ == "__main__":
    os.nice(19)
    FILE.write_text(json.dumps(make(Path(sys.argv[1]), Path(sys.argv[2])), indent=1, ensure_ascii=False) + "\n")  # fmt: skip
