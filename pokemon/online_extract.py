"""Turn downloaded battle logs into three tables, keeping only what a battle showed.

python -m pokemon.online_extract [--match "Gen 3"] [--workers 4]

- battles: one row per battle side, with result, rating, source and what each Pokémon revealed.
- decisions: one row per side and turn: what both players could see, and the action taken.
- sets: each four-move set seen in full, with its items, uses, wins and different players.

Nothing is guessed. A move that another move called, a copied move or a swapped item is not
part of a set. Player names, nicknames and chat are dropped. A short code stands for a player.
"""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb

from pokemon.online import OUT

BLOCK = 4000
FROM = re.compile(r"\[from\] ?(?:(item|ability|move): ?)?([^|]*)")


def key(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def code(name):
    return hashlib.sha256(b"pokemon-online" + key(name).encode()).hexdigest()[:10]


def health(text):
    """Percent and status from `52/100 par`, `0 fnt` or `161/323`."""
    now, _, status = text.partition(" ")
    if now.startswith("0") and status == "fnt" or now == "0":
        return 0, "fnt"
    a, _, b = now.partition("/")
    try:
        return max(1, round(100 * float(a) / float(b or 100))), status
    except (ValueError, ZeroDivisionError):
        return None, status


class Mon:
    def __init__(self, species):
        self.species, self.moves, self.item, self.ability = species, [], None, None
        self.hp, self.status, self.swapped, self.copying = 100, "", False, False


def read(log):
    """One battle: (facts, decisions), or None for doubles, empty and unfinished logs."""
    names, mons, roster = {}, {"p1": {}, "p2": {}}, {"p1": [], "p2": []}
    size, active, rows = {"p1": 6, "p2": 6}, {}, []
    turn, chosen, before, won, forfeit, gen = 0, {}, {}, None, False, 0

    def close():
        for side, (kind, name) in chosen.items():
            rows.append((turn, side, *before[side], kind, name))

    for line in log.split("\n"):
        p = line.split("|")
        if len(p) < 3:
            continue
        what, who = p[1], p[2]
        if what == "player" and who in mons and len(p) > 3 and p[3]:
            names.setdefault(who, p[3])
        elif what == "gametype" and who != "singles":
            return None
        elif what == "gen":
            gen = int(who)
        elif what == "teamsize" and who in size:
            size[who] = int(p[3])
        elif what == "poke" and who in mons:
            roster[who].append(p[3].split(",")[0])
        elif what == "win":
            won = next((s for s, n in names.items() if key(n) == key(who)), None)
            if won is None:
                return None
        elif what == "tie":
            won = "tie"
        elif what == "-message" and "forfeit" in who:
            forfeit = True
        elif what == "turn":
            close()
            chosen, turn = {}, int(who)
            if len(active) < 2:
                return None
            for s, o in (("p1", "p2"), ("p2", "p1")):
                a, b = active[s], active[o]
                left = [size[x] - sum(m.hp == 0 for m in mons[x].values()) for x in (s, o)]
                before[s] = (a.species, a.hp, a.status, b.species, b.hp, b.status, *left)
        if not re.match(r"p[12][a-c]?: ", who):
            continue
        side, nick = who[:2], who.split(": ", 1)[1]
        note = FROM.search(line)
        by, cause = (note.group(1), note.group(2).strip()) if note else (None, None)
        if what in ("switch", "drag"):
            if len(p) < 5:
                return None
            species = p[3].split(",")[0]
            if side in active:
                active[side].copying = False
            mon = mons[side].setdefault((nick, species), Mon(species))
            fainted = side in active and active[side].hp == 0
            active[side] = mon
            mon.hp, mon.status = health(p[4])
            if what == "switch" and turn and side not in chosen and not fainted and not note:
                chosen[side] = ("switch", species)
            continue
        mon = active.get(side)
        if mon is None:
            continue
        # `[of]` names the owner when an item or ability acts on the other Pokémon. When it
        # heals or protects its owner, `[of]` names the other one.
        owner = mon
        of = re.search(r"\[of\] ?(p[12])", line)
        if of and what not in ("-heal", "-immune"):
            owner = active.get(of.group(1), mon)
        if cause == "Synchronize":
            # Old logs name the wrong Pokémon. It always acts on the other side.
            owner = active.get("p2" if side == "p1" else "p1", mon)
        if what == "move" and len(p) > 3:
            name, locked = p[3], cause and key(cause) == "lockedmove"
            called = note and not locked
            if turn and side not in chosen and not called:
                chosen[side] = ("locked" if locked else "move", name)
                own = not mon.copying and name not in ("Struggle", "Recharge")
                if own and name not in mon.moves:
                    mon.moves.append(name)
        elif what in ("-transform",) or what == "-start" and "Mimic" in line:
            # What it uses until it leaves may be copied.
            mon.copying = True
        elif what in ("-damage", "-heal", "-sethp") and len(p) > 3:
            mon.hp, status = health(p[3])
            if status or mon.hp == 0:
                mon.status = status
        elif what == "faint":
            mon.hp, mon.status = 0, "fnt"
        elif what == "-status" and len(p) > 3:
            mon.status = p[3]
        elif what == "-curestatus":
            mon.status = ""
        if what == "-enditem" and len(p) > 3:
            if not mon.swapped:
                mon.item, mon.swapped = mon.item or p[3], True
        elif what == "-item" and len(p) > 3:
            if not note and not mon.swapped:
                mon.item = mon.item or p[3]
            mon.swapped = mon.swapped or bool(note)
        elif by == "item" and not owner.swapped:
            owner.item = owner.item or cause
        if what == "-ability" and len(p) > 3 and not note and not mon.copying:
            mon.ability = mon.ability or p[3]
        elif cause == "Trace":
            # Some logs print the copied ability first.
            mon.ability = "Trace"
        elif by == "ability" and not owner.copying:
            owner.ability = owner.ability or cause
    close()
    if won is None or not turn or len(names) < 2:
        return None
    facts = {}
    for s in mons:
        facts[s] = dict(
            player=code(names[s]),
            result=0.5 if won == "tie" else float(won == s),
            size=size[s],
            roster=roster[s],
            mons=[
                dict(species=m.species, moves=sorted(m.moves), item=m.item, ability=m.ability)
                for m in mons[s].values()
            ],
        )
    return dict(gen=gen, turns=turn, forfeit=forfeit, sides=facts), rows


def block(job):
    source, start, folder = job
    con = duckdb.connect(config=dict(threads=1))
    if source.suffix == ".parquet":
        name = str(source).replace("[", "[[]")
        found = con.execute(
            "select id, log, uploadtime, rating from read_parquet(?, file_row_number = true) "
            "where file_row_number >= ? and file_row_number < ?",
            [name, start, start + BLOCK],
        ).fetchall()
    else:
        lines = [json.loads(x) for x in source.open()][start : start + BLOCK]
        found = [(d["id"], d["log"], d["uploadtime"], d.get("rating")) for d in lines]
    stem, tally = f"{hashlib.md5(str(source).encode()).hexdigest()[:8]}-{start:07}", Counter()
    with (folder / f"b-{stem}.jsonl").open("w") as b, (folder / f"d-{stem}.jsonl").open("w") as d:
        for name, log, when, rating in found:
            try:
                out = read(log or "")
            except (ValueError, IndexError, KeyError) as e:
                tally[f"error {type(e).__name__}"] += 1
                continue
            if out is None:
                tally["left out"] += 1
                continue
            tally["kept"] += 1
            facts, rows = out
            form = re.sub(r"-?\d+$", "", name)
            event, _, form = form.rpartition("-")
            shared = dict(battle=name, event=event, format=form, uploaded=when, rating=rating)
            shared |= {k: facts[k] for k in ("gen", "turns", "forfeit")}
            for s, x in facts["sides"].items():
                b.write(json.dumps(shared | dict(side=s) | x) + "\n")
            for r in rows:
                d.write(json.dumps([name, *r, facts["sides"][r[1]]["result"]]) + "\n")
    return source.name, tally


MON = "STRUCT(species VARCHAR, moves VARCHAR[], item VARCHAR, ability VARCHAR)[]"
BATTLE = dict(
    battle="VARCHAR", event="VARCHAR", format="VARCHAR", uploaded="BIGINT", rating="DOUBLE",
    gen="TINYINT", turns="SMALLINT", forfeit="BOOLEAN", side="VARCHAR", player="VARCHAR",
    result="FLOAT", size="TINYINT", roster="VARCHAR[]", mons=MON,
)  # fmt: skip
DECISION = dict(
    battle="VARCHAR", turn="SMALLINT", side="VARCHAR", own="VARCHAR", own_hp="TINYINT",
    own_status="VARCHAR", foe="VARCHAR", foe_hp="TINYINT", foe_status="VARCHAR",
    own_left="TINYINT", foe_left="TINYINT", kind="VARCHAR", action="VARCHAR", result="FLOAT",
)  # fmt: skip


def tables(folder, out):
    con = duckdb.connect(config=dict(threads=4, memory_limit="16GB", temp_directory=str(folder)))
    columns = ", ".join(f"{k}: '{v}'" for k, v in BATTLE.items())
    # A battle can be in more than one collection.
    con.execute(
        f"copy (select * from read_json('{folder}/b-*.jsonl', format='newline_delimited', "
        f"columns={{{columns}}}) qualify row_number() over (partition by battle, side) = 1 "
        f"order by gen, format, battle, side) "
        f"to '{out}/battles.parquet' (compression zstd)"
    )
    picked = ", ".join(f"cast(x->>{i} as {t}) as {n}" for i, (n, t) in enumerate(DECISION.items()))
    con.execute(
        f"copy (select distinct {picked} from (select json as x from "
        f"read_json_objects('{folder}/d-*.jsonl', format='newline_delimited'))) "
        f"to '{out}/decisions.parquet' (compression zstd)"
    )
    con.execute(
        f"copy (select gen, format, event = 'smogtours' as tournament, m.species, m.moves, "
        f"count(*) uses, round(avg(result), 4) wins, count(distinct player) players, "
        f"max(rating) best_rating, "
        f"histogram(m.item) items "
        f"from (select *, unnest(mons) m from '{out}/battles.parquet' "
        f"where format not like '%random%') where len(m.moves) = 4 "
        f"group by all order by gen, format, uses desc) to '{out}/sets.parquet' (compression zstd)"
    )
    return {
        n: con.execute(f"select count(*) from '{out}/{n}.parquet'").fetchone()
        for n in ("battles", "decisions", "sets")
    }


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--match", default="")
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--source", type=Path, default=OUT)
    a.add_argument("--out", type=Path, default=OUT / "Extracted")
    q = a.parse_args()
    q.out.mkdir(parents=True, exist_ok=True)
    folder, jobs = Path(tempfile.mkdtemp(prefix="online-")), []
    files = [
        *(q.source / "pokemon-showdown-replays").glob("*.parquet"),
        *(q.source / "Showdown-Small-Team-Logs").glob("*.jsonl"),
    ]
    for f in sorted(files):
        if "DOUBLES" in f.name or not re.search(q.match, f.name):
            continue
        if f.suffix == ".parquet":
            name = str(f).replace("[", "[[]")
            n = duckdb.execute("select count(*) from read_parquet(?)", [name]).fetchall()[0][0]
        else:
            n = sum(1 for _ in f.open())
        jobs += [(f, k, folder) for k in range(0, n, BLOCK)]
    tally = {}
    try:
        with ProcessPoolExecutor(q.workers) as pool:
            for name, t in pool.map(block, jobs):
                tally.setdefault(name, Counter()).update(t)
        counts = {k: v[0] for k, v in tables(folder, q.out).items() if v}
    finally:
        shutil.rmtree(folder)
    report = dict(rows=counts, files={k: dict(v) for k, v in tally.items()})
    (q.out / "SOURCE.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
