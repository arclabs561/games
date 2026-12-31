"""What every run of `entities.py` leaves behind, written as it goes. Each run has this list as its README.md.

To begin with:

README.md                         this list
story.md                          the run in words: who was born of whom and what is new in it, the finals, who lived on, and what came of each change
progress.jsonl                    a line per generation and island: how good players and teams are, also against teams that people built, how the players behave, how different
                                  they are, what changed, what the language model did, time and money, the settings, and alarms
run.json                          settings, seed, code version, and at the end the time, the tokens used and the settings that the islands ended with

About everyone together:

ratings.json                      how good each player and team is, all on one scale (log-odds, for teams 0 is the mean human team if those take part), from all matches of the run: an exam in passing, as nobody changes after its birth
mutations.json                    each change of a player, why it was made, in how many percent of the positions the child chooses otherwise, and how good it was beside its parents
genes.json                        each branch, Pokémon, item, ability, nature and move that more than one had: who carried it in each generation, how far they got, and how many
                                  dummy genes spread as far
winner.json                       where each branch and Pokémon of the current winner comes from, and its line of first parents
best.json                         with `human`, all teams that live at the end, the best first, by how many of their last battles with human teams they won. Take the teams of a run from here
tries.jsonl                       changes of programs that a language model tried before it handed one in, with what came of them. They count for nobody's life
meetings.jsonl                    who won when the islands met, and who moved where
exam.json                         wins against two fixed players at the end, with random teams and, under `_humans`, against teams that people built
critiques/2.md                    what a better language model says about the prompts, replies and changes up to then, and critiques/2-asked.md what it was shown

About one of them:

entities/7/player.js, entity.json its program, and its teams, parents, each difference taken or left, origins, and its life. `birth` has every step from parents to child:
                                  settings, coins, all players and teams that were made with what was expected of each, and both genomes after mating, tidying and change
entities/7/change.diff            what a language model changed in the program of its first parent

About one generation:

generations/2/choice-island0.json who lives on, who dies, and the chance of each to be the parent of a player, of a team, or of a pair
generations/2/matches.jsonl       each match with the results of all its battles
generations/2/sparring.json       of each team its battles against human ones: who led both, which team, by its place in the list, won, and the health left on its side less that on the other
generations/2/played.jsonl.gz     every battle of the generation: who had the player and the team on either side, won and health left for the first, and the question with both teams and
                                  the seed that plays it again. `python -m pokemon.evolve.arena replay RUN 2 LINE [BATTLE]` shows one turn by turn, counting from 0
generations/2/battles/*.json      the first battle of every final, of some other matches and of some against human teams (`sparring-`): every option with its facts and rating, the pick, and what happened
generations/2/written/            the questions for players that are code, and the answers
generations/2/blame/*.json        for a battle that a program did not win: what other actions would have come to, which were clearly better, and how the program rated all of them
generations/2/ideas/              the questions for branches, the answers, and what was read from them

What the players can see:

positions.json                    recorded positions, one in a line, in which every player is asked what it would do
walker.js                         the program that played the battles that they are from
facts.json                        what differs in them, the most telling first: the usual size, how often it is drawn, and how many bits it tells about what comes of an action
"""

import difflib
import gzip
import hashlib
import json
import subprocess
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pokemon.evolve import grow, talk

HERE = Path(__file__).resolve().parent


def dump(file: Path, data) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    # Whoever reads it meanwhile gets the old one or the new one, and never half of one.
    part = file.with_name(f".{file.name}.{threading.get_ident()}")
    part.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    part.replace(file)


def dump_lines(file: Path, rows: list[list]) -> None:
    """A list of lists with each thing on one line."""
    file.write_text("[" + ",\n\n".join("[" + ",\n".join(json.dumps(x) for x in row) + "]" for row in rows) + "]\n")  # fmt: skip


def latest(life: dict, before: int) -> float | None:
    """The last number of a life before that generation, as the dead can be parents. None for one that only played for a place at the beginning."""
    return next((life[g] for g in sorted(life, reverse=True) if g < before), None)


def code() -> str:
    """The commit that runs, with a + if files differ from it."""
    git = lambda *a: subprocess.run(["git", "-C", HERE, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731  # fmt: skip
    if not git("rev-parse", "HEAD"):
        # A copy outside of git is told by what is in it.
        files = [f.read_bytes() for f in sorted(HERE.iterdir()) if f.suffix in (".py", ".js")]
        return "files " + hashlib.sha256(b"".join(files)).hexdigest()[:12]
    return git("rev-parse", "--short", "HEAD") + ("+" if git("status", "--porcelain", "--", ".") else "")  # fmt: skip


# Stats and what stops a move, in the words that programs know.
STAGES = {"atk": "attack", "def": "defense", "spa": "specialAttack", "spd": "specialDefense", "spe": "speed"}  # fmt: skip
STOPPED = {"par": "paralysis", "slp": "sleep", "frz": "freeze", "flinch": "flinched", "recharge": "has to rest", "Focus Punch": "was hit first", "Attract": "in love", "nopp": "no uses left"}  # fmt: skip


def heirs(run: Path, settings: dict) -> list[tuple[str, dict]]:
    """Everybody who lives at the end of a run that was played by the same rules, the best first, each with where it is from."""
    old, now = json.loads((run / "run.json").read_text()), json.loads(json.dumps(settings))
    if differ := [k for k in ("games", "team", "rules") if old[k] != now[k]]:
        raise ValueError(f"{run} has other {', '.join(differ)}")
    marks = json.loads((run / "ratings.json").read_text())["entities"]
    some = [e for i in marks for e in [json.loads((run / f"entities/{i}/entity.json").read_text())] if e["died"] is None]  # fmt: skip
    some.sort(key=lambda e: (-round(sum(marks[str(e["id"])].values()), 2), e["id"]))
    return [(f"#{e['id']} of {run.name}", e) for e in some]


class Record:
    def __init__(self, out: Path, settings: dict):
        self.settings: dict
        self.out = out
        if (out / "run.json").exists():
            raise FileExistsError(f"{out} has a run already")
        out.mkdir(parents=True, exist_ok=True)
        self.settings, self.began = settings | {"code": code()}, time.time()
        (out / "README.md").write_text(f"```\n{__doc__}```\n")
        dump(out / "run.json", self.settings)

    def finish(self, **more) -> None:
        self.settings |= more
        dump(self.out / "run.json", self.settings)

    def tell(self, *lines: str) -> None:
        if not lines:
            return
        with (self.out / "story.md").open("a") as f:
            f.write("\n".join(lines) + "\n")

    def program(self, e: dict) -> Path:
        return self.out / "entities" / str(e["id"]) / "player.js"

    def generation(self, g: int | str) -> Path:
        return self.out / "generations" / str(g)

    def save(self, e: dict) -> None:
        dump(self.program(e).with_name("entity.json"), e)

    def birth(self, e: dict, old: list[dict]) -> None:
        """What a child has from whom, branch by branch and Pokémon by Pokémon."""
        written = e["tree"][0] == grow.CODE
        # A tree is shown in brackets with the origin of each branch, and a program as what is new beside its first parent.
        if not written:
            e["shown"] = grow.show(e["tree"])
            e["chunks"] = grow.chunks(e["tree"], {p["id"]: {*grow.branches(p["tree"])} for p in old})  # fmt: skip
        elif old and e.get("mutation", {}).get("kind") == "written":
            was = next(p for p in old if p["id"] == e["player_parents"][0])
            lines = [x[1].splitlines(keepends=True) for x in (was["tree"], e["tree"])]
            self.program(e).with_name("change.diff").write_text("".join(difflib.unified_diff(*lines, f"#{was['id']}", f"#{e['id']}")))  # ty: ignore[invalid-argument-type]  # fmt: skip
        e["members"] = {}
        for g, team in e["teams"].items():
            e["members"][g] = []
            for m in team:
                has = [(p["id"], q) for p in old for q in p["teams"][g] if q["species"] == m["species"]]  # fmt: skip
                same = [i for i, q in has if q == m]
                part = {"species": m["species"], "from": same or [i for i, _ in has]}
                if has and not same:
                    part["changed"] = {k: {"was": [q.get(k) for _, q in has], "now": v} for k, v in m.items() if any(q.get(k) != v for _, q in has)}  # fmt: skip
                e["members"][g].append(part)
        self.save(e)
        name = lambda some: " and ".join(f"#{i}" for i in some) or "nobody"  # noqa: E731
        self.tell("", f"### #{e['id']} is born" + (f" of {name(e['parents'])}" if old else ""), "", e["how"], "")  # fmt: skip
        if written:
            made = e.get("mutation", {})
            self.tell(*(f"- {k}: {made[k]}" for k in ("seen", "cause", "idea", "unless", "expect") if made.get(k)), *([f"- [its program](entities/{e['id']}/player.js)"] if made.get("change") or not old else []))  # fmt: skip
        else:
            self.tell("```", e["shown"], "```", "")
            if old:
                self.tell(*(f"- `{x['branch']}` {'from ' + name(x['of']) if x['of'] else 'is new'}" for x in e["chunks"] if x["of"] or "..." not in x["branch"]))  # fmt: skip
        for g, some in e["members"].items():
            for m, x in zip(e["teams"][g], some, strict=True):
                # Whoever comes from a parent as it is needs no line of its own.
                if x["from"] and not x.get("changed"):
                    continue
                changed = f", changed {', '.join(x['changed'])}" if x.get("changed") else ""
                self.tell(f"- {g}: {m['species']}, {'/'.join(m['moves'])}, {m['item'] or 'no item'}, {m['nature']}, from {name(x['from'])}{changed}")  # fmt: skip
            kept = [m for m in some if m["from"] and not m.get("changed")]
            if kept:
                self.tell(f"- {g}: as in {name(sorted({i for m in kept for i in m['from']}))}: {', '.join(m['species'] for m in kept)}")  # fmt: skip

    def matches(self, g: int | str, met: list[dict]) -> None:
        file = self.generation(g) / "matches.jsonl"
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("a") as f:
            f.writelines(json.dumps(x) + "\n" for x in met)

    def sparring(self, g: int, met: dict[int, list]) -> None:
        """Whom each met in `Arena.spar`. A human team has its number below 0."""
        file = self.generation(g) / "sparring.json"
        old = json.loads(file.read_text()) if file.exists() else {}
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("{" + ",\n".join(f'"{i}": {json.dumps(x)}' for i, x in (old | met).items()) + "}\n")  # fmt: skip

    def played(self, g: int | str, rows: list[dict]) -> None:
        """All that it takes to play these battles again: programs, teams with the order of their moves, and seeds. Teams repeat so much that packing makes them small."""
        file = self.generation(g) / "played.jsonl.gz"
        file.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(file, "at") as f:
            for x in rows:
                near = {
                    k: x["asked"][k].removeprefix(f"{self.out}/") for k in ("player", "against")
                }
                f.write(json.dumps(x | dict(asked=x["asked"] | near)) + "\n")

    def battle(self, g: int | str, name: str, facts: dict, turns: list) -> None:
        file = self.generation(g) / name
        file.parent.mkdir(parents=True, exist_ok=True)
        # One line per turn, so that a battle can be read and searched as text too.
        body = ",\n".join(json.dumps(t, ensure_ascii=False) for t in turns)
        file.write_text(json.dumps(facts, ensure_ascii=False)[:-1] + ', "turns": [\n' + body + "\n]}\n")  # fmt: skip

    def choice(self, g: int, island: int, stay: list[dict], order: list[dict], came, mates) -> None:
        """Who lives on, and in percent how likely each is the first parent of a player, of a team, and of a pair.

        `came` has the rounds won. The dead who can still be parents come last, if they have a chance worth mentioning.
        """
        chance = {k: dict(zip(mates.ids, (100 * x).round(1).tolist(), strict=True)) for k, x in mates.chances().items()}  # fmt: skip
        live = {e["id"] for e in order}
        dead: list[dict] = [dict(id=i, died=True, chance=x) for i in mates.ids if i not in live and max((x := {k: v[i] for k, v in chance.items()}).values()) >= 1]  # fmt: skip
        rows: list[dict] = [dict(id=e["id"], rounds=round(came.fit[e["id"]], 3), as_player=round(came.player[e["id"]], 3), as_team=round(came.team[e["id"]], 3), skill=e["skill"][g], power=e["power"][g],
                     chance={k: x[e["id"]] for k, x in chance.items()}, lives=n < len(stay)) for n, e in enumerate(order)]  # fmt: skip
        dump(self.generation(g) / f"choice-island{island}.json", rows + dead)
        self.tell("", "## Choice", "", "Player and team: how many percent of battles either would win against the average one here, the rest being equal.", "", "| entity | rounds won | player | team | chance as first parent of a player, a team, a pair, % | what becomes of it |", "|---|---|---|---|---|---|")  # fmt: skip
        self.tell(*(f"| #{r['id']} | {r['rounds']:.2f} | {r['skill']} | {r['power']} | {' / '.join(f'{x:.0f}' for x in r['chance'].values())} | {'lives on' if r['lives'] else 'dies'} |" for r in rows))  # fmt: skip
        self.tell(*(f"| #{r['id']} | | | | {' / '.join(f'{x:.0f}' for x in r['chance'].values())} | is dead, but can be a parent |" for r in dead))  # fmt: skip

    def question(self, name: str, asked: str, answer: str) -> None:
        """One conversation with a language model about a player. `name` is the generation and who it is for."""
        when, _, who = name.partition("/")
        folder = self.generation(when) / "written"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{who}-asked.md").write_text(asked)
        (folder / f"{who}-answer.md").write_text(answer)

    def ideas(self, g: int, name: str, asked: str, reply: str, ideas: list, faults: list) -> None:
        folder = self.generation(g) / "ideas"
        dump(folder / f"{name}ideas.json", dict(ideas=ideas, faults=faults))
        (folder / f"{name}asked.md").write_text(asked)
        (folder / f"{name}reply.md").write_text(reply)

    def critique(self, g: int, critic) -> None:
        """Let a language model judge the work of the one that writes branches, since the last critique."""
        since = max((int(f.stem) for f in (self.out / "critiques").glob("*[0-9].md")), default=-1)
        batch = []
        for k in range(since + 1, g + 1):
            for file in sorted((self.generation(k) / "ideas").glob("*asked.md")):
                name = file.name.removesuffix("asked.md")
                reply, ideas = (file.with_name(name + x).read_text() for x in ("reply.md", "ideas.json"))  # fmt: skip
                batch += [f"## Generation {k}, {name or 'the only place'}", "", f"<prompt>\n{file.read_text()}\n</prompt>", f"<reply>\n{reply}\n</reply>", f"<read_from_it>\n{ideas}</read_from_it>", ""]  # fmt: skip
        if not batch:
            return
        rows = json.loads((self.out / "mutations.json").read_text())
        keep = ("kind", "old", "new", "entity", "generation", "differs", "rounds", "parents_rounds", "plays", "parents_play", "generations_lived", "children")  # fmt: skip
        ideas, others = ([{k: r[k] for k in keep} for r in rows if (r["kind"] == "idea") == x and r["generation"] > since] for x in (True, False))  # fmt: skip
        batch += ["## What became of its branches", "", *map(json.dumps, ideas), "", "## Random changes in the same generations, to compare", "", *map(json.dumps, others[:40])]  # fmt: skip
        text = (HERE / "critic.md").read_text().replace("{batch}", "\n".join(batch))
        folder = self.out / "critiques"
        folder.mkdir(exist_ok=True)
        (folder / f"{g}-asked.md").write_text(text)
        try:
            (folder / f"{g}.md").write_text(critic(text) + "\n")
        except talk.NoReplyError as e:
            print("no critique:", e, flush=True)

    def met(self, some: list[dict], same: dict[int, int], lent: bool = False) -> dict[int, dict]:
        """Everybody that a player met so far: battles won and played, with its own team against theirs and in all, and the traces of those that it did not win.

        `some` are all entities that have it, and `same` gives the first entity with the same player for each.
        """
        ids = {e["id"] for e in some}
        out: dict = defaultdict(lambda: dict(won=0.0, played=0, own=0.0, owned=0, lost=[]))
        # Also those that it played as a guest after its death. With human teams in play, only the matches with those, as they decide who breeds.
        for g in sorted(int(f.parent.name) for f in self.out.glob("generations/[0-9]*/matches.jsonl") if f.parent.name.isdigit()):  # fmt: skip
            for m in map(json.loads, (self.generation(g) / "matches.jsonl").open()):
                if lent and m["blocks"][0]["first_team"] >= 0:
                    continue
                for me, foe in ((m["a"], m["b"]), (m["b"], m["a"])):
                    if me not in ids or foe in ids:
                        continue
                    x = out[same[foe]]
                    for block in m["blocks"]:
                        mine, theirs = ("first", "second") if block["first"] == me else ("second", "first")  # fmt: skip
                        won = sum(b[0] if mine == "first" else 1 - b[0] for b in block["battles"])
                        x["won"], x["played"] = x["won"] + won, x["played"] + len(block["battles"])
                        # With dealt teams nobody has its own.
                        if block[f"{mine}_team"] == me and block[f"{theirs}_team"] == foe:
                            x["own"], x["owned"] = x["own"] + won, x["owned"] + len(block["battles"])  # fmt: skip
                    # The first battle is the one in the trace. A draw is no win either, whoever had the first seat.
                    came = m["blocks"][0]["battles"][0][0]
                    if m["battle"] and (came if m["blocks"][0]["first"] == me else 1 - came) < 1:
                        x["lost"].append((self.generation(g) / m["battle"], me))
        return dict(out)

    @staticmethod
    def told(file: Path, me: int, most: int = 40, only: dict[int, dict[int, str]] | None = None) -> str:  # fmt: skip
        """A battle turn by turn for the program that played it: what it could do, what it did, and what came of it. No names, as it may not use any.

        With `only`, just the choices with these numbers, each with notes to its actions by their place, and a line for the turns between."""
        b = json.loads(file.read_text())
        ours = "a" if b["a"] == me else "b"
        # Events have names, and a program knows places. Ours are in every choice, theirs whenever one is in front.
        places: dict = {"ours": {}, "theirs": {}}
        for c in (c for t in b["turns"] for c in t["choices"] if c["side"] == ours):
            for who, name in zip(places, c["names"], strict=True):
                if c[who]:
                    places[who][name] = c[who]["place"]
            places["ours"] |= {o["switch"]: o["to"] for o in c["options"] if "switch" in o}

        def say(o: dict) -> str:
            hidden = ("move", "switch", "picked", "rated", "place", "repeats")
            some = ", ".join(f"{k} {json.dumps(v).replace(chr(34), '') if isinstance(v, dict | list | bool) else v}" for k, v in o.items() if k not in hidden)  # fmt: skip
            return f"{'switch' if 'switch' in o else 'move'} ({some})"

        def event(x: dict) -> str | None:
            who = "ours" if x.get("side") == ours else "theirs"
            place = places[who].get(x.get("pokemon"))
            name = who.capitalize() + ("" if place is None else f" {place}")
            if x["what"] in ("damage", "heal") and x.get("was") is not None:
                return f"{name} {x['was']} -> {x['health']}%{' (no hit)' if x['what'] == 'damage' and x.get('cause') else ''}."  # fmt: skip
            if x["what"] in ("boost", "unboost"):
                return f"{name} {STAGES.get(x['stat'], x['stat'])} {x['by']:+}."
            more = {"switch": "comes in", "drag": "is forced in", "faint": "faints", "miss": "misses", "crit": "takes a critical hit", "status": f"gets {x.get('status')}", "curestatus": "loses its status", "fail": "is where a move fails"}  # fmt: skip
            if x["what"] == "cant":
                return f"{name} cannot move ({STOPPED.get(x.get('why'), 'something stops it')})."
            return f"{name} {more[x['what']]}." if x["what"] in more else None

        out, count, skipped = [], -1, []
        # The health of each that has been in front, in percent. All others are well.
        health: dict = {"ours": {}, "theirs": {}}
        whole = lambda: {who: len(b["teams"][ours]) + sum(x - 100 for x in some.values()) / 100 for who, some in health.items()} if only is not None else {}  # noqa: E731  # fmt: skip

        def passed() -> None:
            """The turns that are left out, on one line."""
            if skipped:
                (first, was, *_), (last, _, now, _) = skipped[0], skipped[-1]
                sums = ", ".join(f"{who} {was[who]:.1f} -> {now[who]:.1f}" for who in health)
                fainted = " ".join(x for *_, some in skipped for x in some)
                out.append(f"Turn{'' if first == last else 's'} {first}{'' if first == last else f' to {last}'}: health {sums}. {fainted}".strip())  # fmt: skip
                skipped.clear()

        for t in b["turns"][: None if only is not None else most]:
            words, done = [], 0
            told = [count + 1 + k for k in range(sum(c["side"] == ours for c in t["choices"]))]
            count, was = count + len(told), whole()
            for x in t["events"]:
                # Whoever makes itself faint takes no damage before.
                if x["what"] == "faint" or x.get("health") is not None:
                    health["ours" if x["side"] == ours else "theirs"][x["pokemon"]] = x.get("health", 0)  # fmt: skip
            if only is not None and not only.keys() & {*told}:
                if t["turn"]:
                    skipped.append((t["turn"], was, whole(), [event(x) for x in t["events"] if x["what"] == "faint"]))  # fmt: skip
                continue
            passed()
            # Of two choices at the same time ours comes first, or it would look as if we knew theirs.
            for c in sorted(t["choices"], key=lambda c: (c["at"], c["side"] != ours)):
                words += [event(x) for x in t["events"][done : c["at"]]]
                done = c["at"]
                (did,) = [k for k, o in enumerate(c["options"]) if o.get("picked")] or [None]
                if c["side"] == ours:
                    number = told.pop(0)
                    if only is not None and number not in only:
                        words += [f"You choose: {say(c['options'][did])}."] if did is not None else []  # fmt: skip
                        continue
                    notes = (only or {}).get(number, {})
                    front = "" if c["forced"] else f"Ours in front: {c['ours']['place']} {say(c['ours'])[5:]}. Theirs: {c['theirs']['place']} {say(c['theirs'])[5:]}.{' Also: ' + say(c['field'])[6:-1] + '.' if c['field'] else ''}\n"  # fmt: skip
                    words.append(f"{front}{'You had to send one in' if c['forced'] else 'You could'}:\n" + "\n".join(f"  {k} {say(o)}{'  <- you chose this' if k == did else ''}{notes.get(k, '')}" for k, o in enumerate(c["options"])) + "\n")  # fmt: skip
                elif did is not None:
                    o = c["options"][did]
                    words.append("They switch." if "switch" in o else f"They choose: {say(o)}.")
            words += [event(x) for x in t["events"][done:]]
            if t["choices"]:
                text = " ".join(x for x in words if x).replace("\n ", "\n")
                out.append(f"{'Before turn 1' if not t['turn'] else 'Turn ' + str(t['turn'])}. {text}")  # fmt: skip
        passed()
        return "\n".join(out)

    def lost(self, e: dict, g: int, most: int = 8) -> str:
        """The choices worth a look in a battle that an entity lost with its own team, without any names."""
        for m in map(json.loads, (self.generation(g) / "matches.jsonl").open()):
            first = m["blocks"][0]
            side = {first["first"]: "a", first["second"]: "b"}.get(e["id"])
            if (
                not side
                or not m["battle"]
                or first[f"{'first' if side == 'a' else 'second'}_team"] != e["id"]
            ):
                continue
            b = json.loads((self.generation(g) / m["battle"]).read_text())
            if b.get("won") != (0 if side == "a" else 1):
                continue
            some = [(t["turn"], c) for t in b["turns"] for c in t["choices"] if c["side"] == side]
            some = [x for x in some if x[1].get("notes")] or some
            out = []
            for turn, c in some[:most]:
                out.append(f"Turn {turn}{' (' + ', '.join(c['notes']) + ')' if c.get('notes') else ''}:")  # fmt: skip
                for n, o in enumerate(c["options"]):
                    facts = ", ".join(f"{k} {v}" for k, v in o.items() if k not in ("move", "switch", "picked", "rated"))  # fmt: skip
                    out.append(f"- {'move' if 'move' in o else 'switch'} {n + 1}{': ' + facts if facts else ''}, rated {o.get('rated')}{', taken' if o.get('picked') else ''}")  # fmt: skip
            return "\n".join(out)
        return "It lost none of those that were written down."

    def meeting(self, g: int, places: list[dict], moves: list[dict], sets: list[dict]) -> None:
        with (self.out / "meetings.jsonl").open("a") as f:
            f.write(json.dumps(dict(generation=g, places=places, moves=moves, settings=sets)) + "\n")  # fmt: skip
        self.tell("", *(f"- island {x['island']}, {x['role']}: #{x['entity']} won {x['rounds']} rounds" for x in places), *(f"- #{x['entity']} moves from island {x['of']} to {x['to']}" for x in moves))  # fmt: skip

    def genes(self, everyone: list[dict]) -> None:
        """Whether selection finds the good ones: a gene that helps gets its carriers further, and has more of them later."""
        found: dict = {k: defaultdict(dict) for k in ("branches", "pokemon", "parts")}
        spread_: dict = {}
        last = max(g for e in everyone for g in e["fit"])
        for g in range(last + 1):
            live = [e for e in everyone if g in e["fit"]]
            has: dict = {k: defaultdict(list) for k in found}
            for e in live:
                for x in (b for b in grow.branches(e["tree"]) if b[0] == "("):
                    has["branches"][x].append(e)
                for x in {f"{game}: {m['species']}" for game, t in e["teams"].items() for m in t}:
                    has["pokemon"][x].append(e)
                for x in {
                    f"{game}: {k} {v}"
                    for game, t in e["teams"].items()
                    for m in t
                    for k, v in (
                        *((k, m[k] or "none") for k in ("item", "ability", "nature")),
                        *(("move", x) for x in m["moves"]),
                    )
                }:
                    has["parts"][x].append(e)
            # How many a dummy gene reaches that began before now. A gene that helps should reach more.
            spread_[g] = {k: np.array([*Counter(x for e in live for x in e["dummies"][k]).values()]) for k in ("player", "team")}  # fmt: skip
            for kind, some in has.items():
                for x, carriers in some.items():
                    rest = [e["fit"][g] for e in live if e not in carriers]
                    found[kind][x][g] = {"carriers": [e["id"] for e in carriers], "rounds": round(float(np.mean([e["fit"][g] for e in carriers])), 2),
                                         "others": round(float(np.mean(rest)), 2) if rest else None,
                                         "dummies_as_far": round(float(np.mean(spread_[g]["player" if kind == "branches" else "team"] >= len(carriers))), 2)}  # fmt: skip
        spread = lambda seen: (-max(map(int, seen)), -len(seen[max(seen)]["carriers"]))  # noqa: E731
        dump(self.out / "genes.json", {k: [{"gene": x, "generations": seen} for x, seen in sorted(v.items(), key=lambda y: (*spread(y[1]), y[0])) if max(len(s["carriers"]) for s in seen.values()) > 1] for k, v in found.items()})  # fmt: skip

    @staticmethod
    def agree(live: list[dict], g: int, tried: str, mark: str) -> float | None:
        rows = [(x["expected"], np.log(max(e[mark][g], 0.1) / max(100 - e[mark][g], 0.1))) for e in live if e["born"] == g and tried in e["birth"] for x in e["birth"][tried] if x["took"] and "expected" in x]  # fmt: skip
        x, y = np.array(rows).T if rows else (np.zeros(1), np.zeros(1))
        return (
            round(float(np.corrcoef(x, y)[0, 1]), 2)
            if len(rows) > 4 and x.std() and y.std()
            else None
        )

    def progress(self, g: int, island: int, live: list[dict], met: list[dict], settings: dict, guests: dict, different: int) -> dict:  # fmt: skip
        """What the tournament of an island tells. `line` adds the rest and writes it."""
        did = sum((Counter(e["habits"].get(g, {})) for e in live), Counter())
        of = lambda k, whole: round(100 * did[k] / max(1, did[whole]))  # noqa: E731
        shares = [np.mean([b[0] if x["first"] == m["a"] else 1 - b[0] for x in m["blocks"] for b in x["battles"]]) for m in met]  # fmt: skip
        lived = [e for e in live if g - 1 in e["fit"]]
        kinds = Counter(m["species"] for e in live for t in e["teams"].values() for m in t)
        new = [e for e in live if e["born"] == g and e["parents"] and (len(e["player_parents"]) > 1 or e["mutation"]["kind"] != "none")]  # fmt: skip
        return {
            "generation": g,
            "island": island,
            "furthest": max(live, key=lambda e: e["fit"][g])["id"],
            # Shares in percent of the choices with more than one option, in the replayed battles.
            "choices": {k: of(k, "choices") for k in ("attack", "other", "switch", "hardest", "undecided")},
            "missed_knockouts": of("missedKnockout", "couldKnockout"),
            # Champions of the past among them, with the rounds they won as players. Below the mean of the others, the island is better than its past.
            "guests": guests,
            "mean_rounds": round(float(np.mean([e["fit"][g] for e in live])), 2),
            # Of the matches: how many one side won with at least 80% of the battles, how many nobody won, how many had a battle replayed, and how many of those were stopped.
            "matches": {"all": len(met), "clear": int(sum(abs(x - 0.5) >= 0.3 for x in shares)), "even": sum(m["even"] for m in met), "replayed": sum(m["battle"] is not None for m in met), "stopped": sum((m["turns"] or 0) >= self.settings["TURNS"] for m in met)},
            # Those that lived on, with their fitness before and now. If the two have nothing in common, it is luck that chooses.
            "lived_on": {e["id"]: [round(e["fit"][g - 1], 2), round(e["fit"][g], 2)] for e in lived},
            "blocks_per_player": round(float(np.mean([grow.size(e["tree"]) for e in live])), 1),
            # Players that choose differently somewhere in the recorded positions, whatever their code.
            "different_players": different,
            # Of the children whose player is meant to be new, how many there are, and how many choose exactly like a parent.
            "new_players": len(new),
            "like_a_parent": sum(0 in e["differs"].values() for e in new),
            # In percent of all places, those of the six commonest Pokémon. At 100 all teams are the same.
            "six_commonest_fill": round(100 * sum(n for _, n in kinds.most_common(6)) / kinds.total()),
            "different_pokemon": len(kinds),
            "changes": dict(Counter(e["mutation"]["kind"] if e["mutation"]["kind"] != "none" else "team" if e["team_mutation"] else "none" for e in live if e["born"] == g and "mutation" in e and "copy_of" not in e["birth"])),
            # How well the forecast at birth agrees with the strength that the children then showed: 1 is perfect, 0 is a guess.
            "forecast": {k: self.agree(live, g, tried, mark) for k, tried, mark in (("player", "players_tried", "skill"), ("team", "teams_tried", "power"))},
            "settings": dict(settings),
        }  # fmt: skip

    def line(self, row: dict, live: list[dict], ratings: tuple[dict, dict], humans: dict[str, list[float]], **more) -> None:  # fmt: skip
        """The line of an island in `progress.jsonl`, and what came of the changes that were tried for the first time."""
        g, (player, team) = row["generation"], ratings
        # Log-odds for the mean and the best of each kind, from the battles up to now. To compare generations take `ratings.json`, where later battles have told more of the early ones.
        row |= {k: dict(mean=round(float(np.mean(x)), 2), best=round(max(x), 2)) for k, x in (("players", [player[e["id"]] for e in live]), ("teams", [team[e["id"]] for e in live]))}  # fmt: skip
        # Only to see how far the teams are. Nobody's life or birth depends on it.
        row["teams_beat_humans"] = {k: dict(mean=round(100 * float(np.mean(x)), 1), best=round(100 * max(x), 1)) for k, x in humans.items()}  # fmt: skip
        row |= more | {"seconds": round(time.time() - self.began)}
        with (self.out / "progress.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        came = []
        for e in (e for e in live if e["born"] == g and e.get("mutation", {}).get("change")):
            old = float(np.mean([player[i] for i in e["player_parents"] if i in player] or [0]))
            came.append(f"- #{e['id']} would win {100 / (1 + np.exp(old - player[e['id']])):.0f}% against its parents' mean, and chooses otherwise in {' and '.join(f'{x:.0f}%' for x in e['differs'].values())} of positions: {e['mutation']['change']}")  # fmt: skip
        if came:
            self.tell("", "## What came of the changes", "", *came)

    def ratings(self, everyone: list[dict], skill: dict, power: dict) -> None:
        """Log-odds of a win: with 1 more, an even battle is won in 73 of 100 cases. Survivors and guests tie the generations together, meetings the islands."""
        means = {}
        for g in sorted({g for e in everyone for g in e["fit"]}):
            live = [e["id"] for e in everyone if g in e["fit"]]
            means[g] = {k: round(float(np.mean([x[i] for i in live])), 2) for k, x in (("player", skill), ("team", power))}  # fmt: skip
        dump(self.out / "ratings.json", dict(generations=means, entities={i: dict(player=round(skill[i], 2), team=round(power[i], 2)) for i in sorted(skill)}))  # fmt: skip

    def mutations(self, everyone: list[dict], player: dict) -> None:
        last = max(g for e in everyone for g in e["fit"])
        now = Counter(b for e in everyone if last in e["fit"] for b in grow.branches(e["tree"]))
        rows = []
        for e in everyone:
            if e.get("mutation", {}).get("kind", "none") == "none" or not e["fit"]:
                continue
            b, old = e["born"], [everyone[i] for i in e["player_parents"]]
            # A program is no branch that others could have, and what is new in it is in its `change.diff`.
            what = {k: v for k, v in e["mutation"].items() if e["mutation"]["kind"] != "written" or k not in ("old", "new")}  # fmt: skip
            rows.append(what | dict(
                entity=e["id"], generation=b, differs=[*e["differs"].values()], rounds=e["fit"][b], parents_rounds=[latest(p["fit"], b) for p in old],
                plays=e["skill"][b], parents_play=[latest(p["skill"], b) for p in old], generations_lived=len(e["fit"]), children=len(e["children"]),
                # On the scale of the whole run, unlike the numbers above.
                rating=round(player[e["id"]], 2), parents_rating=[round(player[p["id"]], 2) if p["id"] in player else None for p in old],
                carriers_now=now[e["mutation"]["new"]]))  # fmt: skip
        dump(self.out / "mutations.json", rows)

    def best(self, leader: dict, order: list[dict], won: dict[int, float]) -> None:
        """The living teams at the end, the best first."""
        dump(self.out / "best.json", dict(led_by=leader["id"], teams=[dict(entity=e["id"], won=won[e["id"]], teams=e["teams"]) for e in order]))  # fmt: skip

    def winner(self, g: int, everyone: list[dict], e: dict) -> None:
        """Where `e`, the best of the main islands, has everything from: the largest branches that were there before, with the first who had them."""
        written = e["tree"][0] == grow.CODE
        before = {} if written else {x["id"]: {*grow.branches(x["tree"])} for x in everyone[: e["id"]]}  # fmt: skip
        players = []
        for c in [] if written else grow.chunks(e["tree"], before):
            first = everyone[c["of"][0]] if c["of"] else e
            source = first["mutation"]["kind"] if "mutation" in first else "random start"
            players.append(dict(branch=c["branch"], entity=first["id"], generation=first["born"], source=source))  # fmt: skip
        members = {}
        for game, team in e["teams"].items():
            members[game] = []
            for m in team:
                first = next(x for x in everyone if m["species"] in [y["species"] for y in x["teams"][game]])  # fmt: skip
                same = next(x for x in everyone if m in x["teams"][game])
                members[game].append(dict(species=m["species"], first=first["id"], as_it_is=same["id"], generation=same["born"]))  # fmt: skip
        line, x = [], e
        while True:
            line.append({k: x[k] for k in ("id", "born", "how", "shown", "fit", "skill", "power") if k in x})  # fmt: skip
            if not x["parents"]:
                break
            x = everyone[x["parents"][0]]
        dump(self.out / "winner.json", dict(entity=e["id"], generation=g, player=f"entities/{e['id']}/player.js" if written else e["shown"], branches=players, members=members, first_parents=line))  # fmt: skip
