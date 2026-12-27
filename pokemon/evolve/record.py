"""The trace that every run of `entities.py` leaves behind, written as it goes.

run.json                      settings, seed, code version, and at the end the time and the tokens used
story.md                      the whole run in words
    progress.jsonl                a line per generation: how the players behave, how different they are, what changed in the children
    winner.json                   where each rule and Pokémon of the current winner comes from, and its line of mothers
    mutations.json                each mutation with how far its child got, against its parents, and whether anyone still has it
genes.json                    each rule and each Pokémon: who carried it in each generation, and how far they got compared with the rest
exam.json                     wins against a fixed player at the end
entities/7/player.js          its program
entities/7/entity.json        its teams, parents, each gene taken or left, mutation, origins, and its life: rounds won, habits, children, death
generations/2/choice.json     who lives on, who dies, and the chance of each to be a parent
generations/2/matches.jsonl   each match with the results of all its battles
generations/2/battles/*.json  the first battle of each match: every option, its rating, the pick, and what happened
generations/2/ideas/          the question to a language model, its answer, and the ideas read from it
"""

import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def dump(file: Path, data) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def code() -> str:
    """The commit that runs, with a + if files differ from it."""
    git = lambda *a: subprocess.run(["git", "-C", HERE, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731  # fmt: skip
    return git("rev-parse", "--short", "HEAD") + ("+" if git("status", "--porcelain", "--", ".") else "")  # fmt: skip


class Record:
    def __init__(self, out: Path, frame: str, settings: dict):
        self.out, self.frame = out, {x.strip() for x in frame.split("\n")}
        if (out / "run.json").exists():
            raise FileExistsError(f"{out} has a run already")
        out.mkdir(parents=True, exist_ok=True)
        self.settings = settings | {"code": code()}
        dump(out / "run.json", self.settings)

    def finish(self, **more) -> None:
        self.settings |= more
        dump(self.out / "run.json", self.settings)

    def tell(self, *lines: str) -> None:
        with (self.out / "story.md").open("a") as f:
            f.write("\n".join(lines) + "\n")

    def program(self, e: dict) -> Path:
        return self.out / "entities" / str(e["id"]) / "player.js"

    def generation(self, g: int) -> Path:
        return self.out / "generations" / str(g)

    def rules(self, e: dict) -> list[str]:
        """The lines of a program that are not in every program."""
        lines = (x.strip() for x in self.program(e).read_text().split("\n"))
        return [x for x in lines if x and x not in self.frame]

    def save(self, e: dict) -> None:
        dump(self.program(e).with_name("entity.json"), e)

    def birth(self, e: dict, old: list[dict]) -> None:
        """What a child has from whom, rule by rule and Pokémon by Pokémon."""
        lines = [set(self.rules(p)) for p in old]
        e["rules"] = [{"rule": x, "from": [p["id"] for p, some in zip(old, lines, strict=True) if x in some]} for x in self.rules(e)]  # fmt: skip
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
        self.tell(*(f"- `{x['rule']}` from {name(x['from'])}" for x in e["rules"]))
        for g, some in e["members"].items():
            for m, x in zip(e["teams"][g], some, strict=True):
                changed = f", changed {', '.join(x['changed'])}" if x.get("changed") else ""
                self.tell(f"- {g}: {m['species']}, {'/'.join(m['moves'])}, {m['item'] or 'no item'}, {m['nature']}, from {name(x['from'])}{changed}")  # fmt: skip

    def matches(self, g: int, met: list[dict]) -> None:
        file = self.generation(g) / "matches.jsonl"
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("a") as f:
            f.writelines(json.dumps(x) + "\n" for x in met)

    def battle(self, g: int, name: str, facts: dict, turns: list) -> None:
        file = self.generation(g) / name
        file.parent.mkdir(parents=True, exist_ok=True)
        # One line per turn, so that a battle can be read and searched as text too.
        body = ",\n".join(json.dumps(t, ensure_ascii=False) for t in turns)
        file.write_text(json.dumps(facts, ensure_ascii=False)[:-1] + ', "turns": [\n' + body + "\n]}\n")  # fmt: skip

    def choice(self, g: int, rows: list[dict]) -> None:
        dump(self.generation(g) / "choice.json", rows)
        self.tell("", "## Choice", "", "| entity | rounds won | plays, % | team, % | chance as first parent, % | what becomes of it |", "|---|---|---|---|---|---|")  # fmt: skip
        self.tell(*(f"| #{r['id']} | {r['rounds']:.2f} | {r['skill']} | {r['power']} | {r['chance']:.0f} | {'lives on' if r['lives'] else 'dies'} |" for r in rows))  # fmt: skip

    def ideas(self, g: int, asked: str, reply: str, ideas: list[dict]) -> None:
        folder = self.generation(g) / "ideas"
        dump(folder / "ideas.json", ideas)
        (folder / "asked.md").write_text(asked)
        (folder / "reply.md").write_text(reply)

    def genes(self, everyone: list[dict]) -> None:
        """Whether selection finds the good ones: a gene that helps gets its carriers further, and has more of them later."""
        found: dict = {"rules": defaultdict(dict), "pokemon": defaultdict(dict)}
        last = max(g for e in everyone for g in e["fit"])
        for g in range(last + 1):
            live = [e for e in everyone if g in e["fit"]]
            has: dict = {"rules": defaultdict(list), "pokemon": defaultdict(list)}
            for e in live:
                for x in {r["rule"] for r in e["rules"]}:
                    has["rules"][x].append(e)
                for x in {f"{game}: {m['species']}" for game, t in e["teams"].items() for m in t}:
                    has["pokemon"][x].append(e)
            for kind, some in has.items():
                for x, carriers in some.items():
                    rest = [e["fit"][g] for e in live if e not in carriers]
                    found[kind][x][g] = {"carriers": [e["id"] for e in carriers], "rounds": round(float(np.mean([e["fit"][g] for e in carriers])), 2),
                                         "others": round(float(np.mean(rest)), 2) if rest else None}  # fmt: skip
        spread = lambda seen: (-max(map(int, seen)), -len(seen[max(seen)]["carriers"]))  # noqa: E731
        dump(self.out / "genes.json", {k: [{"gene": x, "generations": seen} for x, seen in sorted(v.items(), key=lambda y: spread(y[1]))] for k, v in found.items()})  # fmt: skip

    def progress(self, g: int, everyone: list[dict]) -> None:
        live = [e for e in everyone if g in e["fit"]]
        did = sum((Counter(e["habits"].get(g, {})) for e in live), Counter())
        of = lambda k, whole: round(100 * did[k] / max(1, did[whole]))  # noqa: E731
        sizes = [len(e["rules"]) for e in live]
        row = {
            "generation": g,
            "furthest": max(live, key=lambda e: e["fit"][g])["id"],
            # Shares in percent of the choices with more than one option, in the replayed battles.
            "choices": {k: of(k, "choices") for k in ("attack", "other", "switch", "hardest", "undecided")},
            "missed_knockouts": of("missedKnockout", "couldKnockout"),
            "different_rules": len({r["rule"] for e in live for r in e["rules"]}),
            "rules_per_player": round(float(np.mean(sizes)), 1),
            "different_pokemon": len({m["species"] for e in live for t in e["teams"].values() for m in t}),
            "mutations": dict(Counter(e["mutation"]["kind"] for e in live if e["born"] == g and "mutation" in e)),
        }  # fmt: skip
        with (self.out / "progress.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    def mutations(self, everyone: list[dict]) -> None:
        last = max(g for e in everyone for g in e["fit"])
        now = {r["rule"] for e in everyone if last in e["fit"] for r in e["rules"]}
        rows = []
        for e in everyone:
            if e.get("mutation", {}).get("kind", "none") == "none" or not e["fit"]:
                continue
            b, old = e["born"], [everyone[i] for i in e["parents"]]
            new = [r["rule"] for r in e["rules"] if not r["from"]]
            rows.append(e["mutation"] | dict(
                entity=e["id"], generation=b, rules=new, rounds=e["fit"][b], parents_rounds=[p["fit"][b - 1] for p in old],
                plays=e["skill"][b], parents_play=[p["skill"][b - 1] for p in old], generations_lived=len(e["fit"]), children=len(e["children"]),
                still_there=any(x in now for x in new)))  # fmt: skip
        dump(self.out / "mutations.json", rows)

    def winner(self, g: int, everyone: list[dict]) -> None:
        """Where the best of the generation has everything from."""
        e = max((e for e in everyone if g in e["fit"]), key=lambda e: e["fit"][g])

        def origin(has) -> dict:
            first = next(x for x in everyone if has(x))
            source = first.get("mutation", {}).get("kind", "copy") if first["parents"] else "random start"  # fmt: skip
            return dict(entity=first["id"], generation=first["born"], source=source)

        rules = [dict(rule=r["rule"]) | origin(lambda x, r=r: r["rule"] in [y["rule"] for y in x["rules"]]) for r in e["rules"]]  # fmt: skip
        members = {}
        for game, team in e["teams"].items():
            members[game] = []
            for m in team:
                first, same = (origin(lambda x, f=f, m=m, game=game: any(f(m, y) for y in x["teams"][game])) for f in (lambda a, b: a["species"] == b["species"], dict.__eq__))  # fmt: skip
                members[game].append(dict(species=m["species"], first=first["entity"], as_it_is=same["entity"], generation=same["generation"]))  # fmt: skip
        line, x = [], e
        while True:
            line.append({k: x[k] for k in ("id", "born", "how", "fit", "skill", "power")})
            if "program_from" not in x:
                break
            x = everyone[x["program_from"]]
        dump(self.out / "winner.json", dict(entity=e["id"], generation=g, rules=rules, members=members, mothers=line))  # fmt: skip
