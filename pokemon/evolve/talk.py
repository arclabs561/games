"""A conversation in which a language model edits a leader of P130's loop, sees what each edit does, and revises it.

python -m pokemon.evolve.talk RUN [--model haiku] [--lines NAME ...] [--contests 6000] [--workers 3]

Run it between two cycles of `bank.py`. Each reply holds edits as text to replace. An edit that does not fit, does not parse, names a
Pokémon or crashes comes back with its error. Any other plays the battles that it changes, out of a fixed set of contests,
until the error of its gain is small. It comes back with that gain, the choices it changed and typical positions. The best edit of a round goes
into the program when its gain is clear, so the next round builds on it.

After the last round each edit whose gain, less the price of its length, is not more than one error below zero goes to RUN/inbox,
both on top of those before it and alone. The next cycle
puts them in the bank, where they are edits like any other: new battles judge them, one can join the leader beside other edits, and
evolution then tunes its numbers and changes its parts.

The model sees the same battles in every round, so its last scores flatter it. They only guide it. The bank decides.
"""

import argparse
import json
import os
import pickle
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pokemon.evolve import bank, battles, check_general, fields, humans, ledger
from pokemon.evolve.coevolve import PRICE, size

ROUNDS, EACH = 4, 3
# Contests an edit plays at first, and the error in points at which it stops. The middle edit of P130 gains 0.6 points.
FIRST, ERROR = 300, 0.2
NOTE = re.compile(r"[ \t]*//~.*")
BLOCK = re.compile(r"<{5,} SEARCH\n(.*?)\n?={5,}\n(.*?)\n?>{5,} REPLACE", re.S)


class NoReplyError(Exception):
    """The language model gave no answer."""


def claude(model: str):
    """A chat with one of Anthropic's models through the `claude` program, without tools or settings.

    `say.used` counts the tokens.
    """
    session: list[str] = []

    def say(text: str) -> str:
        command = ["claude", "-p", "--model", model, "--tools", "", "--output-format", "json", "--strict-mcp-config",
                   "--setting-sources", "", "--system-prompt", "You improve small programs by careful experiments."]  # fmt: skip
        try:
            done = subprocess.run(
                command + (["--resume", session[-1]] if session else []),
                input=text, capture_output=True, text=True, timeout=900, cwd=battles.DEPS,
            )  # fmt: skip
        except subprocess.TimeoutExpired as e:
            raise NoReplyError("no answer in 15 minutes") from e
        if done.returncode:
            raise NoReplyError((done.stderr or done.stdout)[-500:])
        reply = json.loads(done.stdout)
        session.append(reply["session_id"])
        say.used.update({k: v for k, v in reply["usage"].items() if k.endswith("tokens")})
        return reply["result"]

    say.used = Counter()
    return say


def saved(folder: Path):
    """Replies from an earlier conversation, so that the rest of the loop can be tried again without a model."""
    rounds = iter(range(ROUNDS))

    def say(text: str) -> str:
        file = folder / f"{next(rounds)}-reply.md"
        if not file.exists():
            raise NoReplyError(f"no saved reply {file}")
        return file.read_text()

    say.used = Counter()
    return say


def read(reply: str) -> list[dict]:
    """The edits in a reply."""
    out = []
    for part in re.split(r"^#+ *Edit\b.*$", reply, flags=re.M)[1:]:
        idea, expect = (
            re.search(
                rf"^\W*{k}\W*:[* \t]*(.*?)(?=^\W*[A-Z]+\W*:|^<{{5,}}|^```|\Z)", part, re.M | re.S
            )
            for k in ("IDEA", "EXPECT")
        )
        out.append(
            dict(
                idea=" ".join(idea[1].split()) if idea else "",
                expect=" ".join(expect[1].split()) if expect else "",
                replace=[(NOTE.sub("", a), NOTE.sub("", b)) for a, b in BLOCK.findall(part)],
            )
        )
    return out[:EACH]


def fit(source: str, edit: dict) -> str:
    """The program with one edit in it. The error says what to correct."""
    if not edit["idea"]:
        raise ValueError("It has no IDEA line.")
    if not edit["replace"]:
        raise ValueError("It has no complete SEARCH and REPLACE block.")
    places = []
    for old, new in edit["replace"]:
        # A number or a name is only found whole: 0.4 is not in 0.45.
        before = (
            r"(?<![\w.])" if re.match(r"\d", old) else r"(?<!\w)" if re.match(r"\w", old) else ""
        )
        after = r"(?!\w|\.\d)" if re.search(r"\w$", old) else ""
        found = [x.start() for x in re.finditer(before + re.escape(old) + after, source)]
        count = len(found) if old.strip() else 0
        if count != 1:
            first = (old.strip().splitlines() or [""])[0]
            raise ValueError(f"The text to search must occur once, but this occurs {count} times: `{first}`")  # fmt: skip
        at = found[0]
        places.append((at, at + len(old), new))
    if any(bank.clash([a], [b]) for i, a in enumerate(places) for b in places[:i]):
        raise ValueError("Two of its SEARCH blocks overlap.")
    return bank.apply(source, places)


def faulty(file: Path, program: str) -> list[str]:
    """The faults of a program that show without a battle."""
    file.write_text(program)
    return check_general.still(file)[0]


def short(x):
    """A position with two decimals, without what is absent."""
    if isinstance(x, float):
        return round(x, 2)
    if isinstance(x, list):
        return [short(v) for v in x]
    if isinstance(x, dict):
        return {k: short(v) for k, v in x.items() if v not in (0, False, None, "none", {}, [])}
    return x


def position(x: dict) -> str:
    """One position in the words the program itself reads."""
    s, (new, old) = x["seen"], x["picks"]
    me, foe = s["active"], s["foeActive"]
    front = {} if s["forced"] else dict(give=s["give"][me][foe], take=s["take"][me][foe], faster=s["faster"][me][foe])  # fmt: skip
    seen = dict(turn=s["turn"], forced=s["forced"], active=me, mine=s["mine"], foeActive=foe, foes=s["foes"], unseen=s["unseen"], inFront=front)  # fmt: skip
    pick = [json.dumps(short(s["actions"][k])) for k in (old, new)]
    return f"Position: {json.dumps(short(seen))}\n  The program chose {pick[0]}\n  The edit chose {pick[1]}"


def examples(facts: list[dict]) -> list[str]:
    """A typical position of the swap that lost most in all, and of the one that gained most.

    The battles with the largest gaps would mostly show luck.
    """
    swaps = defaultdict(list)
    for x in facts:
        swaps[x["a"], x["b"]].append(x)
    # One battle can end by any amount, so a rare swap says little.
    often = {k: v for k, v in swaps.items() if len(v) >= 2 * ledger.FEW} or swaps
    order = sorted(often.items(), key=lambda k: sum(x["gap"] for x in k[1]))
    out = []
    for (a, b), some in order if len(order) < 2 else (order[0], order[-1]):
        mean = sum(x["gap"] for x in some) / len(some)
        x = min(some, key=lambda x: abs(x["gap"] - mean))
        out.append(f"- {a} instead of {b}, {100 * mean:+.0f} points on average over {len(some)} battles. {position(x)}")  # fmt: skip
    return out


def answer(tried: list[dict], joined: dict | None, last: bool) -> str:
    """What the model hears about its edits. `joined` is the one that went into the program."""
    out = []
    for n, x in enumerate(tried, 1):
        out += [f"## Edit {n}: {x['idea'][:200]}", ""]
        if x.get("error"):
            out += [f"It could not be tried. {x['error']}", ""]
            continue
        if not x["share"]:
            out += [f"It changed no choice in {x['n']} contests, and saves {-x['cost']:.2f} points of length.", ""]  # fmt: skip
            continue
        out.append(f"{x['m']:+.2f} ± {x['s']:.2f} points over {x['n']} contests. It changed {100 * x['share']:.0f}% of the battles, and costs {x['cost']:+.2f} points for its length.")  # fmt: skip
        out += ["", f"You expected: {x['expect'] or 'nothing in particular'}", "What it changed first in each battle:", ""]  # fmt: skip
        table = ledger.choices(x["facts"], 2 * x["n"], "the edit", "the program")
        out.append(table[table.index("| group") :])
        out += ["Typical positions of the swaps that lost and gained most in all. Fields that are 0, false or none are left out.", ""]  # fmt: skip
        out += [*examples(x["facts"]), ""]
    if not tried:
        out.append("I found no edit in your reply. Each must start with a line `### Edit`.\n")
    if last:
        return "\n".join(out)
    if joined:
        out += [f"Edit {tried.index(joined) + 1} gained clearly and is now in the program. New edits start from this:", "",
                "```js", joined["program"].rstrip(), "```", ""]  # fmt: skip
    else:
        out += ["No edit gained clearly, so the program stays as it was.", ""]
    out.append(
        f"Now give up to {EACH} edits again, in the same form. I keep each edit whose gain, less the points for its length, is not "
        "more than one error below zero, so do not send one of those again unchanged. Compare what you expected with what happened. If an idea fired where you meant it to and still lost, drop it. If it fired elsewhere too, narrow it. If two "
        "faults hide each other, mend both in one edit. Otherwise look for the next wrong decision."
    )
    return "\n".join(out)


def measure(world, player: Path, files: list[Path], slots: list[dict]) -> list[dict]:
    """The gain of each edited copy of `player`, over as many of `slots` as it takes to know it.

    A copy stops when its error is small, when it is clearly worse, or when it fails. Until then its contests double.
    """
    out = [dict(gaps=np.zeros(0), changed=0.0, facts=[], error=None) for _ in files]
    live, start, end = list(range(len(files))), 0, min(FIRST, len(slots))
    while live and start < end:
        gaps, share, errors, facts = world.watched(player, [files[k] for k in live], slots[start:end], keep=True)  # fmt: skip
        for c, k in enumerate(live):
            x = out[k]
            x["gaps"] = np.append(x["gaps"], gaps[c])
            x["changed"] += float(share[c]) * (end - start)
            x["facts"] += [f | dict(contest=f["contest"] + start) for f in facts if f["copy"] == c]
            x["error"] = errors[c]
            n = x["n"] = len(x["gaps"])
            x |= dict(m=float(x["gaps"].mean()), s=float(x["gaps"].std(ddof=1) / n**0.5), share=x["changed"] / n)  # fmt: skip
        live = [k for k in live if not out[k]["error"] and out[k]["s"] > ERROR and out[k]["m"] > -bank.CLEAR * out[k]["s"]]  # fmt: skip
        start, end = end, min(2 * end, len(slots))
    return out


def attempt(world, player: Path, slots: list[dict], edits: list[dict], folder: Path, before: dict) -> None:  # fmt: skip
    """Fill in what came of each edit to `player`: an error, or its gain on the battles of `slots`.

    `before` holds the results so far by program.
    """
    source, ready = player.read_text(), []
    folder.mkdir(parents=True, exist_ok=True)
    for n, x in enumerate(edits):
        file = folder / f"{n}.js"
        try:
            x["program"] = fit(source, x)
            file.write_text(x["program"])
            if x["program"] in before:
                raise ValueError(f"You tried exactly this before. {before[x['program']]}")
            faults = check_general.still(file)[0]
        except ValueError as e:
            faults = [str(e)]
        if faults:
            x["error"] = " ".join(faults)
        else:
            before[x["program"]] = "It is the same as another edit here."
            ready.append((x, file))
    if not ready:
        return
    for (x, _), found in zip(ready, measure(world, player, [f for _, f in ready], slots), strict=True):  # fmt: skip
        x |= {k: found[k] for k in ("m", "s", "n", "share", "facts", "gaps")}
        x["cost"] = 100 * PRICE * (size(x["program"]) - size(source)) / 1000
        if found["error"]:
            x["error"] = f"It failed in a battle: {found['error']}"
        elif not x["share"] and x["cost"] >= 0:
            x["error"] = "It never chose anything else than the program does."
        before[x["program"]] = (
            x.get("error")
            or f"It gained {x['m']:+.2f} ± {x['s']:.2f} over the program of that round."
        )


def prompt(run: Path, name: str, source: str, contests: int, rivals: int, people: str = "") -> str:  # fmt: skip
    notes, history = ledger.edits(run, name, source)
    lines = [t + (f"  //~ {notes[n]}" if n in notes else "") for n, t in enumerate(source.rstrip().split("\n"), 1)]  # fmt: skip
    swaps, seen = run / f"swaps-{name}.md", run / "states.json"
    text = (battles.HERE / "edit.md").read_text()
    parts = dict(
        contests=contests, first=min(FIRST, contests), error=ERROR, clear=bank.CLEAR, rivals=rivals, rounds=ROUNDS, each=EACH, price=100 * PRICE, program="\n".join(lines),
        state=(battles.HERE / "state.md").read_text().strip(), history=history or "Nothing yet.",
        values=fields.table(json.loads(seen.read_text())) if seen.exists() else "Nothing yet.",
        swaps=(swaps.read_text().strip() if swaps.exists() else "") or "Nothing yet.",
        people=people or "Nothing yet.",
    )  # fmt: skip
    return re.sub(r"\{(\w+)\}", lambda m: str(parts[m[1]]), text)


def beside_people(world, player: Path) -> str:
    """The program's choices in the recorded positions beside those of strong people."""
    if not bank.PEOPLE or not (seen := world.out / "states.json").exists():
        return ""
    (picks,) = bank.acts(world, seen, [player])
    return humans.rows([*fields.positions(json.loads(seen.read_text()))], picks) if isinstance(picks, list) else ""  # fmt: skip


def talk(world, name: str, leader: int, slots: list[dict], say, cycle: int) -> list[dict]:
    """One conversation about one leader. Returns every edit tried."""
    run, folder = world.out, world.out / f"talks/{cycle}-{name}"
    folder.mkdir(parents=True, exist_ok=True)
    base, player = world.source(leader), Path(world.path(leader))
    # Every edit would be blamed for a fault that the leader already has.
    if faults := faulty(folder / "leader.js", base):
        raise ValueError(f"The leader fails the check: {' '.join(faults)}")
    text = prompt(run, name, base, len(slots), len({x["rival"] for x in slots}), beside_people(world, player))  # fmt: skip
    tried, before = [], {base: "It is the program itself."}
    # The ideas that have joined so far, and what they gain together over the leader in each contest.
    ideas, above = [], np.zeros(len(slots))
    for r in range(ROUNDS):
        (folder / f"{r}-asked.md").write_text(text)
        try:
            reply = say(text)
        except NoReplyError as e:
            if not tried:
                raise
            print(name, "stopped after round", r, e, flush=True)
            break
        (folder / f"{r}-reply.md").write_text(reply)
        edits = read(reply)
        attempt(world, player, slots, edits, folder / str(r), before)
        for x in edits:
            print(name, r, x.get("error") or f"{x['m']:+.2f} ± {x['s']:.2f}, changes {x['share']:.0%} of {x['n']}", "|", x["idea"][:90], flush=True)  # fmt: skip
        clear = [x for x in edits if not x.get("error") and x["m"] - x["cost"] > 2 * x["s"]]
        joined = max(clear, key=lambda x: x["m"] - x["cost"], default=None)
        text = answer(edits, joined, r == ROUNDS - 1)
        for x in edits:
            if not x.get("error"):
                # All programs met the same contests, so gains add up contest by contest.
                g = x["gaps"][: len(above)]
                x["over"] = g + above[: len(g)]
                x["known"] = [len(g), float(x["over"].sum()), float((x["over"] ** 2).sum())]
            tried.append(x | dict(round=r, joined=x is joined, idea_all=" Then: ".join([*ideas, x["idea"]])))  # fmt: skip
        if joined:
            ideas, above = [*ideas, joined["idea"]], joined["over"]
            player = folder / f"{r}.js"
            player.write_text(joined["program"])
    (folder / "end.md").write_text(text)
    # An edit is sent with those it was tried on top of, and alone if it fits. The bank finds out which of them to take.
    sent = {}
    for x in tried:
        if not x.get("error") and x["m"] - x["cost"] > -x["s"]:
            sent[x["program"]] = dict(idea=x["idea_all"], known=x["known"], moved=x["share"])
            try:
                alone = fit(base, x)
            except ValueError:
                continue
            if alone not in sent and not faulty(folder / "alone.js", alone):
                sent[alone] = dict(idea=x["idea"])
    (run / "inbox").mkdir(exist_ok=True)
    for n, (program, note) in enumerate(sent.items()):
        to = run / f"inbox/{name}-{cycle}-{n}"
        to.with_suffix(".js").write_text(program)
        to.with_suffix(".json").write_text(json.dumps(dict(line=name, leader=leader) | note))
    with (run / "talks.jsonl").open("a") as f:
        for x in tried:
            row = {k: x.get(k) for k in ("round", "joined", "idea", "expect", "replace", "error", "m", "s", "n", "share", "cost")}  # fmt: skip
            f.write(json.dumps(dict(cycle=cycle, line=name, leader=leader) | row) + "\n")
    return tried


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run", type=Path)
    p.add_argument("--model", default="haiku")
    p.add_argument("--lines", nargs="*")
    p.add_argument("--contests", type=int, default=6000)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    s = pickle.loads((a.run / "state.pkl").read_bytes())
    world = s["world"]
    world.out, world.workers = a.run, battles.Workers(a.run, a.workers)
    for name in a.lines or s["leaders"]:
        bank.converse(world, s["teams"], s["leaders"], name, s["cycle"], a.model, a.contests)


if __name__ == "__main__":
    os.nice(19)
    main()
