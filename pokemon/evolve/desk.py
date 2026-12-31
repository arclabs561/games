"""What a language model can ask about a program before it hands in a change: a desk with four services, each a plain function that answers with a short text, and the
conversation that offers them.

look          a turn of a battle that the program did not win: everything that it could do, and how it rated that itself
what_if       another action there, played on many times, with the error
attempt       a changed program: whether it runs, which choices in those battles it would change, and what it wins in new battles beside the program as it is
tried         earlier changes and what came of them, also of attempts that were never handed in, by whichever conversation

The model has no tools. It asks with lines of text, and `converse` answers in the same conversation. All that is measured here is only told to the model. It never says who
lives: the battles of `attempt` have luck of their own, with human teams that no other battle of a run uses, and are in none of its tables.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pokemon.evolve import blame, talk
from pokemon.evolve.arena import human_teams

# The most replies in a conversation, the dollars after which it has to hand in, and the processor seconds for what it asks.
REPLIES, DOLLARS, SECONDS = 8, 0.04, 600
# Contests of an attempt, each of four battles, and against how many of the best programs.
CONTESTS, RIVALS = 50, 4
# Human teams for attempts only, the last of the training half, and changed choices that are named one by one.
APART, NAMED = 40, 6
ASKED = re.compile(r"^\W*ASK\W*:\W*(.+?)\W*$", re.M | re.I)
OFFER = f"""You may first find out more, in up to {REPLIES - 1} replies, and then hand in. A reply either asks or hands in. To ask, write one or more of these lines and nothing after them:

ASK: look 2 14
  Battle 2 of those above, turn 14: all that the program could do, and how it rated each action.
ASK: what if 2 14 3
  The same turn, but with action 3: what it would have gained, with the error. If it also had to send one in in that turn, that choice is "what if 2 14 3 forced".
ASK: tried
  More of the earlier changes, and what came of them.

To try a change before you hand it in, write a line TRY, a line that begins with CHANGE: and says what you change, and then the change in the form below. You hear whether it runs, which
choices it changes, and how it does in {4 * CONTESTS} new battles beside the program as it is. That many battles can only show large differences. Afterwards other battles, which you do not see, decide.

To hand in, answer as below. To hand in a change that you tried, write KEEP and its number in place of the code."""


def split(rules: str | None = None) -> tuple[list, list]:
    """The human teams that a run plays with, and those that only a model's tries meet."""
    some = human_teams("training", rules=rules)
    return some[:-APART], some[-APART:]


@dataclass
class Desk:
    """One program, the battles that it did not win, and what may still be spent on questions about it."""

    author: Any
    entity: dict
    # (opponent, file, its number there, what `Blame.battle` found), in the order in which the question shows them.
    battles: list[tuple]
    everyone: list[dict]
    ratings: dict
    blame: blame.Blame
    used: float = 0.0
    tries: list[dict] = field(default_factory=list)

    @property
    def arena(self):
        return self.author.arena

    def spend(self, what, *asked) -> str:
        """The text that `what` answers with, if there is time left. Conversations take turns, so that the time of each can be told."""
        if self.used >= SECONDS:
            return "There is no time left to work that out."
        with self.author.at_desk:
            cpu = lambda: self.blame.cpu + self.arena.workers.cpu  # noqa: E731
            began = cpu()
            try:
                return what(self, *asked)
            finally:
                self.used += cpu() - began

    def place(self, battle: int, turn: int, forced: bool = False) -> int:
        """The number of a choice, from its battle and turn as the model knows them."""
        if not 1 <= battle <= len(self.battles):
            raise ValueError(f"there is no battle {battle}, only 1 to {len(self.battles)}")
        _, file, me, _ = self.battles[battle - 1]
        b = blame.recorded(file)
        some = [(t["turn"], bool(c["forced"])) for t in b["turns"] for c in t["choices"] if b[c["side"]] == me]  # fmt: skip
        found = [k for k, (t, f) in enumerate(some) if t == turn and (f or not forced)]
        if not found:
            raise ValueError(f"the program had no {'such ' if forced else ''}choice in turn {turn} of battle {battle}")  # fmt: skip
        return found[0]


def look(desk: Desk, battle: int, turn: int) -> str:
    choice = desk.place(battle, turn)
    _, file, me, found = desk.battles[battle - 1]
    b = blame.recorded(file)
    some = [k for k, t in enumerate(t["turn"] for t in b["turns"] for c in t["choices"] if b[c["side"]] == me) if t == turn]  # fmt: skip
    rated = {k: blame.ratings(found["rated"][k]) for k in some}
    for x in found["checked"]:
        if x["mistake"] and x["choice"] in rated:
            rated[x["choice"]] |= blame.notes(found, [x])[x["choice"]]
    said = desk.author.record.told(file, me, only=rated).split("\n")
    # Without the turns before and after.
    shown = "\n".join(x for x in said if not re.match(r"Turns? [\d to]+: health", x))
    return shown + ("" if rated[choice] else "\nHow it rates its actions cannot be read from this program.")  # fmt: skip


def what_if(desk: Desk, battle: int, turn: int, option: int, forced: bool = False) -> str:
    choice = desk.place(battle, turn, forced)
    _, file, me, _ = desk.battles[battle - 1]
    c = blame.choices(blame.recorded(file), me)[choice]
    if not 0 <= option < len(c["options"]) or option == blame.did(c):
        raise ValueError(f"action {option} is {'what it chose' if option == blame.did(c) else 'not there'}")  # fmt: skip
    gain, error, (was, now) = desk.blame.what_if(file, me, choice, option)
    clear = "clearly better" if gain > blame.SURE * error else "clearly worse" if gain < -blame.SURE * error else "not clearly different"  # fmt: skip
    return f"Action {option} in turn {turn} of battle {battle}: {gain:+.2f} ± {error:.2f}, {clear}. It wins {100 * now:.0f}% of {blame.AGAIN} copies, the action that was taken {100 * was:.0f}%."  # fmt: skip


def changed(desk: Desk, file: Path) -> str:
    """Where in its battles a changed program would choose otherwise, and whether that is where other actions were better."""
    out, count, whole = [], 0, 0
    for n, (_, battle, me, found) in enumerate(desk.battles, 1):
        got = desk.blame.ask(battle, me, [], 0, children=[str(file)])
        b = blame.recorded(battle)
        turns = [t["turn"] for t in b["turns"] for c in t["choices"] if b[c["side"]] == me]
        better = {x["choice"]: x["option"] for x in found["checked"] if x["mistake"]}
        whole += len(turns)
        for k, (was, now) in enumerate(zip(got["picks"], got["others"][0], strict=True)):
            if was != now:
                count += 1
                note = "" if k not in better else ", which was measured to be better" if better[k] == now else f", but {better[k]} was measured to be better"  # fmt: skip
                # The places where something is known come first.
                out.append((not note, f"battle {n} turn {turns[k]}: {now} in place of {was}{note}"))
            elif k in better:
                out.append((False, f"battle {n} turn {turns[k]}: still {was}, though {better[k]} was measured to be better"))  # fmt: skip
    if not desk.battles:
        return "There are no battles in which its choices could be compared."
    if not count:
        return f"It chooses the same in all {whole} positions of these battles."
    some = [x for _, x in sorted(out, key=lambda x: x[0])]
    return f"It chooses otherwise in {count} of {whole} positions of these battles. " + "; ".join(some[:NAMED]) + ("; and others." if len(some) > NAMED else ".")  # fmt: skip


def duel(desk: Desk, file: Path, luck: int) -> tuple[float, float, float, float]:
    """What a changed program gains over the one as it is in battles won, in percent, and in health left, each with its error. Both have the same rivals, teams and luck."""
    author, rng = desk.author, np.random.default_rng([4711, desk.entity["id"], luck])
    good = sorted((e for e in desk.everyone if e["id"] in desk.ratings and e["tree"] != desk.entity["tree"]), key=lambda e: -desk.ratings[e["id"]])  # fmt: skip
    rivals = [*{e["tree"][1]: e for e in reversed(good)}.values()][::-1][:RIVALS] or [desk.entity]
    # Teams that people built and that this run plays nowhere else, or those of the run if it has none.
    teams = [{"emerald": t} for t in split(author.arena.games["emerald"].book)[1]] if author.human else [e["teams"] for e in desk.everyone]  # fmt: skip
    asked = []
    for k in range(CONTESTS):
        x, y = (teams[i] for i in rng.choice(len(teams), 2, replace=len(teams) < 2))
        rival, seeds = desk.arena.file(rivals[k % len(rivals)]), [desk.arena.seeds(1, rng) for _ in range(4)]  # fmt: skip
        for mine in (file, desk.arena.file(desk.entity)):
            asked += [(mine, x, rival, y, seeds[0]), (mine, y, rival, x, seeds[1]), (rival, x, mine, y, seeds[2]), (rival, y, mine, x, seeds[3])]  # fmt: skip
    got = np.array([x[0] for x in desk.arena.play(asked, shuffle=False)[0]]).reshape(CONTESTS, 2, 4, 2)  # fmt: skip
    # In the last two of four it has the second seat.
    got[:, :, 2:] = [1, 0] - got[:, :, 2:]
    gain = (got[:, 0] - got[:, 1]).mean(1)
    mean, error = gain.mean(0), gain.std(0, ddof=1) / CONTESTS**0.5
    return 100 * mean[0], 100 * error[0], mean[1], error[1]


def attempt(desk: Desk, reply: str, name: str, parent: str | None, most: int) -> str:
    """Try the change in a reply. It is kept with its number, also if it fails."""
    author, n = desk.author, len(desk.tries) + 1
    name = f"{name}-try{n}"
    change = re.search(r"^\W*CHANGE\W*:[* \t]*(.+)$", reply, re.M)
    row = dict(of=desk.entity["id"], change=change[1].strip()[:300] if change else "not said", name=name, won=None)  # fmt: skip
    desk.tries.append(row)
    try:
        row["tree"] = author.read(reply, name, parent, False, most)["tree"]
    except ValueError as e:
        row["said"] = f"it cannot be used: {e}"
        author.tried(row)
        return f"Change {n} cannot be used: {e}"
    file = author.arena.out / f"try-{name.replace('/', '-')}.js"
    file.write_text(row["tree"][1])
    try:
        other = changed(desk, file)
        if desk.battles and other.startswith("It chooses the same"):
            row["said"] = "it changed no choice in the battles that were looked into"
            author.tried(row)
            return f"Change {n} runs. {other} It was not played."
        won, error, left, about = duel(desk, file, n)
    finally:
        file.unlink()
    row |= dict(won=[round(won, 1), round(error, 1)], left=[round(left, 3), round(about, 3)])
    row["said"] = f"it won {won:+.1f} ± {error:.1f} points of 100 more battles than the program without it, and had {left:+.3f} ± {about:.3f} more health left"  # fmt: skip
    author.tried(row)
    return f"Change {n} runs. {other} In {4 * CONTESTS} new battles {row['said']}, with the same rivals, teams and luck for both."  # fmt: skip


def answer(desk: Desk, line: str) -> str:
    """The answer to one line that asks."""
    words = line.lower().split()
    numbers = [int(x) for x in re.findall(r"\d+", line)]
    try:
        if words[:1] == ["tried"]:
            return desk.author.before(desk.everyone, desk.entity, desk.ratings, 30)
        if words[:1] == ["look"] and len(numbers) == 2:
            return look(desk, *numbers)
        if words[:2] == ["what", "if"] and len(numbers) == 3:
            return what_if(desk, *numbers, "forced" in words)
    except (ValueError, RuntimeError) as e:
        return f"That cannot be answered: {e}."
    return "That is no question that can be answered here. The forms are: look BATTLE TURN, what if BATTLE TURN ACTION, tried."  # fmt: skip


def converse(desk: Desk, say, text: str, name: str, parent: str | None, most: int) -> tuple[dict | None, list[str]]:  # fmt: skip
    """Let the model ask and try until it hands in or has used up what it has. What it made, as `Author.write` gives it, and all that was said after the first question."""
    talked: list[str] = []
    asked = text
    for n in range(REPLIES + 1):
        last = n >= REPLIES - 1 or getattr(say, "used", {}).get("dollars", 0) >= DOLLARS
        if n and last:
            asked += "\n\nNow hand in. Nothing more can be asked or tried."
        try:
            reply = say(asked)
        except talk.NoReplyError as e:
            return None, [*talked, f"# No answer\n\n{e}"]
        talked += ([asked] if n else []) + [reply]
        lines, tries = ASKED.findall(reply), re.search(r"^\W*TRY\W*$", reply, re.M)
        if not last and (lines or tries):
            out = [f"> {x}\n\n{desk.spend(answer, x)}" for x in lines[:5]]
            if tries:
                out.append(desk.spend(attempt, reply, name, parent, most))
            asked = "\n\n".join(out)
            continue
        try:
            return handed(desk, reply, name, parent, most), talked
        except ValueError as e:
            asked = f"That cannot be used: {e}\n\nSend the whole answer again, mended."
            if last and n >= REPLIES:
                break
    return None, talked


def handed(desk: Desk, reply: str, name: str, parent: str | None, most: int) -> dict:
    """What a reply hands in: a new program, or with KEEP one that was tried."""
    if not (kept := re.search(r"^\W*KEEP\W*(\d+)", reply, re.M)):
        return desk.author.read(reply, name, parent, True, most)
    n = int(kept[1])
    if not 1 <= n <= len(desk.tries) or "tree" not in desk.tries[n - 1]:
        raise ValueError(f"there is no change {n} that can be used.")
    return dict(tree=desk.tries[n - 1]["tree"]) | desk.author.why(reply)
