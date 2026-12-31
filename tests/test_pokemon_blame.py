import json
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from pokemon.evolve import arena, author, battles, blame, desk, entities, fields, grow
from pokemon.evolve.record import Record

pytestmark = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").is_dir() or not shutil.which("sandbox-exec"),
    reason="Requires frontier-setup and macOS",
)
HIT = "a => a.attack && a.works && !a.spendsUser ? a.damage * a.accuracy : -1"
# Written like most programs of a model: the best so far, in a loop.
PROGRAM = """// {name}
const worth = {worth};
function act(s) {{
  let at = 0, best = -Infinity;
  for (let i = 0; i < s.actions.length; i++) {{
    const v = worth(s.actions[i], s);
    if (v > best) {{ best = v; at = i; }}
  }}
  return at;
}}
module.exports = {{act}};
"""


def member(species, moves, ability, item="", **evs):
    ev = {k: evs.get(k, 0) for k in ("hp", "atk", "def", "spa", "spd", "spe")}
    return dict(name="", species=species, moves=moves, item=item, ability=ability, nature="Serious", evs=ev, ivs=dict.fromkeys(ev, 31), gender="N", level=50, shiny=False)  # fmt: skip


# The first of ours can faint for nothing in turn 1, as a Ghost takes no harm from it.
OURS = [member("Electrode", ["explosion", "thunderbolt"], "Static", spa=252, spe=252), member("Starmie", ["surf", "psychic"], "Natural Cure", spa=252)]  # fmt: skip
THEIRS = [member("Dusclops", ["shadowball"], "Pressure", hp=252), member("Snorlax", ["bodyslam"], "Immunity", hp=252)]  # fmt: skip


@pytest.fixture(scope="module", autouse=True)
def fewer_battles_at_the_start():
    with pytest.MonkeyPatch.context() as m:
        m.setattr(arena, "LOOK", 32)
        yield


@pytest.fixture(scope="module")
def lost(tmp_path_factory):
    """A world of two players, in which the first loses a battle after one mistake that is known."""
    w = entities.World(tmp_path_factory.mktemp("blame") / "x", 1, 2, ("emerald",), code=lambda: None)  # fmt: skip
    bad = PROGRAM.format(name="bad", worth=f"(a, s) => s.turn === 1 && a.spendsUser ? 9 : ({HIT})(a)")  # fmt: skip
    a, b = (w.born([grow.CODE, x], {"emerald": t}, 0) for x, t in ((bad, OURS), (PROGRAM.format(name="good", worth=HIT), THEIRS)))  # fmt: skip
    q = dict(job="trace", rules="gen3", turns=arena.TURNS, player=str(w.record.program(a)), against=str(w.record.program(b)), games=[dict(team=OURS, rival=THEIRS, seed=[1, 2, 3, 4])])  # fmt: skip
    m: dict = dict(a=0, b=1, battle="battles/one.json")
    w.arena.replay([(m, q)], 0, {})
    return w, w.record.generation(0) / m["battle"]


def test_a_planted_mistake_is_found_and_told_with_the_rest_on_one_line(lost):
    w, file = lost
    assert blame.recorded(file)["won"] == 0
    found = blame.Blame(w.out, 2, OURS + THEIRS).battle(file, 0)
    assert found
    x = found["checked"][0]
    # At choice 0 the program made itself faint for nothing. Its other action was to attack or to switch.
    assert x["choice"] == 0 and x["option"] != 0 and x["mistake"]
    assert x["gain"] > 0.2 and x["won"][1] > x["won"][0]
    # The number that is told comes from new guesses only.
    assert x["guesses"] == blame.AGAIN
    told = Record.told(file, 0, only=blame.notes(found, [x]))
    assert "<- you chose this" in told and f"<- better by {x['gain']:.2f} ± {x['error']:.2f}" in told  # fmt: skip
    # How it rates its actions can be read from it: 9 for the one that it chose.
    assert re.search(r"spendsUser true.*<- you chose this  rated 9$", told, re.M)
    assert told.count("You could") == 1 and re.search(r"^Turns 2 to \d+: health ours 1\.0 -> 0\.0, theirs", told, re.M)  # fmt: skip
    assert not re.search("Electrode|Starmie|Dusclops|Snorlax|Explosion|Thunderbolt", told)
    # Nothing is worked out twice.
    again = blame.Blame(w.out, 1, [], 0)
    again.lanes[0].command = ["false"]
    assert again.battle(file, 0) == found


def test_the_answer_does_not_depend_on_how_the_work_is_shared_out(lost, monkeypatch):
    w, file = lost
    some = [[k, 2] for k in range(4)]
    whole = blame.Blame(w.out, 1, OURS + THEIRS).ask(file, 0, some, 1)
    assert len(whole["rows"]) > 1
    # Every choice is a piece of its own now, and four conversations ask for the same at the same time.
    monkeypatch.setattr(blame, "PIECE", 1)
    who = blame.Blame(w.out, 3, OURS + THEIRS)
    with ThreadPoolExecutor(4) as pool:
        found = [*pool.map(lambda _: who.ask(file, 0, some, 1), range(4))]
    assert all(x["rows"] == whole["rows"] for x in found)
    # What each of them cost adds up, and no worker is lost.
    assert sum(x["cpu"] for x in found) == pytest.approx(who.cpu) and who.free.qsize() == 3


def test_a_secret_is_replaced_by_guesses(lost):
    """What the opponent holds in secret must not decide what counts as better, only what it may hold."""
    w, file = lost
    meek = [m | dict(moves=["splash"]) for m in THEIRS]
    real, guessed = (blame.Blame(w.out, 1, OURS + some).ask(file, 0, [[0, 8]], 1)["rows"][0]["base"] for some in (THEIRS, meek))  # fmt: skip
    # It is the same battle, but if they may have no attack, nothing that the program did looks as bad as it came out.
    assert np.mean(guessed) > np.mean(real) + 0.3


def test_luck_is_not_taken_for_a_mistake():
    rng = np.random.default_rng(1)
    # Thirty choices with eight other actions, none of which is better.
    noise = lambda n: {str(k): rng.normal(0, 0.4, n).tolist() for k in range(8)}  # noqa: E731
    shown = found = 0
    for _ in range(200):
        rows: list[dict] = [dict(choice=c, gain=noise(4), base=[0] * 4) for c in range(30)]
        ((_, (option,)),) = blame.best(rows, 1, 1, {})
        found += max(np.mean(r["gain"][str(option)]) for r in rows) > blame.WORTH
        shown += blame.is_mistake(rng.normal(0, 0.4, blame.AGAIN).tolist())
    # The best of the first guesses always looks good. New ones say that it is not.
    assert found > 190 and shown < 12
    assert blame.is_mistake([0.2, 0.3, 0.1, 0.2]) and not blame.is_mistake([0.01, 0.02, 0.01, 0.02])


def loop(turns):
    side = lambda s, k, forced=False: {"side": s, "at": 0, "forced": forced, "options": [{"switch": k, "to": 1, "picked": True}, {"move": "Surf", "damage": 0.3}]}  # noqa: E731  # fmt: skip
    return dict(a=5, b=7, turns=[{"turn": 0, "choices": []}, *({"turn": t, "choices": [side("a", "xy"[t % 2]), side("b", "uv"[t % 2])]} for t in range(1, turns + 1))])  # fmt: skip


def test_a_loop_is_one_lesson():
    b = loop(20)
    assert blame.loops(b, 5) == [(1, 20, 2)]
    a, z = b["turns"][9]["choices"][0]["options"]
    z["picked"] = a.pop("picked")
    assert blame.loops(b, 5) == [(1, 8, 2), (10, 20, 2)]
    assert not blame.loops(loop(5), 5)
    # Only the best place in each round is looked at more closely.
    rows = [dict(choice=k, gain={"1": [k / 100]}) for k in range(20)]
    alike = {k: (1, k % 2, 0) for k in range(18)}
    assert blame.best(rows, 9, 1, alike) == [(19, [1]), (18, [1]), (17, [1]), (16, [1])]


def test_nobody_is_told_to_do_nothing():
    rows = [dict(choice=0, gain={"1": [0.9], "2": [0.2]}), dict(choice=1, gain={"3": [0.5]})]
    assert blame.best(rows, 9, 1, {}, {0: {1}, 1: {3}}) == [(0, [2])]


def test_habits_compare_with_an_action_that_no_luck_has_chosen():
    options = [{"move": "Rest"}, {"move": "Surf", "damage": 0.3, "attack": True}, {"move": "Tackle", "damage": 0.1, "attack": True}, {"switch": "x", "to": 2, "deals": 0.1, "takes": 0.4}]  # fmt: skip
    could = [dict(forced=False, options=options)] * 10
    # Action 2 looks best everywhere, but it is not the attack that does most.
    first = [dict(choice=k, picked=0, gain={"1": [0.1 + k / 1000], "2": [0.9], "3": [0.0]}) for k in range(10)]  # fmt: skip
    ((what, other, n, mean, error),) = blame.habits([(could, dict(first=first))] * 2)
    assert (what, other, n) == ("used a move that does no damage", blame.HIT, 20)
    assert mean == pytest.approx(0.1045) and error < 0.01
    assert "so that was better on average" in blame.table([(what, other, n, mean, error)])
    assert "Nothing clear where it used" in blame.table([(what, other, n, 0.1, 0.06)])


def test_the_short_table_of_fields_leaves_none_out(lost):
    states = json.loads(lost[0].arena.positions.read_text())
    long, short = fields.table(states), fields.brief(states, "x")
    names = {x.removesuffix(".*").split(".")[-1].split("[")[0] for x in re.findall(r"`([^`]+)`", long)} - {"kind"}  # fmt: skip
    assert len(names) > 60 and not [x for x in names if not re.search(rf"\b{x}\b", short)]
    assert len(short) < len(long) / 2


def ready(w, file, monkeypatch, shows="moments"):
    """An author who is asked about the first player, and the battle that it lost."""
    for k, v in dict(CLOSER=1, MORE=2, LAST=1, AGAIN=6).items():
        monkeypatch.setattr(blame, k, v)
    monkeypatch.setattr(desk, "CONTESTS", 2)
    met = {1: dict(won=0, played=4, own=0, owned=0, lost=[(file, 0)])}
    monkeypatch.setattr(w.record, "met", lambda *_: met)
    heard: list = []
    return author.Author(None, w.arena, False, shows), heard


def asked(who, w, heard, replies):
    """What came of a conversation with these replies, for a change of the first player."""
    said = iter(replies)

    def model():
        def say(text):
            heard.append(text)
            return next(said)

        return say

    who.model = model
    ((made,),) = [[x[0] if x else None for x in who.children([dict(players=(w.all[0],) * 2, inside=True)], 3, "x-", 1, w.all, {0: -1.0, 1: 1.0}, {0: 0, 1: 1})]]  # fmt: skip
    return made


WHY = 'SEEN: "it fainted"\nCAUSE: a\nIDEA: b\nUNLESS: c\nCHANGE: No more of that.\nEXPECT: It attacks.\n'
MEND = "<<<<<<< SEARCH\ns.turn === 1 && a.spendsUser\n=======\nfalse\n>>>>>>> REPLACE\n"


def test_a_question_begins_alike_for_all_and_shows_moments(lost, monkeypatch):
    w, file = lost
    who, heard = ready(w, file, monkeypatch)
    made = asked(who, w, heard, [WHY + MEND])
    assert "false ? 9" in made["tree"][1]
    (text,) = heard
    # What the games are comes from the games, and all of them are named.
    (u,) = w.arena.games.values()
    assert f"with teams of {u.size} by the rules of generation {u.gen} at level {u.level}. " in text
    more = SimpleNamespace(size=3, gen=2, level=55)
    monkeypatch.setitem(w.arena.games, "other", more)
    assert "and teams of 3 by the rules of generation 2 at level 55. " in who.ask(
        author.NEW, "", ""
    )
    monkeypatch.delitem(w.arena.games, "other")
    first = who.ask(author.NEW, "", author.WHOLE)
    # All that is the same comes before the first word that differs.
    assert text[: text.index("# The task")] == first[: first.index("# The task")]
    assert text.index("# The task") > 8000 and not re.search(r"\{(state|values|parents|task|answer|most)\}", text)  # fmt: skip
    assert "Lost to #1 in" in text and "<- better by" in text and "turn by turn" not in text
    named = {"Electrode", "Starmie", "Dusclops", "Snorlax", "Explosion", "Thunderbolt", "Shadow Ball"}  # fmt: skip
    assert not [x for x in named if x in text]
    old, _ = ready(w, file, monkeypatch, "battles")
    asked(old, w, heard, [WHY + MEND])
    assert "A battle that it lost to #1, turn by turn" in heard[1] and "<- better by" not in heard[1]  # fmt: skip


def test_the_desk_answers_and_judges_nobody(lost, monkeypatch):
    w, file = lost
    who, heard = ready(w, file, monkeypatch, "desk")
    rows, before = len(w.rows), {*w.out.glob("generations/*/matches.jsonl")}
    replies = ["ASK: look 1 1\nASK: what if 1 1 1\nASK: what if 1 99 1\nASK: dance", "TRY\nCHANGE: Never faint.\n" + MEND, "TRY\nCHANGE: Nothing new.\n" + MEND.replace("false", "s.turn === 1 && a.spendsUser && true"), "ASK: tried", "KEEP 1\n" + WHY]  # fmt: skip
    made = asked(who, w, heard, replies)
    assert "false ? 9" in made["tree"][1] and made["change"] == "No more of that."
    assert "ASK: what if" in heard[0]
    # Asked: the turn alone, another action there, and what there is not.
    look, what, missing, dance = re.split(r"^> ", heard[1], flags=re.M)[1:]
    assert "Turn 1. " in look and "rated 9" in look and "Turns 2 to" not in look
    assert re.search(r"Action 1 in turn 1 of battle 1: \+0\.\d\d ± 0\.\d\d, clearly better", what)
    assert "no choice in turn 99" in missing and "The forms are" in dance
    # Tried: what it changes, whether that is where it matters, and battles beside the old one.
    assert "Change 1 runs. It chooses otherwise in 1 of" in heard[2] and "battle 1 turn 1:" in heard[2]  # fmt: skip
    assert re.search(r"In 8 new battles it won [+-]\d+\.\d ± \d+\.\d points", heard[2])
    assert "It chooses the same in all" in heard[3] and "It was not played" in heard[3]
    # What failed is told too, to this and to every later conversation.
    assert "Never faint." in heard[4] and "Nothing new.\n  Tried beside" in heard[4]
    asked(who, w, heard, [WHY + MEND])
    assert "Nothing new." in heard[-1]
    # Nothing of this is a result of the run.
    assert len(w.rows) == rows and {*w.out.glob("generations/*/matches.jsonl")} == before
    assert not [*w.out.glob("try-*")]


def test_a_conversation_ends_whatever_the_model_does(lost, monkeypatch):
    w, file = lost
    who, heard = ready(w, file, monkeypatch, "desk")
    monkeypatch.setattr(desk, "REPLIES", 3)
    assert asked(who, w, heard, ["ASK: tried"] * 9) is None
    assert len(heard) == 4 and "Now hand in" in heard[2]
    heard.clear()
    # Once the time is used up nothing more is worked out, and the money is spent only once.
    monkeypatch.setattr(desk, "SECONDS", 0)
    asked(who, w, heard, ["ASK: what if 1 1 1", WHY + MEND])
    assert "no time left" in heard[1]


def test_teams_for_tries_are_played_nowhere_else(tmp_path):
    if not arena.HUMANS.is_file():
        pytest.skip("Requires the human teams in ~/Data")
    count = lambda x: len(entities.World(tmp_path / x, 1, 1, ("emerald",), human=True, shows=x).lent)  # noqa: E731  # fmt: skip
    assert count("moments") - count("desk") == desk.APART > 0


def test_replies_reach_the_thread_that_asked(lost):
    """Conversations ask at the same time, and share the processes."""
    from concurrent.futures import ThreadPoolExecutor

    w, _ = lost
    files = [w.out / f"n{k}.js" for k in range(6)]
    for k, f in enumerate(files):
        f.write_text(f"module.exports = {{act: s => {k} % s.actions.length}};")
    with ThreadPoolExecutor(6) as pool:
        got = [*pool.map(lambda f: w.arena.choices([f])[0], files * 4)]
    assert Counter(map(str, got)) == Counter(str(w.arena.choices([f])[0]) for f in files * 4)
    assert [str(x) for x in got[:6]] == [str(w.arena.choices([f])[0]) for f in files]


def test_a_mistake_is_found_and_tried_apart_under_the_rules_of_showdown(tmp_path):
    w = entities.World(tmp_path / "x", 1, 2, ("emerald",), code=lambda: None, rules="gen3ou")
    bad = PROGRAM.format(name="bad", worth=f"(a, s) => s.turn === 1 && a.spendsUser ? 9 : ({HIT})(a)")  # fmt: skip
    a, b = (w.born([grow.CODE, x], {"emerald": t}, 0) for x, t in ((bad, OURS), (PROGRAM.format(name="good", worth=HIT), THEIRS)))  # fmt: skip
    q = dict(job="trace", rules="gen3ou", turns=arena.TURNS, player=str(w.record.program(a)), against=str(w.record.program(b)), games=[dict(team=OURS, rival=THEIRS, seed=[1, 2, 3, 4])])  # fmt: skip
    w.arena.replay([(dict(a=0, b=1, battle="battles/one.json"), q)], 0, {})
    x = blame.Blame(w.out, 2, OURS + THEIRS).battle(w.record.generation(0) / "battles/one.json", 0)["checked"][0]  # ty: ignore[not-subscriptable]  # fmt: skip
    assert x["choice"] == 0 and x["mistake"]


@pytest.mark.skipif(not arena.HUMANS.is_file(), reason="Requires the human teams in ~/Data")
def test_teams_that_a_model_tries_with_follow_the_rules_and_are_met_nowhere_else():
    for rules in (None, "gen3ou"):
        met, tried = desk.split(rules)
        assert met + tried == arena.human_teams("training", rules=rules)
        assert len(tried) == desk.APART


def measured(folder, count=40):
    """Battles whose choices are measured. A sacrifice is worth something below half health only, and all else is worth nothing."""
    rng = np.random.default_rng(1)
    for n in range(count):
        turns, first = [], []
        for k in range(12):
            hp = float(rng.uniform(0.01, 1))
            options = [dict(move="A", attack=True, damage=0.3, picked=True), dict(move="B", attack=True, damage=1.0, cost=hp, spendsUser=True), dict(switch="C", to=1, hp=1)] + [dict(move=x, attack=True, damage=0.2) for x in "DEFGHI"]  # fmt: skip
            turns.append(dict(turn=k + 1, choices=[dict(side="a", at=0, forced=False, ours=dict(hp=hp), theirs=dict(hp=1), options=options)]))  # fmt: skip
            noise = float(rng.normal(0, 0.05))
            first.append(dict(choice=k, picked=0, base=[0, 0], gain={"1": [(0.1 if hp < 0.5 else -0.2) + noise] * 2, **{str(x): [noise] * 2 for x in range(2, 9)}}))  # fmt: skip
        for name, x in (("battles", dict(a=7, b=8, turns=turns)), ("blame", dict(battle=f"{n:02}.json", me=7, first=first))):  # fmt: skip
            (folder / name).mkdir(exist_ok=True, parents=True)
            (folder / name / (f"{n:02}.json" if name == "battles" else f"{n:02}-7.json")).write_text(json.dumps(x))  # fmt: skip
    return blame.Pool([*(folder / "blame").glob("*")])


def test_one_mistake_is_told_with_all_positions_like_it(tmp_path):
    """The rare facts of the better action say what is like it, and a number that tells when it is good has to hold in battles that did not find it."""
    pool = measured(tmp_path)
    c = blame.choices(blame.recorded(tmp_path / "battles/00.json"), 7)[0]
    said = pool.like(c, 1)
    assert "In 480 measured positions it used an attack though another attack with" in said and "`spendsUser`" in said  # fmt: skip
    mean, after, before = (float(x) for x in re.findall(r"worth ([+-][\d.]+)|else ([+-][\d.]+)", said) for x in x if x)  # fmt: skip
    assert -0.1 < mean < 0 and after == pytest.approx(-0.2, abs=0.05) and before == pytest.approx(0.1, abs=0.05)  # fmt: skip
    # Where nothing is to be found, no condition is made up.
    plain = pool.like(c, 2)
    assert "though a switch was there" in plain and "With " not in plain
    # Too few positions say nothing.
    assert measured(tmp_path / "few", 3).like(c, 2) == ""


def test_a_change_is_weighed_by_choices_that_were_measured(tmp_path):
    """A program that always takes the sacrifice looks worse than its parent, and is told by what. One that chooses the same is worth nothing."""
    pool = measured(tmp_path)
    picks = {"same": 0, "takes": 1}
    asker = SimpleNamespace(lanes=[0, 0], ask=lambda file, me, tests, luck, children: dict(others=[[picks[x]] * 12 for x in children]))  # fmt: skip
    gain, error, said = pool.expect(asker, "takes", "same", "A")
    assert (
        gain == pytest.approx(12 * (0.5 * 0.1 - 0.5 * 0.2), abs=0.15)
        and gain < -blame.WORSE * error
    )
    assert "attack with `cost`, `spendsUser` in place of another attack, 480 times" in said
    assert pool.expect(asker, "same", "same", "A")[0] == 0


def test_the_question_for_a_change_has_the_habits_beside_good_programs(lost, monkeypatch):
    w, file = lost
    who, heard = ready(w, file, monkeypatch)
    (mine,) = w.arena.choices([w.record.program(w.all[0])])
    # Eight that differ from it and from each other in one position each.
    others = {k: [*mine[:k], mine[k] + 1, *mine[k + 1 :]] for k in range(20, 28)}
    monkeypatch.setattr(who.habits, "shares", lambda x: {"a switch by its own will": 60 if x == mine else 30})  # fmt: skip
    who.does = {w.all[0]["id"]: mine} | others
    ratings = {0: -1.0, 1: 1.0} | dict.fromkeys(others, 0.0)
    everyone, same = w.all, {0: 0, 1: 1}
    a, b = w.all[:2]
    assert "- a switch by its own will: 60% (30 to 30, " in who.past(a, a, everyone, ratings, same)
    assert "Its habits beside" not in who.past(a, b, everyone, ratings, same)
    # With too few to compare with, nothing is said.
    assert "Its habits beside" not in who.past(a, a, everyone, {0: -1.0, 1: 1.0}, same)


def test_a_world_shares_with_its_author_what_players_choose(tmp_path):
    w = entities.World(tmp_path, 1, 0, size=2, cups=1, code=lambda: lambda _: "")
    assert w.author
    assert w.author.does is w.does
