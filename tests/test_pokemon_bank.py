import json
import pickle
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pokemon import tournament
from pokemon.evolve import bank, bank_final, battles, ledger, outside, questions, talk, tune
from pokemon.tournament_run import Worker

RACE = (battles.HERE / "general/race.js").read_text()
needs = pytest.mark.skipif(not (battles.DEPS / "showdown").exists(), reason="needs the simulator")


def test_a_difference_turns_one_program_into_the_other():
    base = "let a = 1.5;\nif (a > 1) go(a);\nreturn a;"
    for child in (
        base,
        base.replace("1.5", "2"),
        base.replace("if (a > 1) ", ""),
        "x" + base + "y",
        "",
    ):
        assert bank.apply(base, bank.spans(base, child)) == child


def test_edits_fit_together_in_any_order_and_still_fit_after_others_went_in():
    base = "one two three four five"
    a, b = bank.spans(base, "one 2222 three four five"), bank.spans(base, "one two three five")
    assert not bank.clash(a, b)
    assert bank.apply(base, a + b) == bank.apply(base, b + a) == "one 2222 three five"
    assert bank.apply(bank.apply(base, a), bank.move(b, a)) == "one 2222 three five"
    assert bank.clash(a, bank.spans(base, "one three four five"))


def judged(true, clashes=None, broken=(), meet=None, known=0):
    """Judge made-up edits with known effects. A contest's gap has the spread seen in real ones, and most are zero."""
    rng, n = np.random.default_rng(1), len(true)

    def measure(live, contests, taken):
        x = rng.normal(
            [[meet(i, taken) if meet else true[i]] for i in live], 7, (len(live), contests)
        )
        return x, np.full(len(live), 0.25), np.isin(live, broken)

    none = np.zeros((n, n), bool)
    return bank.judge(
        none if clashes is None else clashes, np.zeros(n), measure, lambda taken: True, known
    )


def test_a_good_edit_is_found_beside_harmful_ones():
    true = np.full(200, -2.0)
    true[7], true[70] = 3, 2
    taken, live, m, s = judged(true)
    assert sorted(taken) == [7, 70] and not set(live) & set(taken)
    assert abs(m[taken] - true[taken]).max() < 1 and s[taken].max() < 1


def test_a_small_gain_that_was_measured_before_is_not_lost():
    true = np.full(400, -0.5)
    true[7] = 0.7
    known = np.zeros((3, 400))
    known[:, 7] = 6000, 6000 * 0.7, 6000 * (0.7**2 + 7**2)
    assert 7 in judged(true, known=known)[0] and 7 not in judged(true)[0]


def test_no_edit_goes_in_when_none_helps():
    assert judged(np.full(200, -2.0))[0] == []


def test_edits_that_clash_or_crash_do_not_go_in():
    true = np.full(40, -2.0)
    true[[3, 4, 5]] = 5, 4, 6
    clashes = np.zeros((40, 40), bool)
    clashes[3, 4] = clashes[4, 3] = True
    assert judged(true, clashes, broken=[5])[0] == [3]


def test_an_edit_that_only_repeats_another_stays_out():
    # Two cures for the same fault help when alone, and the second adds nothing to the first.
    # The first must go in a round earlier. Two that become clear in the same round both go in, a known limit.
    true = np.full(40, -2.0)
    true[[3, 4]] = 5, 0.6
    taken, *_ = judged(true, meet=lambda i, taken: -0.5 if i == 4 and 3 in taken else true[i])
    assert taken == [3]


@needs
def test_a_small_run_goes_through_and_continues(tmp_path, monkeypatch):
    for name, value in dict(
        BANK=12,
        ROUNDS=2,
        BATTLES=200,
        CHECK=8,
        WATCH=9,
        BREEDS=2,
        TALK=20,
        PAIRS=4,
        TUNING=4,
        OUTSIDE=2,
        MEET=1,
        MEET_AHEAD=0,
        GAMES=["emerald", "gold"],
        TABLE=2,
        MANY=3,
    ).items():
        monkeypatch.setattr(bank, name, value)
    for name, value in dict(ROUNDS=1, FINAL=2, CONTESTS=2).items():
        monkeypatch.setattr(questions, name, value)
    asked = []

    def say(text):
        # Another number each time, as the bank does not judge the same program twice.
        asked.append(text)
        return f"### Edit 1\nIDEA: value sleep less\nEXPECT: more attacks\n<<<<<<< SEARCH\nsleep: 0.8\n=======\nsleep: 0.{40 + len(asked)}\n>>>>>>> REPLACE\n"  # fmt: skip

    say.used = dict(output_tokens=5)
    monkeypatch.setattr(talk, "claude", lambda model: say)
    source = tmp_path / "race.js"
    source.write_text(RACE)
    start = tmp_path / "start.json"
    start.write_text(f'{{"race": {{"program": "{source}", "edits": []}}}}')
    for until in (1, 2):
        bank.run(tmp_path / "out", start, until, 3)
    assert len((tmp_path / "out/log.jsonl").read_text().splitlines()) == 2
    # Every source reached the bank of both cycles, and every part's cost is known.
    tried = [json.loads(x) for x in (tmp_path / "out/edits.jsonl").open()]
    assert {(x["cycle"], x["did"][0]["edit"]) for x in tried} >= {(c, k) for c in (0, 1) for k in ("model", "tuned")}  # fmt: skip
    costs = [json.loads(x) for x in (tmp_path / "out/costs.jsonl").open()]
    assert [(x["cycle"], x["part"]) for x in costs] == [(c, p) for c in (0, 1) for p in ("talk", "tune", "bank", "teams", *(("questions", "outside") if c == 0 else ()))]  # fmt: skip
    assert (
        all(x["cpu"] > 0 for x in costs if x["part"] != "outside")
        and costs[0]["output_tokens"] == 5
    )
    assert asked and not list((tmp_path / "out/inbox").iterdir())
    assert len(json.loads((tmp_path / "out/states.json").read_text())) == 9 * len(bank.GAMES)
    kinds = [json.loads(x) for x in (tmp_path / "out/contests.jsonl").open()]
    assert {x["generation"] for x in kinds} == {0, 1}
    # Two cycles of two generations of two knockouts, with 31 contests each, and then the team questions.
    assert sum(x["game"] == "gold" for x in kinds) > 2 * 2 * 2 * 31
    answers = [json.loads(x) for x in (tmp_path / "out/questions.jsonl").open()]
    assert [(x["cycle"], x["game"]) for x in answers] == [(c, g) for c in (0,) for g in bank.GAMES for _ in range(2)]  # fmt: skip
    assert all(len(set(x["team"])) == 3 for x in answers if "failed" not in x)


class Stub:
    """A run whose battles are made up. A program is a list of names, each worth a known number of points."""

    def __init__(self, out, worth):
        (out / "inbox").mkdir()
        (out / "trial").mkdir()
        self.out, self.worth, self.programs = out, worth, ["start"]
        self.rng, self.asked, self.noise = np.random.default_rng(3), [], 7

    def path(self, k):
        file = self.out / f"{k}.txt"
        file.write_text(self.programs[k])
        return str(file)

    def source(self, k):
        return self.programs[k]

    @property
    def players(self):
        return [dict(parents=[])] * len(self.programs)

    def add(self, text, **_):
        self.programs.append(text)
        return len(self.programs) - 1

    def value(self, file):
        # A name counts once per fault: "cure" and "cure:again" mend the same one.
        faults = {w.split(":")[0] for w in file.read_text().split()}
        return sum(self.worth.get(w, 0) for w in faults)

    def slots(self, rng, teams, weights, count):
        return [None] * count

    def watched(self, player, copies, slots, keep=False):
        own = self.value(player)
        self.asked.append((player.read_text(), [f.read_text() for f in copies], len(slots)))
        gaps = [self.rng.normal(self.value(f) - own, self.noise, len(slots)) for f in copies]
        same = np.array([self.play(f) == self.play(player) for f in copies])
        errors = ["crash" if "crash" in f.read_text() else None for f in copies]
        return np.where(same[:, None], 0, gaps), np.where(same, 0, 0.25), errors, []

    def play(self, file):
        # Names that start with "dead" never change a choice.
        return [w for w in file.read_text().split() if not w.startswith("dead")]

    def scores(self, files, slots):
        return np.array([self.rng.normal(50 + self.value(f), 20, len(slots)) for f in files])


def cycled(tmp_path, monkeypatch, worth, picked, end="", cuts=()):
    """One cycle in which the first test picks the edits `picked`. Returns the run, its row in the log and what is left.

    The program ends with `end`, and `cuts` are pairs of text to replace that seemed to change nothing.
    """
    names = list(worth)
    world = Stub(tmp_path, worth)
    base = "start " + " ".join(f"p{k} -" for k in range(len(names))) + end
    world.programs = [base]
    bases = [base.replace(f"p{k} -", f"p{k} {n}") for k, n in enumerate(names)]
    edits = [dict(edit=bank.spans(base, x), did=[dict(edit="swap")]) for x in bases]
    shorter = [dict(edit=bank.spans(base, base.replace(a, b)), did=[dict(edit="cut", new=a)]) for a, b in cuts]  # fmt: skip
    n = len(names)
    monkeypatch.setattr(bank, "rivals", lambda *_: None)
    monkeypatch.setattr(bank, "size", len)
    monkeypatch.setattr(bank, "PRICE", 0)
    monkeypatch.setattr(bank, "supply", lambda *_: (edits, shorter))
    monkeypatch.setattr(
        bank, "judge", lambda *_: (list(picked), np.array([k for k in range(n) if k not in picked]), np.ones(n), np.full(n, 0.2))
    )  # fmt: skip
    leaders = dict(line=0)
    left = bank.cycle(world, None, {}, leaders, "line", [], 0)
    (row,) = map(json.loads, (tmp_path / "log.jsonl").open())
    return world, row, [x["edit"][0][2] for x in left], leaders


def test_an_edit_that_was_only_lucky_is_taken_out_again(tmp_path, monkeypatch):
    world, row, left, leaders = cycled(
        tmp_path, monkeypatch, dict(good=3, luck=-1, harm=-3, idle=0), (0, 1, 2)
    )
    new = world.programs[leaders["line"]]
    assert row["won"] and row["picked"] == 3 and len(row["taken"]) == 1
    assert "good" in new and "luck" not in new and "harm" not in new
    # The estimate that later prompts show comes from the new battles.
    assert (
        abs(row["hoped"] - 3) < 1 and "idle" in left and "good" not in left and "harm" not in left
    )
    # Each copy has one more of the edits than the one before.
    player, copies, contests = world.asked[0]
    assert not any(x in player for x in ("good", "luck", "harm")) and contests == bank.AGAIN
    assert [[x for x in ("good", "luck", "harm") if x in c] for c in copies] == [["good"], ["good", "luck"], ["good", "luck", "harm"]]  # fmt: skip


def test_a_fault_with_two_cures_still_gets_cured(tmp_path, monkeypatch):
    # Without either of them the finished program is as good, so leaving out one at a time would drop both.
    worth = {"cure": 3, "cure:again": 3, "idle": 0}
    world, row, left, leaders = cycled(tmp_path, monkeypatch, worth, (0, 1))
    new = world.programs[leaders["line"]].split()
    assert row["won"] and "cure" in new


def test_edits_of_a_program_that_did_not_win_stay_in_the_bank(tmp_path, monkeypatch):
    monkeypatch.setattr(Stub, "scores", lambda self, files, slots: np.full((2, len(slots)), 50.0))
    world, row, left, leaders = cycled(tmp_path, monkeypatch, dict(good=3, idle=0), (0,))
    assert not row["won"] and leaders["line"] == 0 and sorted(left) == ["good", "idle"]


def generations(tmp_path, monkeypatch, seed):
    """The true points gained in six cycles by a line whose edits are worth little, some good and some bad."""
    worth = {f"g{k}": 0.2 for k in range(8)} | {f"b{k}": -0.2 for k in range(8)}
    tmp_path.mkdir()
    world = Stub(tmp_path, worth)
    world.rng, world.noise = np.random.default_rng(seed), bank.NOISE**0.5
    base = "start " + " ".join(f"p{k} -" for k in range(len(worth)))
    world.programs = [base]
    monkeypatch.setattr(bank, "rivals", lambda *_: None)
    monkeypatch.setattr(bank, "acts", lambda *_: [[]])
    monkeypatch.setattr(bank, "size", len)
    monkeypatch.setattr(bank, "PRICE", 0)
    monkeypatch.setattr(bank, "BATTLES", 24000)

    def supply(world, rng, teams, leader, *_):
        # Every name that is out may come in, and every name that is in may go out.
        now, rows = world.source(leader), []
        for k, n in enumerate(worth):
            new = now.replace(f"p{k} -", f"p{k} {n}") if n not in now else now.replace(f"p{k} {n}", f"p{k} -")  # fmt: skip
            rows.append(dict(edit=bank.spans(now, new), did=[dict(edit="swap", new=n)]))
        return rows, []

    monkeypatch.setattr(bank, "supply", supply)
    leaders = dict(line=0)
    for number in range(6):
        bank.cycle(world, None, {}, leaders, "line", [], number)
    return world.value(Path(world.path(leaders["line"])))


def test_generations_sort_out_what_one_noisy_check_cannot_prove(tmp_path, monkeypatch):
    # Every edit is worth a third of the last check's error. All the good ones together are worth 1.6 points. Asking for
    # a gain of two errors, as this loop once did, got 0.24 of them.
    gains = [generations(tmp_path / str(k), monkeypatch, k) for k in range(4)]
    assert np.mean(gains) > 0.6 and min(gains) > 0


def test_a_change_is_tried_again_after_the_leader_was_trimmed(tmp_path, monkeypatch):
    world = Stub(tmp_path, {})
    world.programs = ["old rule x dead y", "new rule x dead y", "new rule x y"]
    monkeypatch.setattr(Stub, "players", [dict(parents=[], line="line"), dict(parents=[0]), dict(parents=[1], line="line")])  # fmt: skip
    monkeypatch.setattr(bank, "parts", lambda base, edit: [[x] for x in edit])
    got = {bank.apply(world.programs[2], x["edit"]) for x in bank.pieces(world, "line", 2, [])}
    assert "old rule x y" in got


@pytest.mark.parametrize("wins", [True, False])
def test_text_without_effect_goes_whether_or_not_an_edit_won(tmp_path, monkeypatch, wins):
    # The middle cut does change battles, though the positions it was first tried in did not show it.
    end, cuts = " dead1 x rare y dead2 z", [("dead1 ", ""), ("rare ", ""), ("dead2 ", "")]
    worth = dict(good=3 if wins else -3, idle=0)
    world, row, left, leaders = cycled(tmp_path, monkeypatch, worth, (0,), end, cuts)
    new = world.programs[leaders["line"]]
    assert row["won"] == wins and ("good" in new) == wins
    assert new.endswith(" x rare y z") and [x[0]["new"] for x in row["cut"]] == ["dead1 ", "dead2 "]
    # An edit that is still in the bank fits the shorter program.
    assert "idle" in left and row["new"] == leaders["line"]
    # The proof comes from battles that did not choose the cuts.
    assert world.asked[-1][2] == bank.AGAIN


def test_a_cut_that_crashes_stays_out(tmp_path, monkeypatch):
    cuts = [("dead1 ", "crash"), ("dead2 ", "")]
    world, row, _, leaders = cycled(tmp_path, monkeypatch, dict(idle=0), (), " dead1 x dead2 z", cuts)  # fmt: skip
    assert world.programs[leaders["line"]].endswith(" dead1 x z")


@needs
def test_an_edit_of_several_places_is_also_judged_in_parts():
    base = "const a = 1;\nconst b = 2;\nconst c = 3;\nmodule.exports = {act: s => a + b + c};\n"
    child = base.replace("1", "10").replace("2", "20").replace("3", "30")
    got = {bank.apply(base, e) for e in bank.parts(base, bank.spans(base, child))}
    single = {base.replace(x, x + "0") for x in "123"}
    assert got == single | {child.replace(x + "0", x) for x in "123"}
    # An edit of one place has no parts.
    assert bank.parts(base, bank.spans(base, base.replace("a = 1", "a = 1 + 5"))) == []
    # A part that uses what another part defines does not stand alone.
    needy = base.replace("const c", "const d = 4;\nconst c").replace("a + b", "a * d + b")
    alone = {bank.apply(base, e) for e in bank.parts(base, bank.spans(base, needy))}
    assert not any("* d" in x for x in alone)


def test_a_cycle_that_was_cut_short_loses_no_edit_and_logs_nothing_twice(tmp_path, monkeypatch):
    world = SimpleNamespace(players=[None])
    state = dict(world=world, rng=None, leaders=dict(a=0), banks=dict(a=[]), teams={}, cycle=1)
    (tmp_path / "state.pkl").write_bytes(pickle.dumps(state))
    (tmp_path / "log.jsonl").write_text('{"cycle": 0}\n')
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox/a-1-0.json").write_text('{"line": "a"}')
    stops = iter([True, False])

    def cycle(world, rng, teams, leaders, name, old, number):
        with (tmp_path / "log.jsonl").open("a") as f:
            f.write(json.dumps(dict(cycle=number)) + "\n")
        if next(stops):
            raise KeyboardInterrupt
        return []

    monkeypatch.setattr(bank, "cycle", cycle)
    monkeypatch.setattr(bank, "MODEL", "")
    monkeypatch.setattr(bank, "OUTSIDE", 0)
    monkeypatch.setattr(bank, "QUESTIONS", 0)
    monkeypatch.setattr(bank, "GAMES", [])
    monkeypatch.setattr(bank, "tuned", lambda *_: [])
    monkeypatch.setattr(battles, "Workers", lambda *_: SimpleNamespace(cpu=0))
    with pytest.raises(KeyboardInterrupt):
        bank.run(tmp_path, None, 2, 1)
    assert (tmp_path / "inbox/a-1-0.json").exists()
    bank.run(tmp_path, None, 2, 1)
    assert (tmp_path / "adopted/a-1-0.json").exists() and not list((tmp_path / "inbox").iterdir())
    assert [json.loads(x)["cycle"] for x in (tmp_path / "log.jsonl").open()] == [0, 1]


def test_a_changed_number_can_be_changed_again():
    for value, text in ((1.0, "1.000"), (0.00006594, "0.00006594"), (0.123456, "0.1235"), (31.0, "31.00")):  # fmt: skip
        assert tune.decimal(value) == text
        assert tune.NUMBER.fullmatch(text)


def test_edits_already_judged_against_this_leader_are_known(tmp_path):
    world = SimpleNamespace(out=tmp_path)
    assert bank.judged(world, "a", 5) == set()
    log = [dict(cycle=0, line="a", leader=4), dict(cycle=1, line="a", leader=5), dict(cycle=1, line="b", leader=5)]  # fmt: skip
    tried = [dict(cycle=c, line=n, edit=[[c, c + 1, n]]) for c, n in ((0, "a"), (1, "a"), (1, "b"))]
    (tmp_path / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
    (tmp_path / "edits.jsonl").write_text("".join(json.dumps(x) + "\n" for x in tried))
    # An edit that failed beside an older leader may still help this one.
    assert bank.judged(world, "a", 5) == {bank.key([(1, 2, "a")])}


def test_half_the_contests_are_against_the_starting_players():
    players = [dict(how=h) for h in ("anchor", "start", "tree", "tree", "tree")]
    p = bank.rivals(SimpleNamespace(players=players), dict(a=3, b=4))
    assert p.tolist() == [0.25, 0.25, 0.25, 0.125, 0.125]
    # Before any program has led and lost, today's leaders stand in for past ones.
    p = bank.rivals(SimpleNamespace(players=players[:2]), dict(a=1))
    assert p.tolist() == [0.25, 0.75]


def test_wins_are_counted_over_both_sides_and_a_broken_program_gets_none():
    asked = []

    class Workers:
        def ask(self, jobs, limit):
            asked.extend(jobs)
            won = [[1, 1, 0.5, 0], None, None]
            return [dict(ok=[(w, 0) for w in x]) if x else dict(error="broke a rule") for x in won[: len(jobs)]]  # fmt: skip

    slots = [dict(rules="r", x="X", y="Y", seed=k) for k in (1, 2)]
    good, bad = bank.fight(Workers(), [("a", "z", slots), ("b", "z", slots)])
    assert good == [100, 25] and np.isnan(bad).all() and len(bad) == 2
    assert [(g["team"], g["rival"], g["seed"]) for g in asked[0]["games"]] == [("X", "Y", 1), ("Y", "X", 1), ("X", "Y", 2), ("Y", "X", 2)]  # fmt: skip

    class Broken:
        def ask(self, jobs, limit):
            return [dict(error="crash", fault=1)]

    # A fault of the opponent must not count against the program.
    with pytest.raises(RuntimeError, match="Opponents failed.*z"):
        bank.fight(Broken(), [("a", "z", slots)])


@needs
def test_a_letter_that_only_removes_dead_code_shortens_the_leader(tmp_path, monkeypatch):
    """Real battles, from the inbox to the next leader. The edit is one that Sonnet wrote and the loop threw away."""
    for name, value in dict(BANK=4, ROUNDS=1, BATTLES=40, AGAIN=20, CHECK=4, WATCH=9).items():
        monkeypatch.setattr(bank, name, value)
    (source := tmp_path / "race.js").write_text(
        RACE.replace("    return v + 0.02", "    if (a.heal && hit < 0.32) v *= HEALT;\n    return v + 0.02")
        .replace("const ILL", "const HEALT = 1;\nconst ILL")
    )  # fmt: skip
    (start := tmp_path / "start.json").write_text(f'{{"race": {{"program": "{source}", "edits": []}}}}')  # fmt: skip
    s = bank.begin(tmp_path / "out", start, 5)
    world, leaders = s["world"], s["leaders"]
    world.workers = battles.Workers(tmp_path, 3)
    old = world.source(leaders["race"])
    assert old.count("HEALT") == 2
    (tmp_path / "out/inbox").mkdir()
    (tmp_path / "out/inbox/race-0-0.js").write_text("".join(x for x in old.splitlines(True) if "HEALT" not in x))  # fmt: skip
    (tmp_path / "out/inbox/race-0-0.json").write_text(json.dumps(dict(line="race", leader=leaders["race"], idea="Drop code without effect")))  # fmt: skip
    bank.cycle(world, s["rng"], s["teams"], leaders, "race", [], 0)
    (row,) = map(json.loads, (tmp_path / "out/log.jsonl").open())
    assert row["cut"][0][0]["idea"] == "Drop code without effect"
    assert "HEALT" not in world.source(leaders["race"]) and bank.size(world.source(leaders["race"])) < bank.size(old)  # fmt: skip


@needs
def test_an_edit_seen_to_act_stays_in_the_bank_when_the_watched_states_miss_it(
    tmp_path, monkeypatch
):
    """A rare edit can miss every watched state. Its conversation, or an earlier cycle, saw it act."""
    monkeypatch.setattr(bank, "BANK", 4)
    monkeypatch.setattr(bank, "TABLE", 0)
    (start := tmp_path / "start.json").write_text(
        f'{{"race": {{"program": "{battles.HERE / "general/race.js"}", "edits": []}}}}'
    )
    s = bank.begin(tmp_path / "out", start, 5)
    world, leader = s["world"], s["leaders"]["race"]
    base, own = world.source(leader), ["same"]
    monkeypatch.setattr(bank.coevolve, "meet", lambda *_: [])
    monkeypatch.setattr(bank, "acts", lambda _, states, files: [own] * len(files))
    seen, other, never = ([(a, b, "0")] for a, b in tune.genes(base)[:3])
    old = [dict(edit=e, did=[dict(edit="model", new=n)], moved=m) for e, n, m in ((seen, "a", 0.02), (other, "b", 0.01), (never, "c", 0))]  # fmt: skip
    found, cuts = bank.supply(world, s["rng"], s["teams"], leader, [], old, None)
    assert [(x["did"][0]["new"], x["moved"]) for x in found] == [("a", 0.02), ("b", 0.01)]
    assert not {"a", "b"} & {x["did"][0]["new"] for x in cuts}


@needs
def test_copies_that_act_alike_share_a_battle_and_get_the_result_of_their_own(tmp_path):
    """Replays shared between copies give what each copy gets in a battle of its own, and one bad copy harms no other."""
    from pokemon.evolve.coevolve import Teams

    start = tmp_path / "start.json"
    source = tmp_path / "race.js"
    source.write_text(RACE)
    start.write_text(f'{{"race": {{"program": "{source}", "edits": []}}}}')
    s = bank.begin(tmp_path / "out", start, 5)
    world = s["world"]
    assert isinstance(s["teams"]["gold"], Teams)
    world.workers = battles.Workers(tmp_path, 2)
    slots = world.slots(np.random.default_rng(1), s["teams"], bank.rivals(world, s["leaders"]), 8)
    bodies = dict(
        last="return s.actions.length - 1;", same="return s.actions.length - 1; ",
        first="return 0;", late="if (s.turn > 2) throw Error('late'); return s.actions.length - 1;",
        endless="if (s.turn > 2) for (;;); return 0;",
    )  # fmt: skip
    files = []
    for name, body in bodies.items():
        files.append(tmp_path / f"{name}.js")
        files[-1].write_text(f"module.exports = {{act: s => {{ {body} }}}};\n")
    player = world.path(s["leaders"]["race"])
    gaps, share, errors, _ = world.watched(player, files, slots)
    assert errors[:3] == [None] * 3 and errors[3] == "late" and "Too much work" in errors[4]
    assert (gaps[0] == gaps[1]).all() and gaps[0].any() and (gaps[0] != gaps[2]).any()
    # The same as whole battles of each copy and of the player.
    for k in (0, 2):
        for x, gap in zip(slots, gaps[k], strict=True):
            ask = dict(job="match", rules=x["rules"], turns=300, against=world.path(x["rival"]),
                       games=[dict(team=a, rival=b, seed=x["seed"]) for a, b in ((x["x"], x["y"]), (x["y"], x["x"]))])  # fmt: skip
            mine, own = (
                sum(left for *_, left in r["ok"])
                for r in world.workers.ask([ask | dict(player=str(p)) for p in (files[k], player)])
            )
            assert abs(50 * (mine - own) - gap) < 1e-9


@needs
def test_workers_stay_up_between_requests_and_stop_with_their_owner(tmp_path):
    workers = battles.Workers(tmp_path, 1)
    ask = [dict(job="generated", rules="gen3customgame", seeds=[])]
    workers.ask(ask)
    (process,) = workers.live
    workers.ask(ask)
    assert workers.live == [process] and process.poll() is None
    process.kill()
    process.wait()
    assert workers.ask(ask) and workers.live != [process]
    process = workers.live[0]
    del workers
    assert process.poll() is not None


def test_tuning_moves_the_numbers_that_matter_the_right_way(tmp_path, monkeypatch):
    world = Stub(tmp_path, {})
    world.programs = ["const x = [0.5, 0.5, 0.5, 0.5];\nmodule.exports = {act: s => 0};\n"]
    # The first number should grow and the second shrink. The others do nothing.
    numbers = lambda text: np.log([float(text[a:b]) for a, b in tune.genes(text)])  # noqa: E731
    world.value = lambda file: float(numbers(file.read_text()) @ [8, -8, 0, 0])
    monkeypatch.setattr(bank, "rivals", lambda *_: None)
    edits = bank.tuned(world, np.random.default_rng(2), {}, dict(line=0), "line")
    assert [x["did"][0]["edit"] for x in edits] == ["tuned"] * len(bank.STEPS)
    for step, x in zip(bank.STEPS, edits, strict=True):
        up, down, *rest = numbers(bank.apply(world.source(0), x["edit"])) - np.log(0.5)
        assert abs(up - 2 * step) < 0.01 and abs(down + 2 * step) < 0.01
        assert all(abs(r) <= 2 * step + 0.01 for r in rest)


def test_a_run_takes_its_constants_from_its_folder_and_logs_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(bank, "BANK", 400)
    bank.settings(tmp_path, 0)
    bank.settings(tmp_path, 1)
    (tmp_path / "settings.json").write_text('{"BANK": 50}')
    bank.settings(tmp_path, 2)
    rows = [json.loads(x) for x in (tmp_path / "changes.jsonl").open()]
    assert [(x["cycle"], x["constants"]["BANK"]) for x in rows] == [(0, 400), (2, 50)] and bank.BANK == 50  # fmt: skip
    (tmp_path / "settings.json").write_text('{"BNAK": 50}')
    with pytest.raises(ValueError, match="BNAK"):
        bank.settings(tmp_path, 3)


@needs
def test_every_leader_meets_the_outside_player_in_the_same_contests(tmp_path):
    from pokemon.evolve.coevolve import Teams

    teams = {"gold": Teams("gold", np.random.default_rng(1))}
    file = battles.HERE / "general/race.js"
    asked = outside.jobs(tmp_path, teams, {1: file, 2: file}, 3)
    # Later cycles have other teams in the run, and this must not change.
    teams["gold"].now = teams["gold"].draw(np.random.default_rng(9), 32)
    assert asked == outside.jobs(tmp_path, teams, {1: file, 2: file}, 3)
    by = {tuple(x["job"]): x["request"] for x in asked}
    assert len(by) == 2 * 3 * 2
    for (name, g, k, seat), q in by.items():
        other = by["2" if name == "1" else "1", g, k, seat]
        same = ("team", "rival", "seed", "aiSeed", "rivalAiSeed", "rivalPlayer")
        assert all(q[x] == other[x] for x in same) and q["player"] != other["player"]
        assert by[name, g, k, 1 - seat]["team"] == q["rival"]


def test_the_ledger_shares_the_cost_of_a_bank_between_its_sources(tmp_path):
    def write(name, *rows):
        (tmp_path / name).write_text("".join(json.dumps(dict(line="a") | x) + "\n" for x in rows))

    def edit(cycle, kind, m, taken):
        return dict(cycle=cycle, did=[dict(edit=kind, new="a-0-1")], m=m, s=0.3, taken=taken)

    write("log.jsonl", dict(cycle=0, won=True), dict(cycle=1, won=False))
    write(
        "edits.jsonl",
        edit(0, "model", 1.0, True), edit(0, "number", 5.0, False), edit(0, "comparison", 0.5, True), edit(0, "number", -1, False),
        edit(1, "tuned", 2.0, True), edit(1, "model", 0.1, False) | dict(did=[dict(edit="model", new="by-hand")]),
    )  # fmt: skip
    write(
        "costs.jsonl",
        dict(cycle=0, part="talk", cpu=3600, output_tokens=70), dict(cycle=0, part="bank", cpu=14400),
        dict(cycle=1, part="tune", cpu=7200), dict(cycle=1, part="bank", cpu=3600), dict(cycle=1, part="teams", line=None, cpu=9),
    )  # fmt: skip
    table = [x.split(" | ")[1:] for x in ledger.sources(tmp_path).splitlines()[2:]]
    assert table == [
        ["1", "1", "+1.00 ± 0.30", "2.0", "70"],
        # A cycle that did not beat its leader gained nothing, but it cost something.
        ["1", "0", "+0.00 ± 0.00", "2.5", "0"],
        ["0", "0", "+0.00 ± 0.00", "0.0", "0"],
        ["3", "1", "+0.50 ± 0.30", "3.0", "0"],
        ["1", "0", "+0.00 ± 0.00", "0.5", "0"],
    ]


def test_a_team_question_is_met_by_the_best_members_that_fit():
    def fact(name, types, stats=500, legendary=False):
        return dict(name=name, types=types, stats=stats, legendary=legendary)

    facts = [fact("A", ["Water"]), fact("B", ["Water", "Bug"]), fact("C", ["Fire"], 600, True), fact("D", ["Bug"]),
             fact("A", ["Water"]), fact("E", ["Rock"], 300)]  # fmt: skip

    def best(**question):
        return questions.fill(questions.ask(question), facts, [2, 0, 4, 1, 3, 5])

    assert best() == (0, 1, 2)
    # The same species cannot be there twice, whatever its set.
    assert best(legendaries=0) == (0, 1, 3)
    assert best(distinct_types=True) == (0, 2, 3)
    assert best(include=["E"]) == (0, 2, 5)
    assert best(include=["E"], types=["Water", "Bug"]) is None
    assert best(types=["Fire"]) is None


def test_a_run_takes_in_new_games_and_leaves_the_teams_it_has(tmp_path, monkeypatch):
    made = []
    monkeypatch.setattr(bank, "Teams", lambda g, rng: made.append(g) or f"new {g}")
    s = dict(teams=dict(emerald="old emerald", gold="old gold"), rng=None)
    monkeypatch.setattr(bank, "GAMES", ["gold", "blue"])
    assert bank.playing(s) == dict(gold="old gold", blue="new blue") and made == ["blue"]
    # A game that is left out for a while keeps its teams.
    assert set(s["teams"]) == {"emerald", "gold", "blue"}
    bank.playing(s)
    assert made == ["blue"]


def test_contests_are_shared_out_evenly_between_games_and_kinds_of_teams():
    class Fake:
        now = np.zeros((4, 3), int)

        def __init__(self, game):
            self.pool = SimpleNamespace(
                team=lambda p: (game, int(p[0])), spec=dict(rules=dict(simulator=game))
            )

        def draw(self, rng, k):
            return np.ones((k, 3), int)

    world = object.__new__(bank.Arena)
    for n in (2, 4, 5):
        slots = world.slots(
            np.random.default_rng(1), {g: Fake(g) for g in "abcde"[:n]}, np.ones(1), 20 * n
        )
        kinds = [x["x"] for x in slots]
        assert {k: kinds.count(k) for k in kinds} == {
            (g, r): 10 for g in "abcde"[:n] for r in (0, 1)
        }


@needs
def test_programs_and_teams_evolve_in_every_game(tmp_path, monkeypatch):
    """Real battles against every old player, new sets and a knockout, in all five games."""
    monkeypatch.setattr(bank, "GAMES", list(tournament.GAMES))
    (tmp_path / "race.js").write_text(RACE)
    (start := tmp_path / "start.json").write_text(f'{{"race": {{"program": "{tmp_path / "race.js"}", "edits": []}}}}')  # fmt: skip
    s = bank.begin(tmp_path / "out", start, 5)
    world, rng, teams = s["world"], s["rng"], bank.playing(s)
    assert list(teams) == list(tournament.GAMES)
    world.workers = battles.Workers(tmp_path, 3)
    slots = world.slots(rng, teams, np.ones(4) / 4, 40)
    for k, x in enumerate(slots):
        x["rival"] = k // 5 % 4
    won = world.scores([tmp_path / "race.js"], slots)
    assert not np.isnan(won).any() and {x["rules"] for x in slots} == {
        x["rules"] for x in tournament.GAMES.values()
    }
    for game, t in teams.items():
        bank.evolve_teams(world, rng, t, np.array([0, 0, 0, 1.0]), 0)
        worker, count = Worker(battles.DEPS), t.n
        try:
            for i in range(12):
                t.pool.vary(rng, i, worker)
        finally:
            worker.close()
        assert t.n > count, game


@needs
def test_the_old_players_can_play_every_pokemon_of_every_game(tmp_path):
    """One player failed only with a Pokémon whose ability halves its attack, which ended a run after several minutes."""
    workers, old = battles.Workers(tmp_path, 4), bank.coevolve.ANCHORS
    asked = []
    for game in tournament.GAMES:
        pool = bank.Teams(game, np.random.default_rng(1)).pool
        order = [int(i) for i in np.random.default_rng(2).permutation(len(pool.sets))]
        order += order[:3]
        for i in range(0, len(order) - 2, 3):
            # Each Pokémon of the three starts once for each old player.
            for k in range(3):
                team = pool.team([*order[i + k : i + 3], *order[i : i + k]])
                asked += [
                    dict(job="match", rules=pool.spec["rules"]["simulator"], turns=300, player=mine, against=other,
                         games=[dict(team=team, rival=team, seed=[i, k, 3, 4])])
                    for mine, other in zip(old, (*old[1:], old[0]), strict=True)
                ]  # fmt: skip
    failed = {
        (q["rules"], q["games"][0]["team"][0]["species"], q["player"], q["against"], r["error"])
        for q, r in zip(asked, workers.ask(asked), strict=True)
        if "ok" not in r
    }
    assert not failed


THINK = dict(guesses=2, turns=2, margin=0.05, slip=0.2, sure=1.0)


@needs
def test_a_leader_looks_ahead_with_the_known_players_as_its_library(tmp_path):
    """The file that meets Kakuna plays whole battles by itself, with the settings and players it was given."""
    (tmp_path / "race.js").write_text(RACE)
    (start := tmp_path / "start.json").write_text(f'{{"race": {{"program": "{tmp_path / "race.js"}", "edits": []}}}}')  # fmt: skip
    s = bank.begin(tmp_path / "out", start, 5)
    world, teams = s["world"], bank.playing(s)
    assert bank.known(world, s["leaders"], 3)["library"] == ["", "plan", "estimate", "gen3"]
    q = outside.jobs(tmp_path, {"gold": teams["gold"]}, {3: tmp_path / "race.js"}, 1, bank.known(world, s["leaders"], 3) | THINK)[0]["request"]  # fmt: skip
    code = """const S = process.argv[2], {Battle, Dex} = require(S), q = JSON.parse(process.argv[3]);
    const b = new Battle({formatid: "gen2customgame", format: {...Dex.formats.get("gen2customgame"), debug: false}, seed: [1, 2, 3, 4],
      p1: {name: "a", team: q.team}, p2: {name: "b", team: q.rival}});
    const me = require(q.file).create({seed: 7});
    for (let n = 0; n < 8 && !b.ended; n++) { b.sides.forEach((x, i) => { if (x.activeRequest && !x.activeRequest.wait && !x.choose(i ? "default" : me(x))) throw Error(x.choice.error); }); b.commitChoices(); }
    console.log(b.turn);"""
    (tmp_path / "enter.js").write_text(code)
    x = dict(team=q["team"], rival=q["rival"], file=q["localPlayers"][q["player"]])
    done = subprocess.run(["node", tmp_path / "enter.js", battles.DEPS / "showdown/dist/sim", json.dumps(x)], capture_output=True, text=True)  # fmt: skip
    assert done.returncode == 0 and int(done.stdout) > 3, done.stderr[-800:]


def test_results_against_the_outside_player_are_not_reused_for_other_settings(tmp_path):
    from pokemon.evolve.coevolve import Teams

    teams = {"gold": Teams("gold", np.random.default_rng(1))}
    file = {1: battles.HERE / "general/race.js"}
    names = [outside.jobs(tmp_path, teams, file, 1, think)[0]["job"][0] for think in (None, {}, dict(margin=0.1), dict(margin=0.2))]  # fmt: skip
    assert (
        len(set(names)) == 4 and names[0] == "1" and all(n.startswith("1-ahead") for n in names[1:])
    )


@needs
def test_the_final_test_scores_every_leader_against_the_first_one(tmp_path, monkeypatch):
    monkeypatch.setattr(bank, "GAMES", ["gold"])
    (tmp_path / "race.js").write_text(RACE)
    (start := tmp_path / "start.json").write_text(f'{{"race": {{"program": "{tmp_path / "race.js"}", "edits": []}}}}')  # fmt: skip
    out = tmp_path / "out"
    s = bank.begin(out, start, 5)
    first = s["leaders"]["race"]
    text = s["world"].source(first)
    # One copy that plays the same, and one that always takes its last action.
    s["world"].add(text + "\n", how="tree", parents=[first], line="race")
    bad = "module.exports = {act: s => s.actions.length - 1};\n"
    s["leaders"]["race"] = s["world"].add(bad, how="tree", parents=[first], line="race")
    s["world"].workers = None
    (out / "state.pkl").write_bytes(pickle.dumps(s))
    found = bank_final.main(out, 9, 5, 40, 3)
    same, worse = found["programs"]
    assert (same["gain"], same["error"], same["last"]) == (0, 0, False)
    assert worse["last"] and worse["gain"] < -3 * worse["error"] and worse["gold"]["gain"] == worse["gain"]  # fmt: skip
    # The first teams are made again, and here they are also the last ones.
    np.testing.assert_array_equal(bank.Teams("gold", np.random.default_rng(5)).now, s["teams"]["gold"].now)  # fmt: skip


def outside_run(run):
    """The log of a run whose leader wins more against Kakuna after four cycles."""
    found = lambda won, over=None: dict(won=won, error=2.0, contests=80) | (dict(over=over) if over else {})  # noqa: E731  # fmt: skip
    rows = [
        # An old run did not measure its starting programs.
        dict(cycle=0, leaders=dict(a=5), found={"5": found(41.0), "5-ahead-x": found(60.0)}),
        dict(cycle=2, starts=dict(a=4, b=6), leaders=dict(a=5, b=6), found={"4": found(40.0), "5": found(42.0, [2.0, 1.5]), "6": found(50.0)}),
        dict(cycle=4, starts=dict(a=4, b=6), leaders=dict(a=9, b=6), found={"4": found(40.0), "9": found(47.0, [7.0, 1.6]), "6": found(50.0)}),
    ]  # fmt: skip
    (run / "outside.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


def test_the_picture_shows_wins_against_the_outside_player_per_cycle(tmp_path):
    from pokemon.evolve import progress

    outside_run(tmp_path)
    a, b = (progress.points(tmp_path)[k] for k in ("a", "b"))
    assert a["start"] == (40.0, 2.0) and a["over"] == [7.0, 1.6]
    assert a["leaders"] == [(0, 41.0, 2.0), (2, 42.0, 2.0), (4, 47.0, 2.0)]
    # A line that still plays its starting program has gained nothing.
    assert b["start"] == (50.0, 2.0) and b["over"] is None
    progress.draw(tmp_path, tmp_path / "p.png")
    assert (tmp_path / "p.png").stat().st_size > 10000


def test_a_player_is_compared_with_another_contest_by_contest(tmp_path, monkeypatch):
    from pokemon.evolve.coevolve import Teams

    def play(code, asked, rows, count):
        # Player 1 wins what player 2 wins, and one contest more.
        jobs = [json.loads(x)["job"] for x in asked.open()]
        rows.write_text("".join(json.dumps(dict(job=j, won=int(j[2] % 2 or (j[0] == "1" and j[2] == 0)))) + "\n" for j in jobs))  # fmt: skip

    monkeypatch.setenv("KAKUNA_HOME", str(tmp_path))
    monkeypatch.setattr(outside.inside, "build", lambda *_: None)
    monkeypatch.setattr(outside.inside, "play", play)
    teams = {"gold": Teams("gold", np.random.default_rng(1))}
    file = battles.HERE / "general/race.js"
    found = outside.check(tmp_path / "o", teams, {1: file, 2: file}, 10, 1, over={1: 2})
    assert (found["1"]["won"], found["2"]["won"]) == (60, 50) and "over" not in found["2"]
    # The contests that both win say nothing about the difference, so its error is far below that of either.
    assert found["1"]["over"] == [10.0, 10.0] and found["1"]["error"] > 16


@needs
def test_a_rare_failure_of_a_player_in_the_run_costs_a_contest_and_not_the_run(tmp_path):
    from pokemon.evolve.coevolve import Teams

    world = bank.Arena(tmp_path)
    world.workers = battles.Workers(tmp_path, 2)
    world.add("", old="plan", how="anchor", parents=[])
    teams = {"gold": Teams("gold", np.random.default_rng(1))}
    (file := tmp_path / "race.js").write_text(RACE)
    copy = tmp_path / "copy.js"
    copy.write_text(RACE.replace("sleep: 0.8", "sleep: 0.1"))
    slots = [dict(x, rival=0) for x in world.slots(np.random.default_rng(3), teams, np.ones(1), 30)]
    whole = world.watched(file, [copy], slots)[0]
    ask = world.workers.ask

    def failing(rows, *a):
        out = ask(rows, *a)
        return [dict(error="boom", fault=1) if q["games"][0]["seed"] == slots[4]["seed"] else r for q, r in zip(rows, out, strict=True)]  # fmt: skip

    world.workers.ask = failing
    gaps, _, errors, _ = world.watched(file, [copy], slots)
    whole[0, 4] = 0
    assert errors == [None] and (gaps == whole).all()
    with pytest.raises(RuntimeError, match="boom"):
        world.watched(file, [copy], slots[4:8])


THROWS = "function act() { throw Error('boom in act'); }\nmodule.exports = {act};\n"


def arena(tmp_path, source):
    from pokemon.evolve.coevolve import Teams, World

    (tmp_path / "players").mkdir()
    world = World(tmp_path)
    world.workers = battles.Workers(tmp_path, 1)
    world.add(source, how="start", parents=[])
    return world, Teams("gold", np.random.default_rng(1))


@needs
def test_a_program_that_fails_while_positions_are_recorded_says_why(tmp_path):
    from pokemon.evolve.coevolve import meet

    world, teams = arena(tmp_path, THROWS)
    with pytest.raises(RuntimeError, match="boom in act"):
        meet(world, np.random.default_rng(1), {"gold": teams}, 0, count=1)


@needs
def test_lost_battles_are_counted_and_their_error_is_shown(tmp_path, capsys):
    world, teams = arena(tmp_path, THROWS)
    rules = teams.pool.spec["rules"]["simulator"]
    row = (0, 0, rules, teams.pool.team(teams.now[0]), teams.pool.team(teams.now[1]), [1, 2, 3, 4])
    assert world.battle([row, row]) == [None, None]
    assert "2 battles lost: boom in act" in capsys.readouterr().out


def test_an_edit_can_turn_a_sum_into_a_difference_and_drop_a_minus():
    from pokemon.evolve.coevolve import trees

    mother = (
        "function act(x) {\n  let y = 2;\n  let s = 0;\n  s += y;\n"
        '  let w = "a";\n  w += "b";\n  return x[w] * -0.5 * s;\n}\nmodule.exports = {act};\n'
    )
    children = [c["child"] for c in trees([dict(how="change", mother=mother, seed=k) for k in range(300)])]  # fmt: skip
    assert any("s -= y;" in c for c in children)
    assert any("* 0.5 *" in c for c in children)
    assert not any('w -= "b"' in c for c in children)


def test_removing_dead_code_leaves_the_other_lines_as_they_were():
    from pokemon.evolve.coevolve import trees

    mother = (
        "// one\nlet a = 1;\n\n// two\nlet unused = 2;\n\n"
        "function act() {\n\n  let dead = 3;\n  return a;\n}\nmodule.exports = {act};\n"
    )
    [out] = trees([dict(how="clean", mother=mother)])
    assert out["child"] == mother.replace("let unused = 2;\n", "").replace("  let dead = 3;\n", "")


@needs
@pytest.mark.xfail(strict=True, reason="rulebook.js compares with one guess of the foe's speed")
def test_the_order_of_moves_is_unclear_when_the_foes_speed_could_be_either_side(tmp_path):
    # Our 299 is over 1.1 times the guess for a Flygon (257), but a fast Flygon has 328.
    flygon = dict(species="Flygon", moves=["tackle"], ability="Levitate", level=100)
    ours = flygon | dict(nature="Serious", evs={"spe": 252})
    theirs = flygon | dict(nature="Jolly", evs={"spe": 252})
    player = tmp_path / "first.js"
    player.write_text("function act() { return 0; }\nmodule.exports = {act};\n")
    games = [dict(team=[ours], rival=[theirs], seed=[1, 2, 3, 4])]
    asked = dict(job="states", rules="gen3", turns=1, player=str(player), against="plan", games=games)  # fmt: skip
    [reply] = battles.Workers(tmp_path, 1).ask([asked])
    first = reply["ok"][0][0]
    assert first["faster"][0][0] == 0.5


def small_table(tmp_path, seed=7):
    """A leader, two battles against the old planner and a table of what each choice in them is worth."""
    from pokemon.evolve import table
    from pokemon.evolve.coevolve import Teams

    leader = tmp_path / "players/0.js"
    leader.parent.mkdir(exist_ok=True)
    leader.write_text(RACE)
    world = bank.Arena(tmp_path)
    world.add("", old="plan", how="anchor", parents=[])
    world.workers = battles.Workers(tmp_path, 2)
    rng = np.random.default_rng(1)
    slots = world.slots(rng, {"gold": Teams("gold", rng)}, np.ones(1), 2)
    return world, leader, table.make(world, leader, slots, positions=3, repeats=2, seed=seed)


@needs
def test_the_table_scores_a_program_by_the_options_it_would_pick(tmp_path):
    from pokemon.evolve import table

    world, leader, made = small_table(tmp_path)
    rows = made["rows"]
    assert made["battles"] == 4 and len(rows) == 12
    # The leader's own choice is worth nothing over itself, also when replayed like any other option.
    assert all((r["advantage"][r["own"]] == 0).all() for r in rows)
    assert any(r["advantage"].any() for r in rows)
    own = table.choices(world, made, [leader])[0]
    assert all(own[r["at"]] == r["own"] for r in rows)
    assert table.score(made, own) == 0
    # A program that differs in one position of the table gets that option's advantage, as often as it was sampled.
    r = max(rows, key=lambda r: abs(r["advantage"].mean(1)).max())
    j = int(abs(r["advantage"].mean(1)).argmax())
    other = list(own)
    other[r["at"]] = j
    assert table.score(made, other) == pytest.approx(
        100 * r["weight"] * r["advantage"][j].mean() / 4
    )
    last = tmp_path / "last.js"
    last.write_text("module.exports = {act: s => s.actions.length - 1};\n")
    broken = tmp_path / "broken.js"
    broken.write_text("module.exports = {act: s => { throw Error('no'); }};\n")
    scores = table.scores(world, made, [leader, last, broken])
    assert scores[0] == 0 and scores[1] != 0 and np.isnan(scores[2])


@needs
def test_the_same_seed_gives_the_same_table(tmp_path):
    def flat(seed):
        *_, made = small_table(tmp_path, seed)
        return np.concatenate([r["advantage"].ravel() for r in made["rows"]])

    first = flat(7)
    assert np.array_equal(first, flat(7))
    assert not np.array_equal(first, flat(8))


@needs
def test_most_of_a_bank_comes_from_the_top_of_a_table_and_the_rest_by_chance(tmp_path, monkeypatch):
    for name, value in dict(BANK=10, WATCH=3, TABLE=3, MANY=4, UNRANKED=0.2).items():
        monkeypatch.setattr(bank, name, value)
    start, source = tmp_path / "start.json", tmp_path / "race.js"
    source.write_text(RACE)
    start.write_text(f'{{"race": {{"program": "{source}", "edits": []}}}}')
    s = bank.begin(tmp_path / "out", start, 5)
    world = s["world"]
    world.workers = battles.Workers(world.out, 2)
    teams = {"gold": s["teams"]["gold"]}
    leader = s["leaders"]["race"]
    weights = bank.rivals(world, s["leaders"])
    old = [dict(edit=[(0, 0, "let waiting = 1;\n")], did=[dict(edit="model", new="w")], moved=0.1)]
    rows, _ = bank.supply(world, np.random.default_rng(1), teams, leader, [], old, weights)
    assert len(rows) == 10
    # An edit that waited from last time keeps its place and carries no mark.
    assert rows[0]["edit"] == old[0]["edit"] and "pick" not in rows[0]
    by = {how: [x["score"] for x in rows[1:] if x["pick"] == how] for how in ("table", "random")}
    assert len(by["table"]) >= 6 and 1 <= len(by["random"]) <= 3
    assert np.mean(by["table"]) > np.mean(by["random"])
    json.dumps(rows)
