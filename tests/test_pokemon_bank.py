import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from pokemon.evolve import bank, battles, tune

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
    for name, value in dict(BANK=12, ROUNDS=2, BATTLES=200, CHECK=8, WATCH=9, BREEDS=2).items():
        monkeypatch.setattr(bank, name, value)
    source = tmp_path / "race.js"
    source.write_text(RACE)
    start = tmp_path / "start.json"
    start.write_text(f'{{"race": {{"program": "{source}", "edits": []}}}}')
    for until in (1, 2):
        bank.run(tmp_path / "out", start, until, 3)
    assert len((tmp_path / "out/log.jsonl").read_text().splitlines()) == 2
    assert len(json.loads((tmp_path / "out/states.json").read_text())) == 9 * len(battles.GAMES)
    kinds = [json.loads(x) for x in (tmp_path / "out/contests.jsonl").open()]
    assert {x["generation"] for x in kinds} == {0, 1}
    # Two cycles of two generations of two knockouts, with 31 contests each.
    assert sum(x["game"] == "gold" for x in kinds) == 2 * 2 * 2 * 31


class Stub:
    """A run whose battles are made up. A program is a list of names, each worth a known number of points."""

    def __init__(self, out, worth):
        (out / "inbox").mkdir()
        (out / "trial").mkdir()
        self.out, self.worth, self.programs = out, worth, ["start"]
        self.rng, self.asked = np.random.default_rng(3), []

    def path(self, k):
        file = self.out / f"{k}.txt"
        file.write_text(self.programs[k])
        return str(file)

    def source(self, k):
        return self.programs[k]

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
        gaps = [self.rng.normal(self.value(f) - own, 7, len(slots)) for f in copies]
        return np.array(gaps), np.full(len(copies), 0.25), [None] * len(copies), []

    def scores(self, files, slots):
        return np.array([self.rng.normal(50 + self.value(f), 20, len(slots)) for f in files])


def cycled(tmp_path, monkeypatch, worth, picked):
    """One cycle in which the first test picks the edits `picked`. Returns the run, its row in the log and what is left."""
    names = list(worth)
    world = Stub(tmp_path, worth)
    base = "start " + " ".join(f"p{k} -" for k in range(len(names)))
    world.programs = [base]
    bases = [base.replace(f"p{k} -", f"p{k} {n}") for k, n in enumerate(names)]
    edits = [dict(edit=bank.spans(base, x), did=[dict(edit="swap")]) for x in bases]
    n = len(names)
    monkeypatch.setattr(bank, "rivals", lambda *_: None)
    monkeypatch.setattr(bank, "size", len)
    monkeypatch.setattr(bank, "PRICE", 0)
    monkeypatch.setattr(bank, "supply", lambda *_: edits)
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


def test_a_cycle_that_was_cut_short_loses_no_edit_and_logs_nothing_twice(tmp_path, monkeypatch):
    world = SimpleNamespace(players=[None])
    state = dict(world=world, rng=None, leaders=dict(a=0), banks=dict(a=[]), teams={}, cycle=1)
    (tmp_path / "state.pkl").write_bytes(pickle.dumps(state))
    (tmp_path / "log.jsonl").write_text('{"cycle": 0}\n')
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox/a-1-0.json").write_text("{}")
    stops = iter([True, False])

    def cycle(world, rng, teams, leaders, name, old, number):
        with (tmp_path / "log.jsonl").open("a") as f:
            f.write(json.dumps(dict(cycle=number)) + "\n")
        if next(stops):
            raise KeyboardInterrupt
        return []

    monkeypatch.setattr(bank, "cycle", cycle)
    monkeypatch.setattr(battles, "Workers", lambda *_: None)
    with pytest.raises(KeyboardInterrupt):
        bank.run(tmp_path, None, 2, 1)
    assert (tmp_path / "inbox/a-1-0.json").exists()
    bank.run(tmp_path, None, 2, 1)
    assert (tmp_path / "adopted/a-1-0.json").exists() and not list((tmp_path / "inbox").iterdir())
    assert [json.loads(x)["cycle"] for x in (tmp_path / "log.jsonl").open()] == [0, 1]


def test_a_changed_number_can_be_changed_again():
    for value, text in ((1.0, "1.0"), (0.00006594, "0.00006594"), (0.123456, "0.1235"), (31.0, "31.0")):  # fmt: skip
        assert bank.decimal(value) == text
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
    with pytest.raises(RuntimeError, match="Opponent z"):
        bank.fight(Broken(), [("a", "z", slots)])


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
