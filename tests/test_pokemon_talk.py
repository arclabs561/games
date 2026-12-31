"""The conversation in which a language model edits a leader, and the history that it reads."""

import json
import re
import subprocess

import numpy as np
import pytest

from pokemon.evolve import bank, battles, fields, humans, ledger, talk
from tests import pokemon_trios

RACE = battles.HERE / "general/race.js"
needs = pytest.mark.skipif(not (battles.DEPS / "showdown").exists(), reason="needs the simulator")


def edit(old: str, new: str, idea: str = "Hit harder") -> str:
    return f"### Edit 1\nIDEA: {idea}\nEXPECT: attack instead of switch\n```\n<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n```\n"


def test_an_edit_in_a_reply_becomes_a_changed_program():
    source = "const A = 1.5;\nconst B = 2;\n"
    (x,) = talk.read(
        "Some thoughts.\n\n" + edit("const A = 1.5;  //~ 9 edits, -1.2 ± 0.5", "const A = 3;")
    )
    assert (x["idea"], x["expect"]) == ("Hit harder", "attack instead of switch")
    assert talk.fit(source, x) == "const A = 3;\nconst B = 2;\n"
    (x,) = talk.read(edit("const B = 2;\n", ""))
    assert talk.fit(source, x).strip() == "const A = 1.5;"


@pytest.mark.parametrize(
    "reply, why",
    [
        (edit("const", "let"), "occurs 2 times"),
        (edit("const C = 1;", "x"), "occurs 0 times"),
        (edit("", "x"), "occurs 0 times"),
        (edit("const A = 1;", "x", idea=""), "no IDEA"),
        ("### Edit\nIDEA: x\n<<<<<<< SEARCH\nconst A = 1;\n", "no complete SEARCH"),
        (
            edit("const A = 1;", "x") + "<<<<<<< SEARCH\nA = 1\n=======\ny\n>>>>>>> REPLACE",
            "overlap",
        ),
    ],
)
def test_an_edit_that_does_not_fit_says_why(reply, why):
    with pytest.raises(ValueError, match=why):
        talk.fit("const A = 1;\nconst B = 2;\n", talk.read(reply)[0])


def test_a_number_or_a_name_is_only_found_whole():
    source = "if (me.hp > 0.45 && x.hpLost < 10.4) go(0.4);\n"
    (x,) = talk.read(edit("0.4", "0.5"))
    assert talk.fit(source, x) == source.replace("go(0.4)", "go(0.5)")
    (x,) = talk.read(edit("hp", "maxhp"))
    assert talk.fit(source, x) == source.replace("me.hp", "me.maxhp")


def rows(gaps, a="attack", b="switch", start=0):
    return [dict(copy=0, contest=start + i, a=a, b=b, state={}, gap=g) for i, g in enumerate(gaps)]


def test_swaps_name_the_choice_that_did_better_and_leave_out_noise():
    rng = np.random.default_rng(1)
    good, noise = rng.normal(0.3, 0.2, 60), rng.normal(0, 0.2, 60) * np.tile([1, -1], 30)
    text = ledger.swaps(rows(good) + rows(noise - noise.mean(), b="heal"))
    (line,) = [x for x in text.splitlines() if "attack" in x]
    assert re.search(r"\| switch \| attack \| 60 \| \+(2[5-9]|3[0-5]) ", line)
    assert ledger.swaps(rows(good[:5])) == ""


def test_many_edits_that_change_one_battle_count_as_one_battle():
    rng = np.random.default_rng(2)
    once = rows(rng.normal(0.1, 0.3, 40))
    error = [re.findall(r"± (\d+)", ledger.swaps(x)) for x in (once, once * 25)]
    assert error[0] == error[1]


def test_history_marks_the_line_that_edits_harm_even_after_it_moved(tmp_path):
    source = "let a = 1;\nlet b = 2;\n"
    (tmp_path / "players").mkdir()
    (tmp_path / "players/3.js").write_text(source)
    at = source.index("2")
    past = [dict(cycle=0, line="x", edit=[(at, at + 1, str(n))], did=[dict(edit="number", old="2", new=str(n))],
                 m=-2.0, s=0.5, taken=False) for n in range(3, 13)]  # fmt: skip
    past.append(
        past[0]
        | dict(
            edit=[(8, 9, "7")], did=[dict(edit="model", new="n", idea="Count what is left")], m=1.0
        )
    )
    (tmp_path / "edits.jsonl").write_text("".join(json.dumps(x) + "\n" for x in past))
    (tmp_path / "log.jsonl").write_text(
        json.dumps(dict(cycle=0, line="x", leader=3, taken=[])) + "\n"
    )
    notes, text = ledger.edits(tmp_path, "x", "// new first line\n" + source)
    assert list(notes) == [3] and notes[3].startswith("10 edits, -")
    assert "+1.0 ± 0.5, judged in new battles: Count what is left" in text


def test_a_line_that_evolution_rewrote_shows_what_stood_there_first(tmp_path):
    first = "let own = move.priority;\nif (fainted) return 0;\nlet a = 0.5;\n\nlet end = 1;\n"
    second = "let own = 9;\nlet a = 0.7;\n\nlet end = 1;\n"
    third = "let own = 9 + b;\nlet a = 0.7;\n\nlet extra = 2;\nlet end = 1;\n"
    (tmp_path / "players").mkdir()
    (tmp_path / "before-x.js").write_text(first)
    (tmp_path / "players/3.js").write_text(second)
    (tmp_path / "log.jsonl").write_text(json.dumps(dict(cycle=0, line="x", leader=3, taken=[])) + "\n")  # fmt: skip
    notes, text = ledger.edits(tmp_path, "x", third)
    # The first text counts, not the one in between. A tuned number or a new line is no such case.
    assert notes == {1: "evolution (earlier run) made this from: let own = move.priority;"}
    assert "- `if (fainted) return 0;`" in text
    # A line that came back is as it was.
    assert ledger.origins([first, second, first]) == ({}, [])


def test_people_and_the_program_are_compared_in_the_same_words_and_situations():
    mon = dict(hp=1.0, status="none", fainted=False)
    hit = dict(kind="move", attack=True, heal=0, myStats={})
    state = dict(forced=False, active=0, foeActive=0, mine=[mon, mon], foes=[mon], unseen=1, actions=[hit, dict(kind="switch", to=1)])  # fmt: skip
    hurt = state | dict(mine=[mon | dict(hp=0.3), mon])
    states = [state] * 30 + [hurt] * 30 + [state | dict(forced=True)] * 9
    people = {
        "in all positions": dict(switch=[0.17, 0.11, 0.002], attack=[0.58, 0.575, 0.003]),
        "yours has under half its HP": dict(switch=[0.17, 0.12, 0.003]),
        "you have fewer Pokémon left": dict(switch=[0.3, 0.1, 0.003]),
    }
    text = humans.rows(states, [1] * 15 + [0] * 45 + [1] * 9, people)
    assert "| in all positions | switch | 17% | 11% | 25% ±" in text
    assert "| yours has under half its HP | switch | 17% | 12% | 0% ±" in text
    # Attacks hardly differ, and the program never had fewer left.
    assert "attack" not in text and "fewer" not in text
    # The recorded table covers every situation, and its choices add up.
    known = json.loads(humans.FILE.read_text())
    assert known.keys() == humans.SITUATIONS.keys()
    for shares in known.values():
        for k in (0, 1):
            assert abs(sum(x[k] for x in shares.values()) - 1) < 0.01


def test_history_keeps_the_clearest_ideas_when_there_are_many(tmp_path):
    talks = [dict(line="x", idea=f"idea {n}.", m=0.01 * n, s=0.5) for n in range(30)]
    talks.append(dict(line="x", idea="a clear loss", m=-1.2, s=0.1))
    talks.append(dict(line="x", idea="no change at all", m=0.0, s=0.0))
    (tmp_path / "talks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in talks))
    _, text = ledger.edits(tmp_path, "x", "let a = 1;\n")
    assert "a clear loss" in text and "idea 29." in text and "idea 0." not in text
    assert text.count("tried in a conversation") == ledger.IDEAS and "- 7 more" in text


def test_history_adds_up_one_idea_that_was_tried_in_other_words(tmp_path):
    order = [
        "Turn order follows priority and then speed. A Pokémon knocked out before it acts does nothing.",
        "The order of a turn comes from priority, then from speed; whoever is knocked out first does nothing.",
        "Use the real turn order: priority before speed. A knocked out Pokémon does not act.",
    ]
    others = [
        "Healing is worth less when the foe removes more than it restores.",
        "Entry hazards pay off once for each opponent that has yet to come in.",
        "A boost adds less the more boosts there are already.",
    ]
    old, new = "let first = 9;", "let first = own.priority;"
    talks = [dict(cycle=c, line="x", idea=t, m=-1.0 - 0.2 * c, s=0.2, replace=[[old, new]]) for c, t in enumerate(order)]  # fmt: skip
    talks += [dict(cycle=9, line="x", idea=t, m=0.3, s=0.2, replace=[[f"let {k} = 1.5;", ""]]) for k, t in zip(("heal", "trap", "rise"), others, strict=True)]  # fmt: skip
    (tmp_path / "talks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in talks))
    _, text = ledger.edits(tmp_path, "x", "let a = 1;\n")
    (line,) = [x for x in text.splitlines() if "tried 3 times" in x]
    assert "-1.2 ± 0.1" in line and "best -1.0" in line and order[0] in line
    assert not any(t in text for t in order[1:]) and all(t in text for t in others)


def test_history_shows_the_wording_that_worked_and_the_one_that_failed(tmp_path):
    # Two edits of the same line with much the same words are one idea.
    same = dict(cycle=0, line="x", s=0.2, replace=[["let first = 9;", "let first = order;"]])
    talks = [
        same | dict(idea="Use the real turn order for every action.", m=-2.0),
        same | dict(idea="Use the real turn order only for healing.", m=0.8),
    ]
    (tmp_path / "talks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in talks))
    _, text = ledger.edits(tmp_path, "x", "let a = 1;\n")
    (line,) = [x for x in text.splitlines() if "tried 2 times" in x]
    assert "best +0.8" in line and "only for healing" in line
    assert "worst -2.0: Use the real turn order for every action." in line


def test_tries_of_one_idea_in_the_same_battles_do_not_make_it_surer():
    tries = [dict(m=-1.0, s=0.2, cycle=4) for _ in range(9)]
    assert ledger.together(tries) == pytest.approx((-1.0, 0.2))
    apart = [x | dict(cycle=c) for c, x in enumerate(tries)]
    assert ledger.together(apart) == pytest.approx((-1.0, 0.2 / 3))


def test_the_prompt_tells_the_type_and_range_of_every_field():
    state = dict(
        turn=3, forced=False, give=[[0.5, 2.0]], mine=[dict(hp=1.0, status="none", stats=dict(attack=1))],
        actions=[dict(kind="move", damage=0.4), dict(kind="switch", to=1)],
    )  # fmt: skip
    other = state | dict(turn=9, mine=[dict(hp=0.25, status="burn", stats={})], unseen=2)
    text = fields.table([[state], [other]])
    rows = {x.split(" | ")[0].strip("| `"): x for x in text.splitlines()}
    assert "2 positions" in text
    assert "3 to 9" in rows["turn"] and "0.25 to 1" in rows["mine[i].hp"]
    assert "- false: `forced`" in text and "- 0.4: `actions[k, move].damage`" in text
    assert '"none" 50%, "burn" 50%' in rows["mine[i].status"]
    # A field that is not always there would be undefined.
    _, half = fields.table([state, other, other | dict(unseen=1)]).split("`unseen` | ")
    assert (
        half.startswith("whole number, 1 to 2")
        and "there in 67%, else undefined" in half.split("\n")[0]
    )
    assert pokemon_trios.unexplained([[state]], "`turn`, `forced`, `give`, `mine`, `hp`, `stats`, `kind`, `damage`, `to`, `actions`, attack") == ["mine[i].status"]  # fmt: skip


@needs
def test_a_conversation_gives_errors_back_and_sends_the_best_version_to_the_bank(tmp_path):
    (tmp_path / "players").mkdir()
    rng, world = np.random.default_rng(3), bank.Arena(tmp_path)
    world.workers = battles.Workers(tmp_path, 3)
    (clean,) = bank.trees([dict(how="clean", mother=RACE.read_text())])
    leader = world.add(clean["child"], how="start", parents=[], line="race")
    teams = {g: bank.Teams(g, rng) for g in battles.TWO_GAMES}
    slots = world.slots(rng, teams, np.ones(1), 6)
    # Always taking the last action surely changes battles.
    (value,) = re.findall(r"^.*\breturn\b.*indexOf.*$", world.source(leader), re.M)[-1:]
    good = edit(value, "  return s.actions.length - 1;", "Take the last")
    bad = edit(value, '  const x = "earthquake";\n' + value, "Name a move") + edit(
        "nowhere", "x", "Nowhere"
    )
    asked = []

    def say(text):
        asked.append(text)
        return good + bad

    tried = talk.talk(world, "race", leader, slots, say, 0)
    assert len(asked) == talk.ROUNDS and len(tried) == 3 * talk.ROUNDS
    assert "earthquake" in asked[1] and "occurs 0 times" in asked[1] and "It changed" in asked[1]
    assert "{" + "program}" not in asked[0] and value.strip() in asked[0]
    # The same reply again is not played again.
    assert "tried exactly this before" in asked[2] or tried[0]["joined"]
    first = tried[0]
    assert (
        first["share"] > 0
        and abs(sum(x["gap"] for x in first["facts"]) * 50 / len(slots) - first["m"]) < 1e-6
    )
    # The edit loses, so it neither joins the program nor reaches the bank.
    assert first["m"] < 0 and not any(x["joined"] for x in tried)
    assert "stays as it was" in asked[1] and not list((tmp_path / "inbox").iterdir())


@needs
def test_a_clear_gain_joins_the_program_and_the_next_edit_builds_on_it(tmp_path):
    (tmp_path / "players").mkdir()
    rng, world = np.random.default_rng(3), bank.Arena(tmp_path)
    world.workers = battles.Workers(tmp_path, 3)
    good = RACE.read_text()
    (value,) = re.findall(r"^.*\breturn\b.*indexOf.*$", good, re.M)[-1:]
    broken = good.replace(value, "  return s.actions.length - 1;")
    clean = [x["child"] for x in bank.trees([dict(how="clean", mother=m) for m in (good, broken)])]
    rival, leader = (world.add(c, how="start", parents=[], line="race") for c in clean)
    assert rival != leader
    teams = {g: bank.Teams(g, rng) for g in battles.TWO_GAMES}
    slots = world.slots(rng, teams, np.array([1, 0]), 12)
    replies = iter([edit("return s.actions.length - 1;", value.strip(), "Take the best"),
                    edit(value.strip(), "const last = 1;\n  " + value.strip(), "Say one more thing"), "", ""])  # fmt: skip
    asked = []
    tried = talk.talk(world, "race", leader, slots, lambda t: asked.append(t) or next(replies), 0)
    assert [x["joined"] for x in tried] == [True, False]
    assert "is now in the program" in asked[1] and value.strip() in asked[1]
    assert "never chose anything else" in asked[2] and "found no edit" in asked[3]
    found = bank.ideas(world, "race", leader)
    assert [x["did"][0]["idea"] for x in found] == ["Take the best"]
    # The bank starts from what the conversation saw of the edit.
    n, total, _ = found[0]["known"]
    assert n == tried[0]["n"] and abs(total / n - tried[0]["m"]) < 1e-9
    assert value.strip() in bank.apply(world.source(leader), found[0]["edit"])


@needs
def test_removing_code_without_effect_is_a_result_and_not_an_error(tmp_path):
    (tmp_path / "players").mkdir()
    rng, world = np.random.default_rng(3), bank.Arena(tmp_path)
    world.workers = battles.Workers(tmp_path, 3)
    leader = world.add("const HEALT = 1;\n" + RACE.read_text(), how="start", parents=[], line="race")  # fmt: skip
    teams = {g: bank.Teams(g, rng) for g in battles.TWO_GAMES}
    replies, asked = iter([edit("const HEALT = 1;\n", "", "It does nothing"), "", "", ""]), []
    (x,) = talk.talk(world, "race", leader, world.slots(rng, teams, np.ones(1), 6), lambda t: asked.append(t) or next(replies), 0)  # fmt: skip
    assert not x.get("error") and x["share"] == 0 and x["cost"] < 0 and x["joined"]
    assert "changed no choice" in asked[1] and "is now in the program" in asked[1]
    assert [e["did"][0]["idea"] for e in bank.ideas(world, "race", leader)] == ["It does nothing"]


@needs
def test_a_leader_with_a_fault_of_its_own_is_not_put_to_the_model(tmp_path):
    (tmp_path / "players").mkdir()
    world = bank.Arena(tmp_path)
    leader = world.add("const u = structuredClone({});\n" + RACE.read_text(), how="start", parents=[], line="race")  # fmt: skip
    with pytest.raises(ValueError, match="structuredClone"):
        talk.talk(world, "race", leader, [], pytest.fail, 0)


@needs
def test_an_edit_that_needs_an_earlier_one_is_only_sent_with_it(tmp_path, monkeypatch):
    (tmp_path / "players").mkdir()
    world = bank.Arena(tmp_path)
    leader = world.add(RACE.read_text(), how="start", parents=[], line="race")
    source = world.source(leader)
    (value,) = re.findall(r"^.*\breturn\b.*indexOf.*$", source, re.M)[-1:]
    replies = iter([edit(value, "  const rise = 0;\n" + value, "Define it"),
                    edit(value, "  if (rise) return 0;\n" + value, "Use it"), "", ""])  # fmt: skip

    def attempt(world, player, slots, edits, folder, before):
        for x in edits:
            program = talk.fit(player.read_text(), x)
            x.update(program=program, m=2.0, s=0.1, n=300, cost=0.0, share=0.5, facts=[], gaps=np.full(300, 2.0))  # fmt: skip

    monkeypatch.setattr(talk, "attempt", attempt)
    monkeypatch.setattr(talk, "prompt", lambda *_: "")
    monkeypatch.setattr(talk, "answer", lambda *_: "")
    talk.talk(world, "race", leader, [dict(rival=0)] * 300, lambda _: next(replies), 0)
    sent = [f.read_text() for f in (tmp_path / "inbox").glob("*.js")]
    assert len(sent) == 2 and all("const rise" in x for x in sent)
    # The two together are worth both gains and carry both ideas.
    notes = [json.loads(f.read_text()) for f in sorted((tmp_path / "inbox").glob("*.json"))]
    assert [x["idea"] for x in notes] == ["Define it", "Define it Then: Use it"]
    assert [x["known"] for x in notes] == [[300, 600.0, 1200.0], [300, 1200.0, 4800.0]]
    assert [x["moved"] for x in notes] == [0.5, 0.5]


def test_an_edit_plays_until_its_error_is_small_and_a_clear_loser_stops_early():
    rng, played = np.random.default_rng(5), []

    class World:
        def watched(self, player, files, slots, keep):
            played.append((list(files), slots[0], len(slots)))
            true = dict(rare=(0.0, 0.5), wide=(0.5, 8.0), bad=(-5.0, 8.0), breaks=(0.0, 8.0))
            gaps = np.array([rng.normal(*true[f], len(slots)) for f in files])
            errors = ["crash" if f == "breaks" else None for f in files]
            facts = [dict(copy=c, contest=0) for c in range(len(files))]
            return gaps, np.full(len(files), 0.5), errors, facts

    names = ["rare", "wide", "bad", "breaks"]
    got = dict(zip(names, talk.measure(World(), None, names, list(range(6000))), strict=True))  # ty: ignore[invalid-argument-type]
    assert [got[n]["n"] for n in ("rare", "bad", "breaks")] == [300, 300, 300]
    # An error of 0.2 with a spread of 8 takes 1,600 contests, so the third doubling is enough.
    assert (
        got["wide"]["n"] == 2400 and got["wide"]["s"] < talk.ERROR and got["wide"]["share"] == 0.5
    )
    assert got["breaks"]["error"] == "crash"
    # Contests follow on from each other, and each fact names its own.
    assert [(first, count) for _, first, count in played] == [
        (0, 300),
        (300, 300),
        (600, 600),
        (1200, 1200),
    ]
    assert [x["contest"] for x in got["wide"]["facts"]] == [0, 300, 600, 1200]
    # A small set of contests ends the trial even if the error is still large.
    assert talk.measure(World(), None, ["wide"], list(range(50)))[0]["n"] == 50  # ty: ignore[invalid-argument-type]


def test_a_swap_seen_once_is_no_typical_position():
    state = dict(seen=dict(active=0, foeActive=0, forced=True, turn=1, mine=[], foes=[], unseen=0, actions=[{}, {}]), picks=(0, 1))  # fmt: skip
    often = [x | state for x in rows([0.1] * 8)]
    once = [x | state for x in rows([-3.0], a="heal")]
    assert (
        len(talk.examples(often + once)) == 1
        and "attack instead of switch" in talk.examples(often + once)[0]
    )
    assert "heal instead of switch" in talk.examples(once)[0]


def test_a_run_tells_who_wrote_each_piece_of_its_leader(tmp_path):
    before = "let a = 1;\nlet b = 2;\nlet c = 3;\nlet d = 4;\n"
    start = before.replace("b = 2", "b = 7")
    (tmp_path / "players").mkdir()
    (tmp_path / "before-x.js").write_text(before)
    (tmp_path / "players/0.js").write_text(start)

    def edit(a, b, taken=True, **did):
        at = start.index(a)
        return dict(cycle=0, line="x", edit=[(at, at + len(a), b)], did=[did], m=1.0, s=0.5, taken=taken)  # fmt: skip

    past = [
        edit("1", "8", edit="model", new="x-0-1", idea="Raise it"),
        edit("4", "6", edit="number", old="4", new="6"),
        edit("c = 3", "c = foe.hp", edit="model", new="x-seed-1", idea="Look at the foe"),
        edit("let d", "var d", taken=False, edit="swap"),
    ]
    end = "let a = 8;\nlet b = 7;\nlet c = foe.hp;\nlet d = 6;\n"
    # The clean-up after a win may still drop a line.
    (tmp_path / "players/2.js").write_text(end.replace("let b = 7;\n", ""))
    (tmp_path / "edits.jsonl").write_text("".join(json.dumps(x) + "\n" for x in past))
    (tmp_path / "log.jsonl").write_text(json.dumps(dict(cycle=0, line="x", leader=0, won=True, new=2)) + "\n")  # fmt: skip
    text, who = ledger.authors(tmp_path, "x")
    assert text == (tmp_path / "players/2.js").read_text() and len(who) == len(text)
    assert who[text.index("8")] == "language model" and who[text.index("6")] == "random edits"
    # An edit that we put in by hand is no find of the run, though a model wrote it.
    assert who[text.index("foe")] == "given by us" and who[text.index("let d")] == "start"
    report = ledger.wrote(tmp_path, "x")
    assert "- `let c = foe.hp;` given by us" in report and "Look at the foe" in report
    assert "`let a = 8;` language model" in report
    names = {x["name"]: x["joined"] for x in ledger.totals(tmp_path)}
    assert names["given by us"] == 1 and names["language model"] == 1

    # Before the first win only the earlier run has changed anything.
    (tmp_path / "log.jsonl").write_text(json.dumps(dict(cycle=0, line="x", leader=0, won=False, new=0)) + "\n")  # fmt: skip
    text, who = ledger.authors(tmp_path, "x")
    assert who[text.index("7")] == "earlier run" and set(who) == {"start", "earlier run"}


def test_the_table_of_human_play_can_be_left_out(monkeypatch):
    monkeypatch.setattr(talk.bank, "PEOPLE", 0)
    assert talk.beside_people(None, None, None) == ""  # ty: ignore[invalid-argument-type]


def test_a_conversation_costs_what_its_last_reply_reports(monkeypatch):
    totals = iter((0.5, 0.8))

    def run(command, **_):
        reply = dict(result="ok", session_id="a", total_cost_usd=next(totals), usage=dict(output_tokens=10))  # fmt: skip
        return subprocess.CompletedProcess(command, 0, json.dumps(reply), "")

    monkeypatch.setattr(subprocess, "run", run)
    say = talk.claude("haiku")
    say("one"), say("two")
    assert dict(say.used) == dict(output_tokens=20, dollars=0.8)
