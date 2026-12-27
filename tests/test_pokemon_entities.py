import json
import re
import shutil
import subprocess
from collections import Counter

import numpy as np
import pytest

from pokemon.evolve import battles, coevolve, entities

pytestmark = pytest.mark.skipif(
    not (battles.DEPS / "showdown/dist/sim").is_dir() or not shutil.which("sandbox-exec"),
    reason="Requires frontier-setup and macOS",
)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    world = entities.run(out, seed=3, workers=2, generations=2, size=6, cups=2, games=("emerald",))
    return out, world


def test_an_entity_is_born_once_and_dies_once(run):
    _, world = run
    for e in world.all:
        lived = sorted(e["fit"])
        assert lived == list(range(e["born"], lived[-1] + 1))
        assert e["died"] in (None, lived[-1])
    for g in range(3):
        assert sum(g in e["fit"] for e in world.all) == 6


def test_a_child_has_genes_of_its_parents_or_a_logged_mutation(run):
    _, world = run
    kids = [e for e in world.all if e["parents"]]
    assert kids
    for e in kids:
        a, b = (world.all[i] for i in e["parents"])
        assert e["born"] - 1 in a["fit"] and e["born"] - 1 in b["fit"]
        u = world.games["emerald"]
        known = {u.number(m): m for p in (a, b) for m in p["teams"]["emerald"]}
        numbers = [u.number(m) for m in e["teams"]["emerald"]]
        assert len(set(numbers)) == 3
        assert len(set(numbers) - set(known)) <= ("emerald: new " in e["how"])
        assert not any(u.faults(m) for m in e["teams"]["emerald"])


def test_fitness_is_the_rounds_won_without_even_matches(run):
    out, world = run
    files = [out / "generations" / str(g) / "matches.jsonl" for g in range(3)]
    rows = [json.loads(x) | {"generation": g} for g, f in enumerate(files) for x in f.open()]
    # Five of six leave each of the two knockouts.
    assert [sum(r["generation"] == g for r in rows) for g in range(3)] == [10] * 3
    for e in world.all:
        for g, fit in e["fit"].items():
            won = [r for r in rows if r["generation"] == g and r["winner"] == e["id"]]
            assert fit == sum(not r["even"] for r in won) / 2


def test_two_that_never_attack_play_even(tmp_path):
    w = entities.World(tmp_path, 1, 9, ("emerald",))
    idle = {"emerald": [m | dict(moves=["splash"]) for m in w.games["emerald"].team(w.rng)]}
    live = [w.born(entities.program(w.rng), idle, 0) for _ in range(2)]
    assert w.cups(live, 2) == {0: 0, 1: 0}


def test_a_good_player_and_a_good_team_are_told_apart(tmp_path):
    w = entities.World(tmp_path, 2, 8, ("emerald",))
    good = entities.HEAD + "    v += 1.0 * (a.damage || 0) * (a.accuracy || 0);\n" + entities.TAIL
    bad = entities.HEAD + "    v -= 1.0 * (a.damage || 0);\n" + entities.TAIL
    weak = w.games["emerald"].team(w.rng)
    weak = [m | dict(moves=["return", "growl"], level=40) for m in weak]
    strong = [m | dict(level=60) for m in weak]
    a, b = w.born(good, {"emerald": weak}, 0), w.born(bad, {"emerald": strong}, 0)
    w.cups([a, b], 6)
    assert a["skill"][0] > 65 and b["skill"][0] < 35
    c, d = w.born(good, {"emerald": weak}, 0), w.born(good, {"emerald": strong}, 0)
    fit = w.cups([c, d], 6)
    assert c["power"][0] < 35 and d["power"][0] > 65 and fit[d["id"]] == 1
    assert 30 < c["skill"][0] < 70


def test_strengths_are_found_whoever_met_whom():
    rng = np.random.default_rng(2)
    play, team = rng.normal(0, 1, 10), rng.normal(0, 1, 10)
    rows = []
    for _ in range(200):
        p, q = rng.choice(10, 2, replace=False)
        x, y = ((p, q), (q, p))[rng.integers(2)]
        chance = 1 / (1 + np.exp(-(play[p] + team[x] - play[q] - team[y])))
        rows.append((int(p), int(x), int(q), int(y), int(rng.binomial(12, chance)), 12))
    found = entities.strengths(rows)
    for real, got in zip((play, team), found, strict=True):
        assert np.corrcoef(real, [got[i] for i in range(10)])[0, 1] > 0.95


def test_teams_are_dealt_evenly():
    rng, live = np.random.default_rng(0), [{"id": k} for k in range(10)]
    dealt = entities.deal(rng, live, 6)
    for k in range(10):
        # Six different teams for a player, its own among them, and six different players for a team.
        assert len({d[k]["id"] for d in dealt}) == 6 and k in {d[k]["id"] for d in dealt}
        assert len({p for d in dealt for p, e in d.items() if e["id"] == k}) == 6
    assert len(entities.deal(rng, live, 23)) == 23


def test_with_random_pairs_a_team_gets_credit_whoever_plays_it(tmp_path):
    w = entities.World(tmp_path, 2, 8, ("emerald",))
    text = entities.HEAD + "    v += 1.0 * (a.damage || 0);\n" + entities.TAIL
    weak = [m | dict(moves=["return", "growl"], level=30) for m in w.games["emerald"].team(w.rng)]
    strong = [m | dict(level=70) for m in weak]
    live = [w.born(text, {"emerald": strong if k == 0 else weak}, 0) for k in range(4)]
    w.cups(live, 8, mixed=True)
    players, teams = w.halves
    # The strong team wins both of its rounds each time, and its own player no more than its share.
    assert teams[0] == 2 and max(teams[k] for k in (1, 2, 3)) <= 1
    assert players[0] < 2
    assert sum(players.values()) == pytest.approx(sum(teams.values()))


def test_a_run_with_random_pairs_goes_through(tmp_path):
    w = entities.run(tmp_path, 7, 2, generations=2, size=6, cups=2, mixed=True)
    assert max(e["born"] for e in w.all) == 2


def test_every_kind_of_mutation_still_happens_after_matings(tmp_path):
    w = entities.World(tmp_path, 1, 3, ("emerald",))
    father, text = entities.program(w.rng), entities.program(w.rng)
    for k in range(3):
        (kid,) = coevolve.trees([dict(how="mate", mother=text, father=father, seed=k)])
        text = entities.tidy(kid["child"])
    kinds = Counter(w.mutate(text, father)[1]["kind"] for _ in range(100))
    assert 25 <= kinds["number"] <= 55 and 25 <= kinds["term"] <= 55 and kinds["tree"] >= 8, kinds


def test_tidy_changes_the_layout_only(tmp_path):
    text = entities.program(np.random.default_rng(0))
    assert entities.tidy(text) == text
    messy = "\n\n".join("   " * (k % 3) + x.strip() for k, x in enumerate(text.split("\n")))
    assert entities.tidy(messy) == text


def test_the_winner_and_each_mutation_can_be_traced(run):
    out, world = run
    winner = json.loads((out / "winner.json").read_text())
    e = world.all[winner["entity"]]
    assert e["fit"][2] == max(x["fit"][2] for x in world.all if 2 in x["fit"])
    for r in winner["rules"]:
        assert r["rule"] in world.file(world.all[r["entity"]]).read_text()
        assert not any(
            r["rule"] in world.file(x).read_text().split("\n") for x in world.all[: r["entity"]]
        )
    assert winner["mothers"][-1]["born"] == 0
    rows = json.loads((out / "mutations.json").read_text())
    assert {r["entity"] for r in rows} == {
        e["id"] for e in world.all if e.get("mutation", {}).get("kind", "none") != "none"
    }
    assert [json.loads(x)["generation"] for x in (out / "progress.jsonl").open()] == [0, 1, 2]


def test_the_question_to_a_model_names_every_forbidden_word():
    code, asked = ((battles.HERE / f).read_text() for f in ("view.js", "idea.md"))
    words = re.search(r"const BANNED = /\\b\(([^)]*)\)", code)[1].split("|")
    assert len(words) > 15 and [w for w in words if f"`{w}`" not in asked] == []


def test_the_story_tells_every_match_and_birth(run):
    out, world = run
    text = (out / "story.md").read_text()
    # Five matches in each of two knockouts and three generations.
    assert len(re.findall(r"^- #\d+ (?:beat|and neither won against) #\d+", text, re.M)) == 30
    for e in world.all:
        assert f"### #{e['id']} is born" in text
        for m in e["teams"]["emerald"]:
            assert m["species"] in text


def test_each_entity_has_a_file_with_its_whole_life(run):
    out, world = run
    for e in world.all:
        saved = json.loads((out / "entities" / str(e["id"]) / "entity.json").read_text())
        assert saved == json.loads(json.dumps(e))
        assert set(saved["children"]) == {k["id"] for k in world.all if e["id"] in k["parents"]}


def test_a_replayed_battle_ends_like_the_one_in_the_match(run):
    out, _ = run
    for g in range(3):
        folder = out / "generations" / str(g)
        for m in map(json.loads, (folder / "matches.jsonl").open()):
            b = json.loads((folder / m["battle"]).read_text())
            won, lead = m["blocks"][0]["battles"][0]
            assert (b["won"], round(b["lead"], 2)) == (won, pytest.approx(lead, abs=0.01))
            for t in b["turns"]:
                for c in t["choices"]:
                    (pick,) = [x for x in c["options"] if x.get("picked")]
                    assert pick["rated"] == max(x["rated"] for x in c["options"])


def test_the_census_of_genes_names_every_carrier(run):
    out, world = run
    genes = json.loads((out / "genes.json").read_text())
    for x in genes["pokemon"]:
        for g, now in x["generations"].items():
            has = [e["id"] for e in world.all if int(g) in e["fit"] and any(f"emerald: {m['species']}" == x["gene"] for m in e["teams"]["emerald"])]  # fmt: skip
            assert now["carriers"] == has


def test_those_that_got_further_have_more_children():
    rng = np.random.default_rng(0)
    fit = {1: 0.0, 2: 1.0, 3: 3.0}
    drawn = [entities.parents(rng, fit) for _ in range(2000)]
    count = {i: sum(i in p for p in drawn) for i in fit}
    assert count[3] > count[2] > count[1] > 0
    assert all(a != b for a, b in drawn)


def test_a_random_program_runs_and_two_differ(tmp_path):
    rng = np.random.default_rng(1)
    a, b = entities.program(rng), entities.program(rng)
    assert a != b
    w = entities.World(tmp_path, 1, 2, ("emerald",))
    assert w.works(a) and w.works(b)
    assert not w.works("module.exports = { act: () => 99 };")


def test_ideas_of_a_model_enter_children_and_the_next_question_tells_how_they_did(tmp_path):
    asked = []

    def say(text):
        asked.append(text)
        blocks = [
            f"### Edit\nIDEA: number {k} of question {len(asked)}\n<<<<<<< SEARCH\n    let v = 0;\n=======\n    let v = {k};\n>>>>>>> REPLACE"
            for k in range(1, 6)
        ]
        return "\n\n".join(blocks)

    w = entities.run(tmp_path, 4, 2, generations=2, size=8, cups=1, say=say)
    with_idea = [e for e in w.all if "idea: " in e["how"]]
    assert len(asked) == 2 and "Nothing yet." in asked[0]
    first = [e for e in with_idea if "question 1" in e["how"]]
    assert first
    for e in first:
        assert e["mutation"]["what"] in asked[1]
    # Random mutations go on beside them.
    assert any("->" in e["how"] or "new term" in e["how"] for e in w.all)


def test_a_program_that_breaks_a_rule_loses_from_either_seat(tmp_path):
    w = entities.World(tmp_path, 1, 6, ("emerald",))
    teams = {"emerald": w.games["emerald"].team(w.rng)}
    good = w.born(entities.program(w.rng), teams, 0)
    bad = w.born("module.exports = { act: s => (s.turn > 1 ? 0.5 : 0) };", teams, 0)
    a, b = w.file(good), w.file(bad)
    rows = w.play([(a, teams, b, teams, w.seeds(2)), (b, teams, a, teams, w.seeds(2))])
    assert (rows[0][:, 0] == 1).all() and (rows[1][:, 0] == 0).all()


def test_no_fact_of_a_random_rule_outweighs_the_others(run):
    # The mean gap that each fact makes between the best and the worst option, in the battles of a run.
    out, _ = run
    script = """
const fs = require("fs"), [, sim, here, folder, facts] = process.argv;
const {battles, drive} = require(here + "/../match"), begin = battles(require(sim)), {player} = require(here + "/view");
const fact = JSON.parse(facts).map(x => new Function("s", "a", `return +(${x}) || 0`)), gap = fact.map(() => 0);
let count = 0;
for (const file of fs.readdirSync(folder)) {
  const q = JSON.parse(fs.readFileSync(folder + "/" + file)), b = begin({rules: q.rules, seed: q.seed, team: q.teams.a, rival: q.teams.b}, false);
  const seat = () => player(() => ({act: s => {
    fact.forEach((f, i) => { const v = s.actions.map(a => f(s, a)); gap[i] += Math.max(...v) - Math.min(...v); });
    count++;
    return s.turn % s.actions.length;
  }}));
  const who = [seat(), seat()];
  drive(b, 20, i => who[i](b.sides[i]));
  b.destroy();
}
console.log(JSON.stringify(gap.map(x => x / count)));
"""
    done = subprocess.run(
        ["node", "-e", script, str(battles.DEPS / "showdown/dist/sim"), str(battles.HERE), str(out / "generations/0/battles"), json.dumps(entities.ACTION)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    gaps = dict(zip(entities.ACTION, json.loads(done.stdout), strict=True))
    assert max(gaps.values()) <= 1, gaps
    assert gaps["a.damage"] > 0.1 and gaps["a.uses / 40"] > 0.1
