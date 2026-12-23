"""Move retention, evolution timing, and shared-copy requirements."""

from pokemon.move_routes import routes, team_plan


def source(levels=(), evolves=(), machines=(), tutors=(), eggs=()):
    return dict(levels=levels, evolves=evolves, machines=machines, tutors=tutors, eggs=eggs)


def test_delayed_bagon_requires_two_separate_evolutions():
    sources = {
        "BAGON": source([(49, "DRAGON_CLAW")], [("EVO_LEVEL", "30", "SHELGON")]),
        "SHELGON": source([], [("EVO_LEVEL", "50", "SALAMENCE")]),
        "SALAMENCE": source(),
    }
    assert routes(sources, {}, "SALAMENCE", 50, ["DRAGON_CLAW"])[0]["status"] == "direct"
    assert routes(sources, {}, "SALAMENCE", 49, ["DRAGON_CLAW"])[0]["status"] == "unavailable"
    sources["BAGON"]["levels"] = [(50, "DRAGON_CLAW")]
    assert routes(sources, {}, "SALAMENCE", 50, ["DRAGON_CLAW"])[0]["status"] == "unavailable"


def test_joint_budget_chooses_prior_stage_level_route():
    sources = {
        "BELDUM": source(evolves=[("EVO_LEVEL", "20", "METANG")]),
        "METANG": source([(50, "METEOR_MASH")], [("EVO_LEVEL", "45", "METAGROSS")]),
        "METAGROSS": source(machines=["METEOR_MASH"]),
        "OTHER": source(machines=["METEOR_MASH"]),
    }
    inventory = {"machines": {"METEOR_MASH": {"id": "TM_TEST", "repeatable": False}}}
    plan = team_plan(
        sources, inventory, [("METAGROSS", 50, ["METEOR_MASH"]), ("OTHER", 50, ["METEOR_MASH"])]
    )
    assert plan["feasible"]
    assert plan["resources"] == {"TM_TEST": 1}
    assert any(a["route"]["stage"] == "METANG" for a in plan["allocation"])


def test_copy_limit_and_conditional_egg_route():
    sources = {"A": source(machines=["MOVE"], eggs=["EGG_MOVE"])}
    inventory = {"machines": {"MOVE": {"id": "TM01", "repeatable": False}}}
    team = [("A", 50, ["MOVE"])] * 2
    assert not team_plan(sources, inventory, team)["feasible"]
    assert team_plan(sources, inventory, team, {"TM01": 2})["feasible"]
    assert routes(sources, inventory, "A", 50, ["EGG_MOVE"])[0]["status"] == "conditional"
    assert not team_plan(sources, inventory, [("A", 50, ["EGG_MOVE"])])["feasible"]


def test_captured_bagon_needs_two_new_levels_but_metang_needs_one():
    sources = {
        "BAGON": source([(49, "DRAGON_CLAW")], [("EVO_LEVEL", "30", "SHELGON")]),
        "SHELGON": source(evolves=[("EVO_LEVEL", "50", "SALAMENCE")]),
        "SALAMENCE": source(machines=["FLY"]),
        "METANG": source([(50, "METEOR_MASH")], [("EVO_LEVEL", "45", "METAGROSS")]),
        "METAGROSS": source(),
    }
    assert (
        routes(sources, {}, "SALAMENCE", 50, ["DRAGON_CLAW"], ("BAGON", 49))[0]["status"]
        == "unavailable"
    )
    assert (
        routes(sources, {}, "SALAMENCE", 51, ["DRAGON_CLAW"], ("BAGON", 49))[0]["status"]
        == "direct"
    )
    assert (
        routes(sources, {}, "METAGROSS", 50, ["METEOR_MASH"], ("METANG", 49))[0]["status"]
        == "direct"
    )
    assert (
        routes(sources, {}, "METAGROSS", 50, ["METEOR_MASH"], ("METANG", 50))[0]["status"]
        == "unavailable"
    )
    assert (
        routes(sources, {}, "SALAMENCE", 50, ["DRAGON_CLAW"], ("SALAMENCE", 50))[0]["status"]
        == "unavailable"
    )


def test_explicit_consumed_repeatable_limit_and_uncertain_resources():
    sources = {"A": source(machines=["EARTHQUAKE"])}
    inventory = {
        "machines": {
            "EARTHQUAKE": {
                "id": "TM26",
                "repeatable": True,
                "consumed": True,
                "availability": "verified routes",
            }
        }
    }
    team = [("A", 50, ["EARTHQUAKE"])] * 2
    assert team_plan(sources, inventory, team)["feasible"]
    assert not team_plan(sources, inventory, team, {"TM26": 1})["feasible"]
    assert team_plan(sources, inventory, team, {"TM26": 2})["resources"] == {"TM26": 2}
    inventory["machines"]["EARTHQUAKE"]["availability"] = "uncertain"
    assert routes(sources, inventory, "A", 50, ["EARTHQUAKE"])[0]["status"] == "conditional"
    assert not team_plan(sources, inventory, team)["feasible"]


def test_joint_prior_stage_moves_and_stone_evolution_conditions():
    sources = {
        "A": source([(49, "FIRST")], [("EVO_LEVEL", "20", "B")]),
        "B": source([(50, "SECOND")], [("EVO_LEVEL", "30", "C")]),
        "C": source(),
        "STONE": source([(50, "FIRST")], [("EVO_ITEM", "ITEM_WATER_STONE", "FINAL")]),
        "FINAL": source([(1, "SECOND")]),
    }
    assert team_plan(sources, {}, [("C", 50, ["FIRST", "SECOND"])])["feasible"]
    assert not team_plan(sources, {}, [("C", 50, ["FIRST", "SECOND"])], start=[("A", 49)])[
        "feasible"
    ]
    stone = routes(sources, {}, "FINAL", 50, ["FIRST", "SECOND"], ("STONE", 50))
    assert all(item["status"] == "conditional" for item in stone)
    assert all(r["minimum_level"] == 50 for item in stone for r in item["routes"])


def test_invalid_movesets_levels_and_copy_counts():
    import pytest

    for level, moves in [(0, []), (101, []), (True, []), (50, ["A"] * 2), (50, list("ABCDE"))]:
        with pytest.raises(ValueError):
            routes({}, {}, "A", level, moves)
    with pytest.raises(ValueError):
        team_plan({}, {}, [], {"TM01": -1})
    with pytest.raises(ValueError):
        team_plan({}, {}, [("A", 50, [])], start=[])
    with pytest.raises(ValueError):
        routes({"A": source()}, {}, "A", 50, [], ("B", 1))
