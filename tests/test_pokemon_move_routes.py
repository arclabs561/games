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
