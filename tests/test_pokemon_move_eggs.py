from pokemon.move_eggs import donors


def row(groups=("FIELD",), levels=(), eggs=(), machines=(), gender="PERCENT_FEMALE(50)"):
    return dict(
        egg_groups=list(groups),
        levels=[[1, m] for m in levels],
        eggs=list(eggs),
        machines=list(machines),
        gender=gender,
    )


def test_separate_fathers_do_not_prove_joint_moves():
    sources = {"CHILD": row(eggs=("A", "B")), "ONE": row(levels=("A",)), "TWO": row(levels=("B",))}
    assert donors(sources, "CHILD", ["A", "B"])["status"] == "unknown"


def test_chain_combines_inherited_and_teachable_moves():
    sources = {
        "CHILD": row(groups=("WATER_1",), eggs=("A", "B")),
        "BRIDGE": row(groups=("FIELD", "WATER_1"), eggs=("A",), machines=("B",)),
        "ONE": row(levels=("A",)),
    }
    answer = donors(sources, "CHILD", ["A", "B"])
    bridge = next(d for d in answer["donors"] if d["species"] == "BRIDGE")
    assert bridge["witness"]["method"] == "breed_then_train"
    assert bridge["witness"]["father"]["species"] == "ONE"


def test_smeargle_and_shared_level_condition():
    sources = {"CHILD": row(eggs=("A",), levels=("B",)), "SMEARGLE": row(levels=("SKETCH",))}
    answer = donors(sources, "CHILD", ["A", "B"])
    smeargle = next(d for d in answer["donors"] if d["species"] == "SMEARGLE")
    assert smeargle["mother_must_know"] == ["B"]
    assert smeargle["witness"]["method"] == "sketch"
    assert donors(sources, "CHILD", ["A", "B", "C", "D", "E"])["status"] == "impossible"


def test_female_only_donor_excluded():
    sources = {"CHILD": row(eggs=("A",)), "MOTHER": row(levels=("A",), gender="MON_FEMALE")}
    assert donors(sources, "CHILD", ["A"])["donors"] == []
