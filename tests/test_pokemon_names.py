import json
import subprocess

from pokemon.evolve import battles


def found(tmp_path, code: str) -> dict:
    file = tmp_path / "player.js"
    file.write_text(code)
    out = subprocess.run(
        ["node", battles.HERE / "names.js", battles.DEPS / "showdown/dist/sim", file],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return {k: sorted(v) for k, v in json.loads(out.stdout).items() if k != "file"}


def test_names_are_found_wherever_they_hide(tmp_path):
    code = """
    if (m.id === "toxic" || ["Snorlax", "latios"].includes(p.species.name)) a();
    if (foe.volatiles.leechseed && me.item === 'Choice Band') b();
    const LIST = "roar whirlwind".split(" "), PINCH = {overgrow: "Grass"};
    """
    assert found(tmp_path, code) == {
        "moves": ["leechseed", "roar", "toxic", "whirlwind"],
        "species": ["Snorlax", "latios"],
        "items": ["Choice Band"],
        "abilities": ["overgrow"],
    }


def test_general_properties_types_and_comments_are_allowed(tmp_path):
    code = """
    // Snorlax would use Toxic here.
    if (move.heal && foe.status === "par" && type === "Psychic" && weather === "raindance") a();
    if (move.boosts && move.priority > 0 && foe.types.includes("Ghost")) b();
    """
    assert found(tmp_path, code) == {}


def test_names_of_the_fourth_generation_are_found_too(tmp_path):
    code = 'if (m.id === "stealthrock" || me.item === "Life Orb" || foe.name === "Garchomp") a();'
    assert found(tmp_path, code) == dict(
        moves=["stealthrock"], items=["Life Orb"], species=["Garchomp"]
    )
