"""Compare Showdown's Gen 3 damage with the code of the real game, over random attacks.

    python -m pokemon.cartridge.damage [COUNT] [SEED]

The game's side is compiled from a checkout of github.com/pret/pokeemerald, which rebuilds Emerald
from readable C. That code has no license, so it is cut out into a temporary folder and never copied
here. Both sides get the same stats, so this tests the damage steps and not the stat formula.
"""

import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
DEPS = Path.home() / "Data/Pokemon/Simulator"
# Showdown uses the later spelling of these moves.
RENAMED = dict(hijumpkick="highjumpkick", faintattack="feintattack", vicegrip="visegrip")
SIDE = "species ability item type1 type2 level hp maxhp atk def spa spd".split()
SIDE += ["+atk", "+def", "+spa", "+spd", "status"]
FIELDS = ["move", *(f"{who}.{k}" for who in ("a", "d") for k in SIDE)]
FIELDS += ["weather", "reflect", "lightscreen", "crit", "flashfire", "roll", "showdown"]


def cut(text: str, start: str) -> str:
    """A definition that begins with `start` at the start of a line and ends with a closing brace."""
    found = re.search(rf"^{re.escape(start)}[^;]*?\n{{.*?^}};?", text, re.M | re.S)
    if not found:
        raise ValueError(f"not in the game's source: {start}")
    return found[0]


def build(game: Path, folder: Path) -> tuple[Path, set[str]]:
    """Compile the game's damage code. Returns the program and the names it knows."""
    commands = (game / "src/battle_script_commands.c").read_text()
    mon = (game / "src/pokemon.c").read_text()
    items = (game / "src/data/items.h").read_text()
    names = {}
    for kind in ("SPECIES", "ABILITY", "ITEM", "TYPE", "MOVE"):
        file = dict(
            SPECIES="species", ABILITY="abilities", ITEM="items", TYPE="pokemon", MOVE="moves"
        )
        text = (game / f"include/constants/{file[kind]}.h").read_text()
        for token in re.findall(rf"^\s*(?:#define\s+)?({kind}_\w+)\b(?!\()", text, re.M):
            short = token.removeprefix(kind + "_").replace("_", "").lower()
            names.setdefault(f"{kind}_{RENAMED.get(short, short)}", token)
    effects = []
    for item, body in re.findall(r"^    \[(ITEM_\w+)\] =\n    \{(.*?)^    \}", items, re.M | re.S):
        got = [re.search(rf"\.{k} = (\w+)", body) for k in ("holdEffect", "holdEffectParam")]
        effects.append(f"[{item}] = {{{', '.join(m[1] if m else '0' for m in got)}}},")
    (folder / "map_groups.h").write_text("")
    (folder / "build.h").write_text(
        "#include <stdlib.h>\n"
        + "".join(
            f'#include "{h}.h"\n'
            for h in (
                "global battle battle_main battle_util battle_message pokemon random item "
                "battle_anim constants/abilities constants/battle_move_effects constants/hold_effects "
                "constants/items constants/moves constants/battle_string_ids"
            ).split()
        )
        + "static const struct { const char *name; int value; } names[] = {\n"
        + "".join(f'{{"{k}", {v}}},\n' for k, v in names.items())
        + "};\n"
    )
    macro = re.search(r"^#define APPLY_STAT_MOD\(.*?^}\n", mon, re.M | re.S)
    assert macro
    parts = [
        '#include "data/battle_moves.h"',
        "static const u8 effects[][2] = {" + "\n".join(effects) + "};",
        "u8 GetItemHoldEffect(u16 item) { return effects[item][0]; }",
        "u8 GetItemHoldEffectParam(u16 item) { return effects[item][1]; }",
        cut((game / "src/battle_main.c").read_text(), "const u8 gTypeEffectiveness["),
        cut(mon, "const u8 gStatStageRatios["),
        cut(mon, "static const u8 sHoldEffectToType["),
        macro[0],
        cut(mon, "s32 CalculateBaseDamage("),
        cut(commands, "static u8 AttacksThisTurn("),
        cut(commands, "static void ModulateDmgByType("),
        cut(commands, "static void Cmd_damagecalc("),
        cut(commands, "static void Cmd_typecalc("),
        cut(commands, "static inline void ApplyRandomDmgMultiplier("),
    ]
    (folder / "code.h").write_text("\n".join(parts))
    program = folder / "damage"
    subprocess.run(
        ["cc", "-w", "-O1", "-DMODERN=1", f"-I{folder}", f"-I{game}/include", f"-I{game}/gflib"]
        + [f"-I{game}/src", str(HERE / "damage.c"), "-o", str(program)],
        check=True,
    )
    return program, set(names)


def compare(count: int, seed: int, deps: Path = DEPS) -> list[dict]:
    """Random attacks with both damages, under "showdown" and "game"."""
    with tempfile.TemporaryDirectory() as folder:
        program, names = build(deps / "pokeemerald", Path(folder))
        sim = str(deps / "showdown/dist/sim")
        ids = subprocess.run(
            ["node", "-e", LIST, sim], check=True, capture_output=True, text=True
        ).stdout.split()
        missing = ",".join(i for i in ids if i not in names)
        drawn = subprocess.run(
            ["node", str(HERE / "damage.js"), sim, str(count), str(seed), missing],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        given = "\n".join(line.rsplit(" ", 1)[0] for line in drawn)
        game = subprocess.run([program], input=given, check=True, stdout=subprocess.PIPE, text=True)
    rows = [dict(zip(FIELDS, line.split(), strict=True)) for line in drawn]
    return [r | dict(game=g) for r, g in zip(rows, game.stdout.split(), strict=True)]


LIST = """const d=require(process.argv[1]).Dex.mod("gen3");
for(const [k,t] of [["SPECIES",d.species],["ITEM",d.items],["MOVE",d.moves]])
  for(const x of t.all()) if(x.gen<=3) console.log(k+"_"+x.id);"""


if __name__ == "__main__":
    count, seed = [*map(int, sys.argv[1:]), *[5000, 1][len(sys.argv) - 1 :]]
    rows = compare(count, seed)
    wrong = [r for r in rows if r["game"] != r["showdown"]]
    print(f"{len(rows):,} attacks, {len(wrong):,} with different damage")
    gaps = Counter(int(r["showdown"]) - int(r["game"]) for r in wrong)
    print("Showdown minus game:", dict(gaps.most_common(12)))
    for r in wrong[:3]:
        print(r)
