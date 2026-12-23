"""Ordinary Emerald Tower Open Level singles on a new symbol progression.

Source-backed trainer ranges, duplicate rejection, fixed IVs and Brain presets
come from the pinned Emerald checkout. Ordinary teams retain the cartridge's
per-member friendship reset. Nature-conditioned personalities couple gender
and ability. This samples independent random words, without cartridge timing,
OT/shiny rendering, battle-RNG coupling, record mixing or apprentices.

The caller must heal between fights, end the streak on loss and pass its real
win count. Calling block predicts all seven opponents, including later fights
that may never be reached. Levels are the highest entering party level, raised
to 60 when lower. Brain appearances assume both symbols earned on this streak.
"""

from pathlib import Path

from pokemon.emerald_streak import Streak
from pokemon.tower_catalog import clean


class Tower(Streak):
    def __init__(self, root: Path, level: int):
        if type(level) is not int or not 1 <= level <= 100:
            raise ValueError("Party level must be an integer from 1 through 100")
        super().__init__(root)
        self.open_level = max(60, level)
        source = clean(Path(root) / "src/battle_tower.c")
        body = source.split(
            "static void FillTrainerParty(u16 trainerId, u8 firstMonId, u8 monCount)\n{", 1
        )[1]
        body = body.split("static void UNUSED Unused_CreateApprenticeMons", 1)[0]
        creation = body.index("CreateMonWithEVSpreadNatureOTID(")
        reset = body.index("friendship = MAX_FRIENDSHIP;", creation)
        frustration = body.index("friendship = 0;", reset)
        if not creation < reset < frustration:
            raise ValueError("Ordinary friendship behavior changed")
        if self.ranges[0][-1] != self.ranges[1][-1] or len(self.sets) != 882:
            raise ValueError("Unexpected ordinary Tower catalog")

    def brain(self, rng, gold):
        result = super().brain(rng, gold)
        for mon in result:
            mon["level"] = self.open_level
        return result

    def ordinary(self, rng, trainer):
        # FillTrainerParty draws a shared OT ID before choosing templates.
        # Its value affects shininess, which this battle representation omits.
        rng.getrandbits(32)
        return super().ordinary(rng, trainer)
