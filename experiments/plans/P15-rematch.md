# P15-rematch. Do the better moves still help against Emerald's own trainer AI?

Local exploratory rematch, $0. [P14](P14.md) measured two move changes against
an approximate opponent. That opponent did not mark down an attack for being
weaker than another, penalized stat drops on healthy targets and left out the
viability script. `emerald_script.js` now runs the three scripts that
`battle_ai_script_commands.c` assigns to every Frontier trainer. The choice of
moves in P14 was also made against the approximation.

Freeze the four teams recorded in `pokemon/results/p14.json`: Salamence and
Metagross leads, each with stock and revised moves. Do not screen again. Play
each team against both opponents on the same encounters. Vary nothing else.
Use the P14 trainer model, player, base PP and level 50 rules.

Run `python -m pokemon.emerald_rematch --root PRET --sim SIM --out NEW_DIRECTORY`
with two processes. At most 22,400 games and 20 minutes. Stop on an illegal
choice, source drift or timeout, keep the failed attempt and do not choose among
attempts. Label crash checks `P15-fixture` and exclude them.

For seeds 1–20 draw 70 fresh late encounters under label `P15-late`, shared by
all eight team and opponent pairs. Separately, for seeds 1–20 draw one 70-battle
schedule under `P15-streak` and stop each attempt at its first non-win. Caps
after 1,000 turns count as non-wins.

Primary results, one per lead: revised minus stock win share against the script
opponent. Secondary results: the same contrast against the approximation, and
script minus approximate win share for each team. Report percentile 95%
intervals over 20 paired seeds from 10,000 bootstrap draws with seed 0. No
correction for multiple comparisons. Report every contrast, including any
reversal of P14, plus streak medians and the count reaching 35 and 70 wins.

An interval for a primary result that includes zero would withdraw P14's claim
for that lead. This cannot establish cartridge strength. The engine, the random
stream and the player still differ, and the script guesses abilities that a
cartridge trainer would remember once revealed.
