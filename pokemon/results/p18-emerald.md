# What does a better player mean in Emerald?

A better player increases the chance of the requested outcome with the same
team, information and opponents. Our current outcome is winning a fresh
Tower encounter. Cartridge streak survival and each other facility require
their own objectives.

## What the game actually scores

Emerald has no universal intelligence number. Its trainer AI assigns scores
to moves using fixed scripts. The [opponent controller](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_controller_opponent.c#L1540)
considers a switch, then chooses a move. Human players supply their own
commands. Changing our simulated human controller does not change the
cartridge trainer scripts.

[Initialization](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_ai_script_commands.c#L312)
starts enabled moves at 100 points, zeros unusable moves and samples a damage
multiplier from 85 through 100 for each move. Frontier battles enable three
scripts at line 371. They discourage bad moves, assess tactical usefulness
and encourage knockouts. Tower level does not select different script flags.
The [final choice](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_ai_script_commands.c#L403)
maximizes the adjusted score and breaks ties with the game RNG.

[Dragon Dance](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/data/battle_ai_scripts.s#L2603)
gets a one-point bonus on some draws when the opponent is faster. It can
lose a point when the user is already faster and has at most half HP.
The following knockout script adds four points for a predicted KO and
another two for Quick Attack's effect. These points are preferences, not
calibrated probabilities of winning.

[Switching](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_ai_switch_items.c#L429)
considers Perish Song, Wonder Guard and Natural Cure. It also looks for a
reserve that absorbs the last attack or resists it and can retaliate.
Having a super-effective move or raised stats can discourage switching.
The code contains quirks, including an Arena Trap check that misses Flying
and Levitate. The AI [remembers revealed moves](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_ai_script_commands.c#L618)
and [records or guesses abilities](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_ai_script_commands.c#L1350).

Our `emerald_ai.js` implements a small subset of these rules. It lacks most
viability scripts, the full move history and several switch triggers.
Consequently a player can improve against our proxy without improving by
the same amount against the cartridge.

## Why the tournament changes the objective

| Facility | What the controller must optimize |
|---|---|
| Tower | Survive successive encounters as the trainer distribution changes. |
| Dome | Win an elimination bracket, with opponent information and roster selection. |
| Arena | Win encounters under restricted switching and three-part judging. |
| Palace | Choose builds whose nature-driven move behavior succeeds. |

The Tower [trainer ranges](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_tower.c#L1108)
change by challenge and distinguish the seventh battle. Dome has [four rounds](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/include/constants/battle_dome.h#L8)
and [opponent information cards](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_dome.c#L91).
Arena [judges Mind, Skill and Body](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_arena.c#L510).
Body compares remaining HP with HP at the start. Each category gives two
points for winning or one for tying. Palace's [move selector](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_gfx_sfx_util.c#L109)
uses nature-dependent probabilities over attack, defense and support groups,
with different probabilities after its low-HP condition activates.

For a streak of length n, the probability of survival is exactly the product
of each next-win probability conditional on surviving all previous games.
Only when every conditional probability equals a constant p does this reduce
to p raised to n. As an illustration, independent wins at 95% give about
8.1% survival over 49 games. At 97%, survival is about 22.5%. These numbers
illustrate compounding. They do not forecast our teams' cartridge streaks.

A rigorous improvement would choose actions with at least as much expected
future success at every relevant information state, against the same
opponent policy and transition rules. Exact dynamic programming can certify
that in small finite problems, such as P15's constructed endgame. Neither a
larger move score nor a higher training win count supplies that guarantee.

Our evolved programs have statistical evidence only. To measure their
contribution, freeze the teams and cross each team with independently trained
players on shared unseen opponents. Report the full matrix and uncertainty.
Then change teams while holding the player fixed. Tournament claims require
whole tournament trials, including changing opponents and failure states.

## Scope of this source review

This guide follows move selection, switching, history and facility dispatch
through pinned revision 6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516. It includes
targeted reads across 6,494 lines in the two AI C files and the AI scripts.
It is not an exhaustive verification of all Emerald code or every script
branch. No simulator experiments were run for this guide.
