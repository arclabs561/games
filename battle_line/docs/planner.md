# Where should the last 8 go?

Suppose the same 8 completes either of two formations. At the first
flag the 8 earns 10 points in our evaluation and a spare card earns 9.
At the second flag only the 8 helps, earning 8. Playing the best card
at the first flag gets 10. Using the spare there and saving the 8 for
the second gets 17. These are illustrative scores, not game points.

The [planner](../ts/players/planner.ts) solves that allocation for each
legal play. The [rules process](../plans.py) first projects the public
layout. A move can prove a claim anywhere on the line. An immediate
standard win takes priority over all positional scores.

## Inside a decision

Call `await decision.plans()` in the play phase. The options follow
the legal move order. Each option indexes nine entries in a shared
table. Positions with identical cards share an entry. Each finish
lists the hand mask, formation category, total, Tactics count and
Leader count. Bit zero means the first card in the original hand.

The table includes candidate finishes before applying the move's
budget. Begin with the played card marked as spent. At each open
flag, either skip it or reserve a finish that uses no spent card.
Carry the updated mask to the next flag. The mask determines how
many Tactics and Leaders have been reserved. The planner assumes no
extra Tactics allowance from future opposing plays.

For fixed scores, this gives the exact best allocation among the
listed choices. Every feasible plan either skips the next flag or
uses one of its listed finishes. Taking the maximum of those cases
and caching by flag and used cards avoids considering the same
remaining problem twice. Seven cards give at most 128 masks per
stage. The [tests](../ts/planner.test.ts) check the recurrence against
direct enumeration for 32 spent masks, three allowances and both
Leader states on a small example.

The score itself is a heuristic. It favors contiguous flags, discounts
formations that take more turns and charges for spending scarce Tactics.
The opponent's private ceiling excludes our hand and any known pile
tops, so it describes the Troops they might hold now. The public
proof still includes those cards. The plan covers formations already
started after the play. A future draw, a disruption or a change in
move order can overturn it.

## How much did it help?

[Plan](../../experiments/plans/BL2.md) · [Run record](../results/planner.json) · [Runner](../tournament.py)

| Opponent | Rules | Planner first | Planner second | Total wins |
| --- | --- | ---: | ---: | ---: |
| Tactical | Standard | 48/64 | 38/64 | 86/128 |
| Tactical | Advanced | 8/16 | 7/16 | 15/32 |
| Search, eight simulations | Standard | 12/16 | 7/16 | 19/32 |

Every game ended in a win. The primary comparison paired the two
seats on each deal. Planner swept 30 deals, split 26 and lost both
games on eight. Its 67.2% score was 17.2 percentage points above
even play. A 95% bootstrap interval for the advantage was +8.6 to
+25.0 points. The two-sided sign-flip test gave p ≈ 0.0008.
Both calculations used 10,000 repetitions and treated a deal as one
unit. The design targeted large differences of about 17.5 points.

The shorter checks are descriptive. The advanced rule leaves a turn
for disruption before a claim. The planner discounts delayed claims
without explicitly searching that reply. These matches compare whole
policies, so they cannot tell us how much of the gain came from card
allocation alone.

## Inspect the missed win

From the game directory, run
`npm run inspect -- greedy greedy --seed 2 --turn 27`.
The acting player already owns flags 3 and 4. Exposing orange 1 at
0, 1 or 7 secures flag 2. The inspector shows the top three options
plus the played move if it fell outside that set. Its scores are
heuristic units. The win label comes from the public claim check.
