# Hanabi · The same cards twice

How much did one bad play cost? Two teams' scores alone cannot tell us. Consider
two games with the same 50 cards in the same order.

In AH2AC2 game 11673 the first red four went into the discard pile on turn 7.
On turn 24 someone tried to play the other red four. The red pile was still
empty. Out went the four, and with it any chance to play the red five.
The team scored 23. We can account for both missing points. The open solver
replays a route to 25 immediately before turn 24. After it, the missing
four puts 24 out of reach, and the team itself shows that 23 is possible.

In game 9678 people made 25 on that same order, even with a strike on turn 55.
A strike costs a life. The points it costs depend on what the team can still
build. Nothing here establishes what the player on turn 24 could have deduced.

Of 287 two-player games scoring 23, an all-seeing solver can make 25 in 282.
In **68** we have a second kind of evidence. People made 25 on the very same
cards in another record. Those 68 games come from 36 distinct orders.
Only 103 of the 287 have any other play on file. The records need not involve
the same players, and some orders have many more chances to supply a perfect
game. Dividing 68 by 103 would give a poor estimate of the odds on a retry.

## How many times should this deck count?

The three-player order first seen in game 127094 appears **65 times**.
It averages 21.2 even though five plays reached 25. Pick a random recorded
game and that order gets 65 tickets. Pick a random recorded order and it gets
one. For the second question we first average all human scores on each order.

| Players | Games | Distinct orders | Mean per game | Mean per order |
|---|---:|---:|---:|---:|
| Two | 1,858 | 1,328 | 23.37 | 23.69 |
| Three | 1,221 | 480 | 23.25 | 23.97 |

The lead changes hands. **How many repeats does that take?** Give each order
one ticket per game, up to a common limit. Every ticket carries that order's
average over *all* its plays. We only change the weight. A limit of one gives
the last column. A limit of 65 gives the column before it.

| Ticket limit per order | Two players | Three players |
|---|---:|---:|
| 29 | 23.368 | 23.370 |
| 30 | 23.368 | 23.365 |

The two-player side stops moving at 28. Only four three-player orders earn
the 30th ticket. They were played 37, 43, 56 and 65 times. Those four new
tickets average 21.81, enough to pull the three-player mean just below
the two-player mean. [Checking all 65 limits](../../tests/test_hanabi_matched.py)
with exact fractions finds just this one reversal. The extra digits show
where these records cross. They say nothing about the precision of a
prediction for new games.

Repeats occur entirely in the two training files.
Even within those files alone the lead changes. Each has 1,000 games. Two
players lead 23.101 to 23.048 per game. Three lead 23.79 to 23.72 across
259 and 470 orders respectively. Each validation order occurs once and none
appears in training for its player count. Player mix, selection of games and
the reason an order recurs remain unknown. Neither average measures the
effect of adding a third player.

Try the same change of viewpoint with [Drive Ya Nuts](../../drive_ya_nuts/README.md#how-lucky-was-the-designer).
Among uniformly chosen solvable sets, 78.56% have a unique solution.
Among uniformly chosen completed arrangements, 60.92% do. A puzzle with
ten solutions gets ten chances to be picked that way.

## Does the deal explain less than one percent?

That depends on which question we ask. Across all 1,858 two-player games,
the teams missed 3,032 points below 25. The deals themselves ruled out 24,
so their share is **0.79%**. Those 19 games with a ceiling below 25 came
from 15 distinct orders.

Now average the human scores within each order and count each of the 1,328
orders once. The missing points total about 1,735 and the deals rule out 20,
so their share is **1.15%**. We divide the totals after changing the weights.
Averaging each game's percentage would answer a third question and would
leave perfect games with a zero denominator.

Both answers put little of this sample's gap down to an impossible deal.
The phrase “less than one percent” survives only one choice of weights.
Neither answer separates hidden information from decisions at the table.
All the saved ceilings are exact. The 341 two-player and 321 three-player
records that stop early stay in the calculation because the search proved
that no further points were reachable. The 67 unfinished searches for the
turn when points became unreachable do not affect the starting ceilings.
All 480 three-player orders have a ceiling of 25, so their share is zero
under either weighting. These are descriptions of the recorded games.

Run `uv run python -m hanabi.matched --retained` to recompute the comparison
from the committed scores and order IDs. It needs no new games or searches.

## Can a clue do two jobs?

Suppose your partner holds a red one, yellow one, green three, white four
and blue four, in that order. No piles have started. Our convention tells you
to give a **rank** clue. The usual rule picks fours because the newest card
is a four. What if you name ones? The code still says “rank” and now your
partner can play either one safely. The [test](../../tests/test_hanabi_matched.py)
deals this hand and checks the next move.

In the [five-player strategy of Cox et al.](https://mathematicaster.org/research/hanabi.pdf)
the recipient and the choice of rank or color convey a number. At three
players you can address either partner, so there are four messages. You see
both partners' cards and add their two group numbers modulo four. Each
partner can see the other one's number and subtract it to get their own.
The specific rank or color you name remains free.

**Correction to our smaller tables.** At two players there are only two
messages. Once a red one has been played, a fresh unknown slot can still
hold any of 25 faces. The old code put the spent red one in group 0 and
split the 24 live faces into groups of 13 and 11. Groups 0 and 2 both sent
“rank.” With a red four newest, the identical clue about fours could leave
the oldest card a spare red one or the only white five. The decoder used the
hidden face to choose the group.

Reserve a group for spent cards first. With two players that leaves one
group for all 24 live faces. The decoder now subtracts the other recipients'
groups and checks that the sent message suffices. At four or five players
even the smallest block size leaves room for 30 or 56 live faces after
reserving a group. Their partitions were already large enough.

**Experiment.** Keep the corrected code and all other play fixed. Choose
the legal value that makes the most slots certainly playable from public
possibilities after the literal clue, including exclusions on unmarked cards.
Break ties by the smallest product of remaining slot counts, then prefer
the old choice, then hand order. This product ignores dependencies between
slots. It is a tie-breaker. Decks are paired at the start and play can diverge
after the first different clue.

| Players | Original choice | New choice | Paired gain (95% interval) | Better / tied / worse |
|---|---:|---:|---:|---:|
| Two | 14.18 | 15.23 | +1.05 (0.89 to 1.21) | 765 / 164 / 399 |
| Three | 21.91 | 22.52 | +0.61 (0.44 to 0.79) | 250 / 90 / 140 |

Each distinct order counts once. At three players perfect games went from
17 to 49 out of 480. At two players neither policy scored 25 even once.
Both avoided every strike. A useful clue can still cost the team a later
opportunity. On the validation files alone the gains were 0.97 (0.77 to 1.16)
and 0.51 (0.25 to 0.77). These are exploratory checks on public data.
Intervals resample paired differences across orders, 10,000 times with seed
0, taking the 2.5th and 97.5th percentiles. They do not cover player selection.

## What about the longer model replies?

[H5](../../experiments/plans/H5.md) used three seats and a 16,384-token cap.
Only 2 of 1,941 replies hit the cap. Seven turns used automatic moves. All
52 strikes came from model choices, including five games lost on the third
strike. With few cutoffs, the model still averaged 10.70. The corrected
reference scored 22.03 and won all 30 comparisons on seeds 0 through 29.
Its mean advantage was 11.33 points (9.57 to 13.37, paired as above).
[H2](h2.md) also differed in player count, so the two runs cannot isolate
the effect of the cap.

The [original H5 output](h5.json) from commit `40e5dec` preserves the old
comparator. Use [the corrected comparison](matched.json) for this result.
Only the reference was rerun. No new model calls were made.

## Reproduce

Use the four [AH2AC2 files](https://docs.ah2ac2.com/datasets/) at the
[recorded revision](https://huggingface.co/datasets/ah2ac2/datasets/tree/a88a99e40bf78e582fab17ff0dcef6b7937f3c1b).
The game-weighted means agree with [Table 1](https://arxiv.org/html/2506.21490).
The grouping and clue comparison are calculations here.

```sh
uv run python -m hanabi.humans_data fetch --cache data/ah2ac2
uv run python -m hanabi.matched data/ah2ac2
uv run pytest tests/test_hanabi_matched.py
```

All 3,079 histories replay legally. No deck and action sequence repeats
within a player count. The [human study](humans.md) checked the 341 and 321
records ending early for further reachable points. We retain them all.
Both simulated policies play to the rules' end with the acting hand and
draws masked, no forced replies or substitutions, no discard at eight
tokens and zero on a third strike.

[Paired rows](matched-rows.json) give the game ID, first ID with this order,
validation flag, new score, number of clues changed on the new policy's own
turns, and strikes under the original and new choices. Join by player count
and game ID to [the human records](humans-games.jsonl) for the human score,
ceiling and corrected reference. The [summary](matched.json) includes file
hashes. The tests rebuild the comparisons without downloading the decks.
