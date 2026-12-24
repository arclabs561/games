# What does one more instruction buy?

“Play high” turned 25 losses into wins and 24 wins into losses. One net
win hides 49 reversals on the same 192 games. [One position](questions.md)
shows exactly how the extra instruction can miss a win.

## Try the two priorities

1. **Build the best formation already in reach.** For each Troop play,
   finish that side with cards in hand. Compare the best attainable
   formation, then its total. Respect Fog and Mud. Ignore future draws.
   Keep all ties.
2. **Go where your opponent has the most cards** among those ties.

Use the oldest remaining card, then the leftmost flag. Play only Troops.
Pass if blocked. Claim every provable flag left to right. Draw Troops
when possible. Opponents may use Tactics.

From the repository root, after [setup](../README.md), run

```sh
python -m battle_line.guide
python -m battle_line.guide --give-up 15
python -m battle_line.sim --first short --second greedy --seed 2
(cd battle_line && npm run play -- short tactical --seed 2)
```

The guide chooses the shortest finalist within the specified number of
percentage points of the best validation score. Five points selects
both priorities. Fifteen keeps just the first. Selection never reads
test scores.

## How small is “best”?

Kolmogorov complexity is uncomputable in general. Here we can count
bits in a [fixed vocabulary](../short.py). A simple preference costs
four bits, a pattern five, a formation comparison eight. Add one stop
bit. The two priorities encode as `11100000 1011 0`. This length assumes
the reader already knows the vocabulary and default behavior. Change
the vocabulary and the tradeoff can move.

The eight-bit instruction examined 151,485 candidate placements across
3,507 Troop plays, about 43 per play. The second instruction reached
2,682 plays, examined 29,352 placements, narrowed the choices 1,059
times and changed the first choice 828 times. **2,670 plays still tied.**
A short description can hide a lot of work and depend heavily on hand
order. Nobody's memory was tested.

## How well did it travel?

The [plan](../../experiments/plans/BL4.md) searched 117 lists on 12
deals each. It tried all lists through length two, then extended the
best pair at each bit cost. One winner per cost advanced. Both seats
played each deal against greedy. Each row gives wins on fresh deals.

| Bits | Priorities in order | Validation / 64 | Test / 192 |
| ---: | --- | ---: | ---: |
| 1 | Defaults | 0 | 0 |
| 5 | Build | 0 | 0 |
| 6 | Color | 3 | 14 |
| 9 | Formation | 34 | 99 |
| 10 | Center, color | 1 | 13 |
| 11 | Color, pair | 1 | 12 |
| 13 | **Formation, contest** | **43** | **108** |
| 14 | Pair, formation | 30 | 73 |
| 15 | Center, color, run | 0 | 13 |
| 16 | Color, pair, neighbor | 1 | 12 |
| 17 | Formation, contest, high | 36 | 109 |
| 18 | Pair, formation, contest | 33 | 80 |
| 19 | Pair, formation, neighbor | 30 | 73 |

The frozen choice won 56.25% against greedy. Its margin over even was
6.25 percentage points (95% paired bootstrap interval −0.52 to +13.02,
sign-flip p = 0.096, resampling 96 deals). The advantage is uncertain.
Against tactical on 32 different deals it won only **18 of 64**.
Comparisons with the other finalists are exploratory. The study cannot
establish equivalence within five points or a global optimum.

Next, shuffle hand order without changing any cards. How much of the
score survives? Compare that cost with adding one explicit exception
for immediate wins. Freeze the exception before testing on fresh deals.

[Raw results](../results/compression.json) include discovery scores,
priority counts, both seat outcomes and the source revision.
[Search code](../compress.py) and [checks](../../tests/test_battle_line_short.py)
reproduce the selection.
