# Which player should I use?

For standard play, see the newer [planner comparison](planner.md).
This page covers the first benchmark. In the greedy mirror match on deal 2,
turn 27, P0 can win by playing the orange 1 away from flag 2.
The opponent has an orange 2 there. The orange 4 already lies elsewhere.
Exposing the 1 rules out both possible orange Wedges. Three sixes
therefore secure flag 2 next to P0's flags 3 and 4.

[Replay tests](../../tests/test_battle_line_players.py) stop before the
original errors on deals 2, 10, 19, 58 and 90. Each new policy must
find a winning play from that same observation. These are regression
cases, separate from the benchmark.

## Paired deals

[BL1](../../experiments/plans/BL1.md) fixed the deals before training.
The [run record](../results/benchmark.json) names the evaluated commit.
Each pair gives the tested player's outcome as first and second player.
The letters W, L, S and T mean win, loss, stall and turn limit.
A stall or cutoff earns half a point for this comparison only.

Against greedy, tactical won 94 and lost 34. The paired advantage over
greedy self-play was **23.4 percentage points**. The 95% bootstrap
interval was +16.4 to +30.5 points. The two-sided sign-flip test gave
p ≈ 0.0001. Both procedures resampled whole deals with both seats.
The design could detect about 17.5 points under the conservative
variance bound. Small changes require more deals.

## Smaller checks against tactical

Each row used the same eight fresh deals in both seats. Treat these
as checks on the implementation. They give little precision for ranking.

| Player | Score over 16 games |
| --- | --- |
| Probabilistic, eight samples | 10/16 |
| Search, eight simulations | 6/16 |
| Learned, training seeds 0 through 4 | 9, 12, 5, 10 and 11 wins |

The learned mean was 58.75%, with a population standard deviation
of 15.10 percentage points across seeds. Dropping the highest and
lowest seed gave 62.5%. TypeScript uses the saved weights from seed 0.
The Python CLI trains on demand with the selected training seed.
The training target is the final outcome. The features count flags,
threats, completed sides, formation strength, promising pairs, occupied
slots and Tactics use. The weights adjust tactical scores.

## Limits

The [sampler](../strategy.py) respects visible cards, your hand, deck
counts and known Scout cards. It treats other hidden assignments as
equally likely. It does not infer intent from a bluff. Its formation
estimate can count the same future card at two flags. Public claim
proofs remain exact under the stated conventions.

[Search](../search.py) samples a deal at the root of each simulation.
It shares visit and value estimates across identical observations.
It models a greedy reply, then uses a short list of follow-ups and
a fixed board evaluation. The small budget rarely revisits a deeper
observation. The results measure play against software opponents only.
