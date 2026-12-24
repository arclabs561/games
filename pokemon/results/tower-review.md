# Do better IVs or better guesses win more Tower battles?

Raising every IV to 31 added 2.65 wins per attempt across 210 random
level-50 teams. Looking up which sets an opponent may carry added 0.22,
with an interval that includes zero.

| Question | Before | After | Gap | 95% interval |
|---|---:|---:|---:|---:|
| All IVs 31, 210 teams at level 50 | 11.47 | 14.13 | +2.65 | 2.33 to 2.99 |
| Slaking lead for Dragonite, level 100 | 40.26 | 42.22 | +1.96 | 0.93 to 3.00 |
| Look up possible sets, 210 teams at level 50 | 11.77 | 11.98 | +0.22 | −0.10 to 0.54 |

Entries are mean wins before the first failure, capped at 70. Each
comparison plays both arms on the same schedules.

## Are the archived IVs unlucky?

No. Redrawing every IV uniformly from 0 to 31 changed the mean by +0.13
(−0.14 to 0.39). The 31s are an upper bound. They carry no cost for
breeding or catching such a specimen.

## Does Slaking belong in front?

Slaking / Latios / Tyranitar beat the [P34](p34.json) team, Latios /
Tyranitar / Dragonite, by 1.96 wins on 1,024 fresh schedules. Every IV
was 31 on both sides. Silver clears were 71.4% and 69.5%. Gold clears
were 1.2% and 1.7%, so the longer average did not bring more Golds.

## Does knowing the opponent's set help?

The usual player assumes generic stats and attacks until it sees a move.
The lookup player averages over the sets that trainer may use. A third
player sees the true set, which no real player could. At level 50 the
true set added only 0.03 wins over the lookup (−0.03 to 0.12). For this
player, better guessing has little left to give. Its decision rules
were unchanged, and a player that plans around sets could gain more.

At level 100 the lookup gave the P34 team 1.48 more wins (0.16 to 2.79)
and the Slaking team 0.16 (−1.12 to 1.45).

## Can teams share evidence?

A ridge regression scored 1,023 ordered trios by their members, slots
and pairs instead of each trio's own starts. We compared both scores
with 48 fresh starts for 120 random trios.

| Starts per trio | Rank correlation, own mean | Shared members | Interval of the gain |
|---:|---:|---:|---:|
| 1 | 0.34 | 0.53 | 0.07 to 0.32 |
| 2 | 0.46 | 0.63 | 0.07 to 0.29 |
| 4 | 0.74 | 0.83 | 0.02 to 0.17 |

The planned comparison used two starts. There the top 20 by shared
members won 0.46 more than the top 20 by own mean (−0.86 to 1.76).
At four starts the gap was 1.32 (0.44 to 2.19). Only 14 members were
in the pool, so each appeared in many trios. A catalog of 108 species
gives each member and pair far fewer trials per trio.

## What was planned?

[IVs and Slaking](tower-review/PLAN5.md), [shared members](tower-review/PLAN6.md)
and [set lookup](tower-review/PLAN7.md) each have a plan that says it
was written before scoring. The plans were not committed here before
the runs, so the history cannot confirm that order.

An earlier, unplanned run compared teams from human record streaks.
Its [lengths and teams](tower-review/iv-and-human-teams.json) are kept.
A human record is the best of many attempts and cannot be compared with
these means. Its three P34 rows match the P34 archive exactly.

IVs and Slaking used the player and worker at commit d8ec5fb. Shared
members used the older trainer. The lookup patch and the battle scripts
are not in this repository, so the battles cannot be rerun from here.
The same limits as [P67](p67.md) apply to the simulator and schedules.

Recompute every number above from the archived lengths:

    python -m pokemon.tower_review

Intervals resample schedules, or teams and schedules for the 210-team
rows, 10,000 times with seed 0. The rank intervals resample trios.
