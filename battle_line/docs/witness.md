# How much work is one counterexample worth?

You have orange 5, 7 and 10. Across the flag are purple 9 and blue 9.
Red 9 and yellow 9 are both still out. You hold red 9. Play it
elsewhere. Can you claim?

No. Yellow 9 still gives your opponent three of a kind. More
interestingly, **no single reveal can help**. You have found two
ways to beat your formation that need different cards.

This is deal 53028, turn 45, flag 2 in the [practice set](../results/probes.json).

## Try to disprove the claim

1. Find any way the opponent can still beat your completed side.
2. Ignore every hand card outside that example for this particular
   proof. If you play one of those cards, the example survives.
3. If you find a second example, keep only the cards both examples
   need. Stop as soon as they have no missing card in common.
4. To claim, rule out every remaining way for the opponent to win.

A counterexample only has to beat your side. It can be much easier
to find than the best possible formation. In code we already know
the best rank from checking whether a claim exists. The new player
recovers one example with that rank. The player uses step 2, then
checks surviving candidates exactly. It does not search for the
smallest possible intersection.

## Does it pay for itself?

On 96 new deals, short played both seats against tactical under
standard rules. We replayed each of short's 3,897 Troop decisions
through [sweep](attention.md) and [witness](../witness.py).
Both skipped 3,099 searches and found the same first winning move
or no win on every turn. There were 87 winning opportunities.

| Work across the replay | Sweep | Witness |
| --- | ---: | ---: |
| Check a completed side now | 1,920 | 1,920 |
| Recheck it after a reveal elsewhere | 12,995 | 1,222 |
| Check the placement itself | 278 | 278 |
| Reconstruct an opposing completion | 0 | 1,849 |

The [planned comparison](../../experiments/plans/BL6.md) saved
90.6% of remote rechecks (95% paired deal bootstrap 88.8–92.0%,
10,000 resamples, seed 526, no exclusions). The filter fell back
to sweep for 46 cases involving opposing wild cards. The interval
describes this matchup and these short-player trajectories.
The comparison measures decisions, not a change in win rate.

**Break-even.** Recovering one example can cost up to
11,773 / 1,849 ≈ 6.37 ordinary remote rechecks on average before
the saving disappears, if all other costs are equal. Charge for
storage too. The examples contained 3,345 missing cards. The player
kept 926 card–flag associations across the sample, at most five
at once. With costs in recheck units, the filter pays when

    1,849 × cost per recovery + 926 × cost per retained association < 11,773

This model ignores different proof difficulty, lookup overhead and
the time a fact must stay available. It motivates a measurement.
It cannot convert counts to seconds by itself.

## Try the positions

The [generator](../probes.py) selects one question per deal from
short against tactical, alternating seats from seed 53000. Each
ordinary flag has one or two opposing vacancies. A strongest
counterexample contains exactly one card from the player's hand.
The proposed play reveals that card elsewhere. Sometimes a different
completion still wins. Every answer is checked against the projected
game and all possible ways of filling the vacancies.

The offline exercise uses four practice questions and 24 scored
trials. In each half it balances one or two vacancies and yes or
no answers across three conditions. Find the counterexample
unaided, see one during study only, or keep it visible. The card
to reveal appears after study. Compare total time including errors
alongside false claims and missed claims. Interrupted trials are
marked and excluded from the display.

These selected cases test what happens when you break an example.
They exclude the easy case where it survives unchanged. The public
pool is supplied, so this omits board scanning. A supplied example
also costs nothing to generate. Measuring the full human break-even
requires timing people finding their own examples on fresh boards.
Repeated use of the same 28 items confounds practice with recognition.

## Reproduce from the repository root

```sh
python -m battle_line.witness --commit "$(git rev-parse HEAD)"
python -m battle_line.probes
python -m pytest -q tests/test_battle_line_witness.py
(cd battle_line && npm run play -- witness tactical --seed 52001)
```

[The recorded run](../results/witness.json) includes the revision
and one row per deal in seed order. The example turn is the first
saving seen while playing the first seat and then the second.
[Tests](../../tests/test_battle_line_witness.py) replay each
question, check all its completions and exercise the reconstruction
with three and four slots, both with and without Fog.
