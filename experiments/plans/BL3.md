# BL3. Planning for the reply

BL2 left advanced play unresolved. Compare a TypeScript reply-aware
player with the frozen BL2 planner on fresh advanced deals 29100–29163
with Tactics enabled, 200 turns, both seats per seed. Keep the same
engine and shuffle. No training. Use deals below 1000 and earlier BL2
replays for exploratory development only.

Primary metric is average score minus 0.5 head-to-head. Score wins as 1,
losses as 0 and stalls or cutoffs as 0.5. Pair both seats within a deal.
Use BL1's two-sided sign-flip test and 95% percentile bootstrap over
deals, 10,000 replicates, seeds 812 and 813. With no paired pilot at
registration and SD bounded by 0.5, the conservative 80% power threshold
at 5% is 17.5 percentage points. This is underpowered for a five-point
gain. Report estimates, intervals and any null or negative result.

Secondary check against tactical on advanced deals 29200–29231, also
both seats. No separate significance claim. Both comparisons are between
software policies. They cannot identify a single feature's effect.
Keep the current advanced default unless the primary interval clears
zero and the new player also beats tactical on the secondary check.

Run `timeout 900 python -m battle_line.replies_benchmark --commit "$(git rev-parse HEAD)"`
from the repository root. Record the revision, outcomes and summaries
in `battle_line/results/replies.json`. Use four local workers, expected
five minutes and a hard cap of 15 minutes. No paid jobs. Follow
[the experiment method](../METHOD.md).
