# BL1. Does checking every flag help?

Exploratory deals 0–99 exposed missed wins. Freeze the original greedy
policy as the opponent. Compare tactical and greedy on the same standard
deals 4100–4163 in both seats against that opponent. Hold Tactics, shuffle
and turn limit fixed. The unit is a deal. Average both seats, scoring a
win as 1, a loss as 0 and a stall or timeout as 0.5. Greedy against itself
scores 0.5 by symmetry.

The sole primary outcome is the mean paired difference from 0.5. Use a
two-sided sign-flip test with 10,000 draws and a 95% percentile bootstrap
over deals with 10,000 draws (seeds 812 and 813). With no paired pilot
for this new policy, bound the population SD by 0.5. The conservative
80% power threshold is 17.5 points at 5% significance. This is underpowered
for a useful five-point gain. Report the estimate and interval either way.

Secondary engineering checks use eight new deals 4300–4307 in both seats
against tactical. Compare probabilistic, search (eight simulations), and
a linear value policy trained separately for each of five seeds 0–4.
For each seed train on 24 exploratory self-play deals starting at
5000 + 24 times the seed. The training players use greedy with exploration,
never tactical. Report each seed, mean, spread and interquartile mean.
These small checks can catch regressions, not establish a ranking.
No human data or paid services.

Run from the tested commit with
`timeout 900 python -m battle_line.benchmark --commit "$(git rev-parse HEAD)"`.
Allow 15 minutes locally, expected under five. Write seeds, outcomes,
weights, commit and summaries to `battle_line/results/benchmark.json`.
Publish failures, stalls and null results. Follow [the method](../METHOD.md).
