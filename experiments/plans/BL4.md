# BL4. How short can a useful player be?

Search a finite vocabulary of ordered priorities. Always claim when
legal, play Troops only, draw Troops first, pass when forced and break
remaining ties by hand order then leftmost flag. Both decks remain in
play. Charge each program a stop bit plus four bits for a simple count
or location, five for a pattern and eight for comparing attainable
formations. These are conditional description lengths given the shared
conventions and vocabulary. They do not measure actual human recall.

Use the standard game with Tactics, 200 turns, both seats for every
deal. Score wins as 1, losses as 0 and incomplete games as 0.5. For
development, evaluate every ordered list of up to two distinct priorities
against greedy on deals 38100–38111. Extend each best two-rule policy per
bit length by every unused priority. Break equal scores alphabetically.
Validate the training winner of each bit length on deals 38200–38231
against greedy. Choose the shortest within five percentage points of the
best validation score. Freeze this choice before looking at the test set.

The primary outcome is selected score minus 0.5 against greedy on standard
deals 38300–38395. Use the paired sign-flip test and percentile bootstrap
from BL1 (10,000 repetitions, seeds 812 and 813, unit of resampling is a
deal). At maximum paired SD 0.5, the two-sided 5% test has an approximate
80% power threshold of 14.3 points. It is underpowered for the five-point
preference used during selection. This is not an equivalence test.

Secondary checks on the same primary deals compare the other validation
finalists, including the empty program. Check the selected policy against
the unseen tactical opponent on deals 38400–38431. Report search and
test scores separately, including nulls. Count priority use, narrowing,
and how many distinct legal placements enter each priority on the primary
deals. Do not infer human difficulty or general playing strength from
automated games. No model training or external costs.

Run `timeout 900 python -m battle_line.compress --commit "$(git rev-parse HEAD)"`
with up to four workers, expected a few minutes locally. Save the revision,
programs and pair outcomes to `battle_line/results/compression.json`. Follow
[the method](../METHOD.md).
