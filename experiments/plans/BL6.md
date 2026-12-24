# BL6. Can a single counterexample reduce the cost of proof?

Compare sweep and a witness filter on fresh standard deals 52000–52095
against tactical, short in both seats, both decks. Use every short
Troop decision. Preserve the order of sweep and its test for whether
any victory is feasible. For each unclaimed full friendly side where
the opponent is incomplete and can beat it, recover one best opposing
completion. Test reveals only for hand cards in that completion.
Allow a full fallback for wild cards or unsupported cases.

Primary descriptive estimate is the fraction of sweep's remote
rechecks avoided, ratio of summed counts. Give a 95% paired bootstrap
interval over deals, 10,000 resamples, seed 526, excluding and counting
zero denominators. No testing, tuning or general time claim. Require
exact agreement on first winning move including no win. Report current
and local checks, reconstruction work and storage separately. A saving
in full proof checks need not save mental effort. Trial selection for
an offline human exercise and other analyses are exploratory.

Run timeout 900 python -m battle_line.witness --commit SHA with at
most four workers and no external spend. Save deal counts, examples
and revision in battle_line/results/witness.json.
Follow [the method](../METHOD.md).
