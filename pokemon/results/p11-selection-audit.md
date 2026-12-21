# How often could the 100-turn limit change selection?

In the [first 1,400 paired generations](p11-selection-audit.json), the
baseline evolutionary search reached the turn limit 96,303 times in
5,521,600 battles. Enhanced evolution reached it 53 times in the same
number of battles. Both methods score these unfinished games as non-wins.
The archive records 15 other draws. The cutoff is an experimental rule.

All capped games involved training opponents 10 or 20 (zero-based).
One has Wynaut and the other leads with Wobbuffet. The action log does
not identify the eventual winner. The imbalance makes it unsafe to treat
a selection advantage as evidence of better unrestricted battle play.

## What the bounds mean

At each cutoff, hold the observed entrants fixed. Give one excluded
entrant wins in all its capped games to date. Leave the other scores
unchanged. If that entrant outranks the last qualifier on wins and
original shuffled order, some resolution of the caps could change who
advances. Conversely, this is the most favorable ranking that entrant
can reach. If no excluded entrant can cross the cutoff, the observed
selection is invariant to every resolution at that stage.

The baseline had at least one sensitive stage in 972 generations.
The enhanced search had one. In the last round alone, the winner among
the observed eight was sensitive in 944 baseline generations and zero
enhanced generations. These are bounds on possible changes. They cannot
tell us who would win a longer battle or simulate different descendants.

## What was checked

The first seed and the first 400 generations of seed two are exploratory.
The audit verified both compressed file digests, regenerated opponent
panels, checked side and winner accounting and reconstructed each halving
round, tie order, totals and champion. It excluded held-out games. Both
arms use Ridge and evolution. The baseline also mutates survivors.

From the games root, set RUN to the P11 run directory. Use a new output file.

    python -m pokemon.scale_audit --run "$RUN" --steps 1400 --out audit.json
    python -m pokemon.scale_audit_plot audit.json "$RUN.log" audit.png
    python -m pokemon.scale_replay --run "$RUN" --sim "$SIM" --root "$PRET"

The last command compares the optional offline worker with 60 saved games
from steps 1 and 1,400 including four caps. It checks compressed actions,
weather events, outcomes and caps. It does not establish a throughput gain.

## Player and specimen limits

The simulator applies battle mechanics separately from the player's
estimates. In dome_policy.js, estimate gives level 50 Shedinja 79 HP
instead of one. Residual weather estimates round one sixteenth of one HP
down to zero. These can mislead the tactical player. Damage and power
players have no voluntary switch when attacks fail against Wonder Guard.
These are reasons to retest finalists with stronger opponents.

The catalog uses a restricted move pool. For instance, Metang can learn
Meteor Mash at 50 before evolution in Emerald. The final-species move
generator misses this route. IV draws model imperfect specimens without
verifying the encounter RNG or pricing resets. P11 cannot establish the
best roster obtainable on one save.
