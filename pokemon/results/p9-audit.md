# Do the overnight races measure team strength?

The [first seed](p9-audit.json) contains 100 paired generations and 788,800
selection battles. The two arms used the same opponents in the same order.
Every win, round total, survivor list and champion agrees with the running
implementation. Repeated identical inputs gave 16,336 matching battle records
including actions, weather and winner. These repeats are consistency checks,
not independent evidence. No additional battles were run for this audit.

## A tie can change who breeds

[P9](../../experiments/plans/P9.md) calls for ties in draw order. A stable sort
on the previous standings retained the previous ranking instead. At generation
10 in evolution, entrants 0 and 35 both had 220 wins. The code chose 35.
Among 200 races, changing only the tie rule on the actual participants at
each round would change at least one cutoff in 84 races and the final choice
among the observed eight in 15. Thirteen of those 15 had no earlier cutoff
change in that race. The descendants of alternate survivors were never scored.
These local comparisons cannot reconstruct the outcome of an alternate run.

The archived implementation at 5d573ae8760fe5e00cd5cbb8310c06d691ad8246
remains the authority for P9. Treat its results as exploratory with this
protocol deviation. P10 explicitly ranks by wins then initial shuffled index.

## Levitate is missing from the opponent's reasoning

P9 special-cases Flygon. Ground moves can still rank first against Latios,
which can only have Levitate. Of 23,300 selection games for the evolutionary
race winners, opponents chose Earthquake into Latios on 322 openings. Winners
of the random arm faced 137 such openings in the same number of games.
No candidate ordered a switch on these openings. A faster KO could still
prevent execution. Treat these as commands and avoid attributing wins to
them. The audit checks Earthquake, Mud Shot and Mud-Slap against Levitate,
and Spore against Insomnia or Vital Spirit. It does not inspect every immunity.

Every race champion included Latios. This is one seed with shared ancestors.
It does not establish that every successful Tower team needs Latios. The P9
policy also discounts opposing Guts twice under burn, multiplying expected
physical damage by 0.75 instead of 1.5 for Swellow. P10 uses the corrected
ability checks on both sides. No hidden foe movesets were needed to find these
cases. Opponent held items are assigned inside dome.js after set construction.

## Other limits

- All 4,900 reserved triples were separate from the audited selection draws
  and P3, P5, P6 and P8 panels. Against the two local rehearsals, 36 unordered
  triples repeated and five appeared in identical order. Seed labels differ.
  These are not repeated game records, but the test is not entirely unseen
  by species composition. P10 excludes the prior rehearsal compositions too.
- The candidate is player one against a 500+ base-stat lead in all 2,450
  odd-numbered test games. In the other 2,450 games, only 804 such leads
  appear. Both arms share the imbalance. Side and opponent strength cannot be
  separated from this design. P10 alternates the side in two-game blocks.
- Different genes compiled to the same ordered sets and player 202 times
  beyond the first occurrence within evolutionary races. The random arm
  had no such duplicate. P10 deduplicates compiled builds before racing.
- Of 116 Speed targets on champions, 85 could not reach 121 and the solver
  proceeded to lower goals. Read actual stats from the cards. P10 displays
  missed targets explicitly.
- Five independent IV blocks also change opponents. They test sensitivity
  under joint sampling, not the causal effect of an IV alone. Conditional
  on the opponent distribution, the main comparison resamples seeds and
  common seven-game blocks. It cannot establish cartridge streaks.
- A fixed-level validator and the one-save catalog do not certify an exact
  RNG frame, ability availability on a particular save or preparation time.
  Emerald initializes a roaming Latios with fixed IVs and personality in
  [roamer.c](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/roamer.c#L91).
  Re-encountering it cannot reroll the specimen.

Run `python -m pokemon.overnight_audit RUN --root PRET --pairs 100 --fixture FIRST --fixture SECOND`.
The audit reads only the requested paired prefix of the compressed game journal.
It checks the archived source identifiers and published seed labels. It does
not independently replay the simulator, refit Ridge or prove that the policy
would work against humans. Keep the initial data and the corrected comparison
separate.
