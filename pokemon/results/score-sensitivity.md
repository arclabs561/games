# The best starter changes when the comparison list changes

Keep the same 21 final starter species from Generations 1 to 7. Use each species' base form, the Generation 7 stats and the Generation 6 type chart throughout. No opponent or move changes in this comparison. Only the lists used to turn stats and typing into percentile scores change.

The notebook adds a base-stat percentile to a typing percentile. The typing percentile itself comes from adding separately rescaled attack and defense sums. For every row below, use exactly that rule with the stated references.

| Reference | First | Second | Strict reversals among 210 pairs |
|---|---|---|---:|
| All forms | empoleon | primarina | 0 |
| Exclude Megas from both references | empoleon | primarina | 0 |
| One base form per species | empoleon | primarina | 0 |
| Only starters for stats | infernape | swampert | 35 |
| Only starter typings | empoleon | primarina | 0 |
| Only starters for both | infernape | swampert | 32 |

**Why it flips.** Empoleon has a base-stat total of 530 and Infernape 534. Across all forms their stat percentiles differ by 1.26 points. Among the starters the same four base-stat points become 33.33 percentile points, a 26.5-fold increase. The typing scores can stay exactly as they were and Infernape still takes first place. Stat totals are crowded together among starters. Percentiles stretch those small differences until they outweigh Empoleon's typing advantage.

Removing Megas or counting one base form per species does preserve the winner and every strict pairwise order here. The sensitivity comes from comparing starters with other starters. Neither reference is established as a measure of battle value. Equal weights on two percentiles do not define equal importance in play. The claim that Empoleon wins this particular scoring exercise survives. A claim that it is the best starter needs a battle objective and a test against that objective.

The notebook's displayed filter includes 23 forms of those 21 species. It also includes Battle Bond Greninja and Ash Greninja. This comparison uses only each species' base form in every row, so those extra candidates cannot explain the flip.

Rebuild with `python -m pokemon.score_sensitivity`. The tests independently calculate the midranks using exact fractions and check the changed winner, reversals and fixed typing component. This is a deterministic sensitivity check, with no sampled battles.
