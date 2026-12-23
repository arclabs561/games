# How much can five searches establish?

Generation I's original bootstrap interval excluded zero. Its five paired
win-count differences were 0, 4, 6, 14 and 0 out of 64 games each. There
are only three nonzero comparisons. Enumerating all 32 sign assignments
gives a two-sided p of 0.25. Holm adjustment across four generations
raises it to 0.75. This sensitivity check gives no basis for declaring
an evolutionary advantage at the 5% level.

| Generation | Mean gain, points | Positive / zero / negative seeds | Sign p | Holm p | Omit one seed, points |
|---|---:|---|---:|---:|---|
| I | +7.50 | 3 / 2 / 0 | 0.250 | 0.75 | +3.91 to +9.38 |
| II | +5.00 | 3 / 1 / 1 | 0.625 | 1.00 | −0.39 to +8.98 |
| III | +2.81 | 2 / 0 / 3 | 0.750 | 1.00 | −2.73 to +6.25 |
| IV | +13.13 | 4 / 0 / 1 | 0.188 | 0.75 | +8.20 to +19.14 |

Each difference compares the evolved winner with equal-budget random
selection on the same 64 test opponents. Omitting one search leaves four
searches. That range shows sensitivity to a seed. It is not an uncertainty
interval. Generation III's positive mean coexists with losses on three of
five searches. Its two larger gains determine the average.

This is a post hoc sensitivity analysis of P46. The sign enumeration is
exact for its reference distribution. Statistical validity requires
independent paired seed differences with exchangeable signs under the null.
Algorithm labels were not randomly assigned, so symmetry is an assumption.
Even five nonzero pairs have a minimum two-sided p of 0.0625. More games
within five searches cannot overcome that resolution. More independent
searches would help, together with fresh opponent pools and players.

P42's support-rule search has differences 0, −3, −6, −1 and +1 wins.
Its mean is −2.81 points and sign p is 0.375. Omitting one search gives
−3.91 to −1.17 points. This separate descriptive check receives no Holm
adjustment with P46. It also gives no equivalence claim.

These checks preserve the published bootstrap intervals and expose their
small-sample sensitivity. They cannot remove simulator errors, weak
baselines, choice of opponent pool or adaptation to one player. All
comparisons remain exploratory. The [generated values](uncertainty.json)
come from the [script](../frontier_uncertainty.py), with no new battles.

    python -m pokemon.frontier_uncertainty
