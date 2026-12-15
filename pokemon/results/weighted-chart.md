# Usage tells us who is on the team

Which typing takes the least damage against the Pokémon people use? The answer needs a second choice. When the opponent has two types, which one attacks?

Keep all 162 typings present in Generation 9 as candidates. Compare each with the same 147 opponent typings in the archived Gen 9 OU data at cutoff 1500. Give every opponent typing equal weight, or use its share of team slots pooled equally over the twelve months from November 2025 through October 2026. Normalize the listed usage shares to one. The archived pool retains 99.864% of the mass. This is an exploratory calculation using those existing data.

In the first defense model the opponent chooses the native-type move that hits hardest. In the second it chooses uniformly among its one or two native types. These models have the same opponents and usage weights.

| Opponent weights | Best attack typing | Least incoming, opponent chooses best | Least incoming, opponent chooses randomly |
|---|---|---|---|
| Equal across 147 typings | Ground/Ice, 1.850 | Steel/Fairy, 0.993 | Steel/Fairy, 0.742 |
| Pooled team usage | Ground/Ice, 1.867 | Electric/Flying, 0.966 | Steel/Flying, 0.733 |

Every value is an average type multiplier. Power, stats, abilities, items, coverage moves and Terastallization are absent. A Ground/Ice Pokémon is not required to have a viable move of each type. There is no combined attack-plus-defense score here.

The policy difference is visible without a dataset. Ground/Water attacking Steel/Flying can use Ground for zero damage or Water for a multiplier of one. Random choice gives one half. Choosing the stronger move gives one. Against Steel/Fairy the same two options give two and one. Usage frequencies tell us nothing about which choice was made.

## Can one opponent reverse the ranking?

**No.** Give the opponent one or two native attacks of equal base power. Switching from uniform choice to the strongest attack can create or break a tie. It cannot strictly reverse two defenders. Suppose A takes a larger worst hit than B. The chart gives only 0, ¼, ½, 1, 2 and 4. So A’s worst hit is at least twice B’s. Even if A takes zero from the other attack, its mean is at least B’s maximum.

**Two opponents suffice.** Choose Normal or Fire/Poison with equal probability. Electric/Flying takes 1 from all three attacks. Steel/Flying takes ½ from Normal, 2 from Fire and 0 from Poison. If Fire/Poison picks Fire with probability $p$, the mean against Steel/Flying is $1/4+p$. It wins at $p=1/2$, ties at $p=3/4$ and loses at $p=1$. Neither opponent individually reverses the ranking. Changing how often one of them wastes a turn changes the winner overall.

The two-attack limit matters. Allow one opponent equal access to Fire, Poison and Ground. Against Steel/Flying these give 2, 0 and 0. Against Normal all three give 1. Steel/Flying wins on the mean and loses on the maximum. This last example gives all three moves equal power and ignores same-type bonuses.

## How stable is the winner in the data?

The ranking changes across the archive too. Across all 48 month-and-cutoff combinations, Ground/Ice leads attack and Steel/Flying leads random-choice defense. When the opponent chooses its best attack, Electric/Flying wins in 28 combinations and Steel/Flying in 20. The pooled cutoff-1825 table chooses Steel/Flying, while the other three pooled cutoffs choose Electric/Flying. These are sensitivity checks on overlapping observational data, not 48 independent trials.

Smogon's [Weighted Stats FAQ](https://www.smogon.com/forums/threads/weighted-stats-faq.3478570/) explains that usage weights count team inclusion, with a contribution based on the player's rating uncertainty. It also distinguishes raw team counts from Pokémon that actually appeared in battle. Neither count measures attacks received. The [October 2026 table](https://www.smogon.com/stats/2026-10/gen9ou-1695.txt) and [chaos file](https://www.smogon.com/stats/2026-10/chaos/gen9ou-1695.json) were read again for this check. The calculation reuses the derived shares and source hashes in `usage-typings.json`. Raw statistics have an unknown license and are not copied here.

Weighting the chart answers a defined hypothetical matchup question. Recommending a defender against actual play would require attack choices, switching and the other battle mechanics. The original result with uniform weights and the result with usage weights can both be correct within their stated models.

Run `python -m pokemon.weighted_chart` to regenerate [the comparisons](weighted-chart.json). Tests recompute each pooled score directly from the type chart and check the two attack policies on a single matchup.
