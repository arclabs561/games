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

The ranking changes across the archive too. Across all 48 month-and-cutoff combinations, Ground/Ice leads attack and Steel/Flying leads random-choice defense. When the opponent chooses its best attack, Electric/Flying wins in 28 combinations and Steel/Flying in 20. The pooled cutoff-1825 table chooses Steel/Flying, while the other three pooled cutoffs choose Electric/Flying. These are sensitivity checks on overlapping observational data, not 48 independent trials.

Smogon's [Weighted Stats FAQ](https://www.smogon.com/forums/threads/weighted-stats-faq.3478570/) explains that usage weights count team inclusion, with a contribution based on the player's rating uncertainty. It also distinguishes raw team counts from Pokémon that actually appeared in battle. Neither count measures attacks received. The [October 2026 table](https://www.smogon.com/stats/2026-10/gen9ou-1695.txt) and [chaos file](https://www.smogon.com/stats/2026-10/chaos/gen9ou-1695.json) were read again for this check. The calculation reuses the derived shares and source hashes in `usage-typings.json`. Raw statistics have an unknown license and are not copied here.

Weighting the chart answers a defined hypothetical matchup question. Recommending a defender against actual play would require attack choices, switching and the other battle mechanics. The original result with uniform weights and the result with usage weights can both be correct within their stated models.

Run `python -m pokemon.weighted_chart` to regenerate [the comparisons](weighted-chart.json). Tests recompute each pooled score directly from the type chart and check the two attack policies on a single matchup.
