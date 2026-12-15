# Rules a person can follow

How the strategy cards were searched and pruned, the frontier, and published strategies for people. Moved unchanged from the [Yahtzee README](../README.md), which keeps the short answers. "Exact" means computed by the dynamic program in double precision.


A **card** is two ordered lists of short rules. The keep list says which dice to keep before a reroll, and the box list says where to score the final roll. Each rule tests a few facts a player sees at a glance: the shape of the roll, which boxes are open, how many rolls are left, and whether the upper total is on pace for the bonus. When no box rule applies, the roll goes where its points minus a **par** value are largest, with par a table of 13 round numbers. A card fixes every choice of the game, so its expected score is computed exactly, in about 10 seconds, by following it forward from the empty score card.

Cards were grown one rule at a time (`learn.py`). Each step sampled the card's own decisions, estimated which new rule or par change would gain most, scored the best few candidates exactly, and kept the first that raised the exact score. Five searches ran on GitHub Actions: three from a six-rule starting card and two from the empty card. The two from the empty card were stopped after 45 minutes. Then the best 30-rule card was **pruned**: rules were removed one at a time, each time the one whose removal cost least, and each shorter card was scored exactly. The pruned cards beat the searches' own short cards at every size below 26 rules. In all, 220 cards were scored. The frontier below is the best card for each number of rules; every point on it is exact.

<img src="../frontier.svg" width="760" alt="Expected score against the number of rules on the card. The frontier rises from 194 with no rules to 243.2 with 8 rules and levels off near 245 from 20 rules on, about 9 points below the optimal 254.59. Glenn's 25-rule list sits at 226.">

*Gray dots are the cards along each search and each pruning; the blue line is the best found for each size. Past 8 rules each rule adds little, and the gains stop near 245.*

| Rules | Best score found | Below optimal |
|---:|---:|---:|
| 0 | 194.21 | 60.37 |
| 1 | 225.02 | 29.57 |
| 2 | 231.16 | 23.43 |
| 4 | 239.30 | 15.29 |
| 8 | 243.18 | 11.41 |
| 12 | 243.95 | 10.64 |
| 16 | 244.62 | 9.97 |
| 20 | 245.05 | 9.54 |
| 26 | 245.31 | 9.28 |
| 40 | 245.37 | 9.22 |

So short lists of this kind get within about 9 points of optimal and no closer. The split of the sheet's loss above suggests where to look: keeps that depend on more than the most common face, the longest run and the pairs.

**Published strategies for people.** Glenn ([2007](https://doi.org/10.1109/CIG.2007.368089)) gives a rule list for keeps (12 rules) and one for boxes (13 rules), with a fallback order of boxes, and reports an average of 218.18. `glenn.py` follows his words, with the readings stated in its docstring, and scores 226.09 (exact; 20,000 seeded games gave 226.01 ± 0.92). The gap of 7.9 points was not resolved. His tables leave open what a keep rule such as "Small straight" keeps, and whether a "tripleton" may be four of a kind. Glenn also reports 170.45 for a novice who keeps the most common face and plays for Yahtzee bonuses, and up to 250.41 for strategies that a computer, not a person, can follow. Student reports at KTH give 221.68 ([Felldin and Sood 2012](https://www.csc.kth.se/utbildning/kth/kurser/DD143X/dkand12/Group5Mikael/report/MarkusFelldin_VinitSood.pdf), a million simulated games) and 211.04 ([Dahlbom Norgren and Svensson 2013](https://www.csc.kth.se/utbildning/kth/kurser/DD143X/dkand13/Group1Vahid/report/Optimal_Yahtzee_Nils_DN_&_Philip_S.pdf), 100,000 games) for heuristic programs. Both play without the Yahtzee bonus, so they compare with 245.87, not 254.59. Verhoeff's [Proficiency Test](https://www-set.win.tue.nl/~wstomv/misc/yahtzee/instr-pt.html) scores a person's game choice by choice and asks for a mean loss below 0.2 points per choice. None of these was rescored here except Glenn's lists.

## Would a stronger bonus preference or earlier straight chase help?

Neither of these two fixed edits improves the saved eight-rule sheet. Each changes one instruction, leaves the other rules and par values alone, and plays the entire game. These were chosen comparisons, not a search for the best multiplier or run length. Scores come from [matched-replay.json](matched-replay.json), computed in double precision by both forward state probabilities and backward values; the two totals differ by less than 10⁻⁹.

| Eight-rule card | Mean score | Change from saved sheet |
|---|---:|---:|
| Saved sheet | 243.178 | 0 |
| Upper-box multiplier 3.5 instead of 2.75 | 241.172 | −2.006 |
| First Large Straight rule accepts three-long instead of four-long runs | 232.929 | −10.249 |

The multiplier has two effects. With all boxes open, a final roll of 1 2 3 5 6 has an Aces margin of 1 − 4 = −3 and a Chance margin of 17 − 27 = −10. The saved multiplier makes Aces' margin −8.25, so it chooses Aces. At 3.5 the margin is −10.5, so it chooses Chance. A larger multiplier rewards above-par upper scores but also penalizes below-par ones; it does not mean putting more rolls in the upper section.

With all boxes open and two rerolls left, roll 1 2 3 6 6. The saved sheet keeps 6 6; the straight edit keeps 1 2 3. Its rule also fires with one reroll left, and accepts runs touching an end as well as middle runs. Chasing more often is costly over the whole game. The loss in Large Straight points on the original scorecard does not by itself justify this change.

Run `uv run python -m yahtzee.study matched-replay` to regenerate the comparison and the Glenn sensitivity checks below. Keep the saved sheet after these two tests; a better same-length rule remains a separate question.

## Which reading of Glenn's words was tested?

[Glenn’s paper](https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/IEEE_SSCI_2007/CI%20and%20Games%20-%20CIG%202007/data/papers/CIG/S001P018.pdf) specifies first match in Tables V and VI. A scoring rule that gives zero cannot match. If none matches, take the first unused box in the order Aces, Chance, Twos, Yahtzee, Four of a Kind, Large Straight, Small Straight, Threes, Full House, Fours, Three of a Kind, Fives, Sixes. Table VII reports 218.18. The default implementation gives 226.086. Both readings below keep the printed rule order and fallback order fixed.

- With all boxes open, 2 2 2 2 6 keeps the four twos under the default “three or more” reading of tripleton. Reading tripleton as exactly three, in both keeps and scoring rules, makes this policy keep the six. Its full-game mean falls to 192.831. That does not explain the published value.
- With Small Straight filled and Large Straight and Chance open, 1 2 3 4 4 keeps 1 2 3 4 under the default reading. The alternative “stand on a small straight” keeps all five dice. This can sacrifice the remaining chance of a Large Straight. Its mean is 215.831, still 2.349 points below the published value.

There is evidence for the default straight reading. In the paragraph after Table VI, Glenn says that the evolved Small Straight rule keeps the longest consecutive sequence. That explains the action in the related scheme, although it does not define every word in the sample policy.

One apparent ambiguity makes no difference to the default policy. Does a singleton mean a face shown exactly once, or one die taken from any group? A repeated face eligible for either singleton rule has already matched an earlier pair or triple rule. The tests check every roll, all 8,192 filled-box masks and both bonus flags. Whenever the default keeps exactly one die, that face appears only once. Tightening the singleton condition therefore cannot close the 7.9-point gap. This conclusion depends on the default reading of tripleton as three or more.

The generator records each reading's forward and backward score and gap to 218.18. Agreement between local evaluators checks these implementations. Author code or explicit answers about the remaining choices are still needed to reconcile the published policy.
