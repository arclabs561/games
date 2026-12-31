# Yahtzee

How often can you beat the [cheat sheet](#the-cheat-sheet)? Give each player their own dice and scorecard. If you always play for the highest average score and your opponent follows the sheet, you win 57.03% of games, tie 0.62%, and lose 42.35%. Those chances come from counting the two score distributions.

[Paper](https://github.com/arclabs561/games/releases/latest/download/yahtzee.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/yahtzee-phone.pdf)

The sheet has eight rules for keeping dice. To use it you also need thirteen target scores, a multiplier for the upper bonus and a fallback keep. It averages 243.18 points, about 11.41 below optimal play. The upper bonus and Large Straight account for nearly eight points of that gap.

<img src="scorecard.svg" width="420" alt="A Yahtzee score card listing the thirteen boxes and the two bonuses, with the cheat sheet's average points in each box beside optimal play's.">

*The average points in each box, for the cheat sheet and for optimal play, both exact. The sheet earns the upper bonus in 54.46% of games against 68.12%, which is 4.78 points of its 11.41-point loss; Large Straight accounts for 3.14 more. The sheet makes slightly more Yahtzees than optimal play does.*

## Rules as modeled

The [Hasbro rules](https://www.hasbro.com/common/instruct/40958.pdf), as Verhoeff reads them on his [rules page](https://www-set.win.tue.nl/~wstomv/misc/yahtzee/rules.html):

- Each turn has up to three rolls of five dice. Before each reroll the player keeps any dice, not necessarily the ones kept before. The roll then goes in one open box, possibly for zero.
- The upper boxes score the dice of their face. Three and Four of a Kind and Chance score the sum of the dice, Full House 25, Small Straight 30, Large Straight 40 and Yahtzee 50. A Yahtzee is not a full house.
- 35 points if the six upper boxes total 63 or more.
- 100 points for each further Yahtzee once the Yahtzee box holds 50 (the **Yahtzee bonus**). It does not count toward the 63.
- The **Joker**: once the Yahtzee box is filled (with 50 or 0) and the upper box of the Yahtzee's face is filled, a Yahtzee scores 25, 30 and 40 in Full House and the straights.

Verhoeff and Glenn let the player put a Yahtzee in any open box (**free choice**). The Hasbro text instead forces the upper box of its face if that box is open, and otherwise a lower box. That **forced** reading is solved too.

## Results

"Exact" means computed by the dynamic program in double precision; changing the order of the sums moves the mean by about 10⁻¹³. "Simulated" numbers give the number of games and a 95% interval. The last column links the note in [`results/`](results/README.md) with the detail.

| Result | How it is known | Detail |
|---|---|---|
| Optimal play scores 254.5896094820 on average; 245.8707745141 without the Yahtzee bonus and the Joker | Exact; agrees with Verhoeff (1999) on both means (254.5896, 245.87) and with Glenn (2006) on the first (254.59), and with thirteen positions of Verhoeff's slides to two decimals | [optimal](results/optimal.md) |
| The fraction attributed to Kelly and Liese on Verhoeff's page, 254.5893738837, is 0.000236 below that | Exact division of the webpage's fraction; its relation to the published paper remains unverified | [optimal](results/optimal.md) |
| The score has standard deviation 59.6117 and median 248; it is 300 or more in 14.33% of games | Exact distribution; agrees with Verhoeff | [optimal](results/optimal.md) |
| The Yahtzee box holds 50 in 33.74% of games; a Yahtzee bonus is earned in 8.245% | Exact | [optimal](results/optimal.md) |
| The upper bonus is worth 16.75 points, the Yahtzee bonus 8.50 and the Joker 0.62; forced placement costs 0.0019 | Exact, one solve per variant | [variants](results/variants.md) |
| Greedy play scores 217.3074, 37.28 below optimal; Glenn reports 218.54 | Exact; the gap depends on how ties are broken | [variants](results/variants.md) |
| After the first roll, every die of the most common face is the best keep for 6,156 of 7,776 rolls | Exact | [openings](results/openings.md) |
| The cheat sheet (8 rules) scores 243.18; the best card found with 40 rules, 245.37 | Exact for each card; the search is seeded, so "best found" | [card-search](results/card-search.md) |
| Glenn's rule lists for people score 226.09 under the readings here; he reports 218.18 | Exact (20,000 seeded games: 226.01 ± 0.92); gap of 7.9 not resolved | [card-search](results/card-search.md) |
| Of 17 pieces of advice, 9 cost under half a point; "stop rolling on three of a kind" costs 36.18 | Exact, one solve per piece | [advice](results/advice.md) |
| Optimal play averages 254.80 ± 0.83 and greedy 217.42 ± 0.68 in seeded games | Simulated, 20,000 games, seed 1, 95% interval; contains the exact values | [variants](results/variants.md) |
| Head to head, optimal play for the mean beats the cheat sheet in 57.03% of games and ties in 0.62% | Exact; in 20,000 seeded games of each (seeds 3 and 4), 57.32% (56.63% to 58.00%) | [head to head](#how-often-does-optimal-play-beat-the-cheat-sheet) |
| Playing to beat the sheet's score raises that to 57.35%; against optimal play, to 50.02% from 49.66%, or 50.36% with a tie as half a win | Exact; one solve per opponent, on GitHub Actions | [head to head](#how-often-does-optimal-play-beat-the-cheat-sheet) |
| The best chance of scoring 250 or more is 54.19%, against 48.37% for optimal play; of 300 or more, 17.60% against 14.33% | Exact, a solve for every target at once; checked against brute force on small games | [targets](#what-is-the-best-chance-of-reaching-a-score) |
| The best chances sum to 264.4781, not an attainable mean; Pawlewicz reports 264.449 | Exact; disagrees with a cited source by 0.029, cause unknown | [targets](#what-is-the-best-chance-of-reaching-a-score) |

## How the results are checked

- **Brute force.** `brute.py` solves small games by plain recursion, with exact fractions, ordered dice and the whole score card as the state. It shares nothing with the solver except the scoring rules. On seven small games, three of which differ only in their Joker reading, the two methods differ by less than 10⁻¹³.
- **Closed forms and published values.** One-box games have closed forms. The full solve matches Verhoeff's and Glenn's values and visits 536,448 states between turns, as Verhoeff gives.
- **Three ways to the mean.** The solver's value, the mean of the computed distribution and the sum of the per-box means differ by less than 10⁻¹³. Seeded simulations of small games match their exact distributions.
- **Cards scored twice.** A strategy card is scored by two programs that share only the card: the solver told to follow it, and the card's own forward and backward passes in `human.py`. They agree to 10⁻⁹ on every state the tests compare. Seeded games played by the card agree with the exact means.
- **Committed numbers.** The tests recompute the committed scores of the cheat sheet, Glenn's lists, the shortest cards on the frontier and one piece of advice. They check that this README holds the cheat sheet as `cards.py` writes it. They also count opening rolls with a repeated face and check which upper-section bonus totals are reachable.

The full-game values use double precision. A [rounding-error bound](results/method.md#can-rounding-explain-the-disagreement) is below one hundred-millionth of a point, even if rounding changes a near-tied decision. That rules out ordinary rounding as the cause of the disagreement with the quoted fraction. It does not check that both programs implement the same rules.

## The cheat sheet

We have no timings for a player using the sheet.

Before each reroll, keep the dice of the first rule that applies.

1. If the roll has four or more in a row and Large Straight is open: keep one die of each face in the longest run.
2. If the roll has four or more in a row and Small Straight is open: keep all five.
3. If the most common face is 4 or more and the most common face's upper box is open: keep every die of the most common face.
4. If the roll has a pair or more, one roll is left and Full House is open: keep every die whose face shows two or more times.
5. If three or fewer boxes are open, Small Straight is open and Three of a Kind is filled: keep one die of each face in the longest run.
6. If Three of a Kind is filled, Four of a Kind is filled and the roll has three or more of a kind: keep every die of the most common face among those whose upper box is open (the most common face if none is).
7. If the roll has three or more of a kind: keep every die of the most common face.
8. If the most common face is 5 or more, Three of a Kind is open and the roll has a pair or more: keep every die of the most common face.
9. Otherwise keep every die of the most common face among those whose upper box is open (the most common face if none is).

After the last roll, subtract par from the points in each legal box. Choose the largest adjusted margin.

Par: Aces 4, Twos 6, Threes 9, Fours 11, Fives 14, Sixes 17, Three of a Kind 23, Four of a Kind 15, Full House 15, Small Straight 29, Large Straight 15, Yahtzee 11, Chance 27.
Until the bonus is made, count an upper box's points minus par 2.75 times.

Roll **6 6 6 5 2** with only Sixes and Three of a Kind open. Sixes beats par by 1 (18 − 17). Three of a Kind beats par by 2 (25 − 23). With 45 in the upper section, the multiplier turns that 1 into 2.75. Take Sixes and earn the bonus. With 63 already in the upper section, take Three of a Kind.

The most common face is the face on the most dice, the higher one on a tie.
For equally long runs, keep the higher run. For equal box margins, take the first box in the par list.

Its expected score is 243.18 (exact), with standard deviation 61.78 and median 236. In 20,000 seeded games (seed 1) it averaged 242.61 ± 0.85, which contains the exact value. The keeps lose more than the boxes. Played with the sheet's boxes and optimal keeps, the score would be 252.23. With the sheet's keeps and optimal boxes, it would be 245.56.

## When should four matching dice go back?

Only Chance is open. You roll 1 1 1 1 6 and have two rerolls left. If your Yahtzee box holds zero, keep the six. With one reroll left, a fresh die averages 3.5, so keep 4, 5 and 6. With two rerolls left, a fresh die followed by that rule averages 4.25, so keep 5 and 6. Matching ones have no value of their own in Chance.

If your Yahtzee box holds 50, keep the four ones instead: completing another Yahtzee earns 100 bonus points as well as the Chance score. The same dice and open box demand different keeps because of a previously filled box. `uv run python -m yahtzee.study chance-example` solves both positions and writes [the choices and values](results/chance-example.json). The test checks the choices against the game solver and the no-bonus value against the single-die calculation above.

How much is this rule worth on the cheat sheet? Replace **every** keep on a last turn in Chance with the bonus dead, leaving every other decision alone. The change earns 4.57 points on that turn, but it comes up in only 2.49% of games. The whole-game mean rises from 243.178 to 243.292, a gain of **0.114 points**. The upper bonus and Large Straight still deserve more space on the sheet.

Run `uv run python -m yahtzee.study chance-replay` to [replay both sheets](results/chance-replay.json) from an empty card. Divide the whole-game gain by the last-turn gain to recover the frequency. That division works because the two sheets play identically until the exception, and the gain is the same at every upper subtotal.

## What does optimal play score?

254.5896094820 on average, with standard deviation 59.6117 and median 248. The long right tail comes from Yahtzee bonuses: the score is 400 or more in 3.84% of games. `distribution.csv` lists the chance of every score; [optimal.md](results/optimal.md) has the quantiles, the per-box statistics and the comparison with Verhoeff's and Glenn's numbers.

Verhoeff's page quotes a fraction attributed to Kelly and Liese that is 0.000236 lower. The fraction was supplied in 2017, before their 2022 paper. The publisher exposes its abstract, but the article body has not been checked here. None of the Joker variants tried here reproduces the fraction. Its attribution to the published paper still needs verification.

## What is each rule worth?

The value of a rule is the optimal score with it minus the optimal score without it. Each row is exact; the table with every combination is in [variants.md](results/variants.md).

| Rules | Optimal score | Change |
|---|---:|---:|
| official (upper bonus, Yahtzee bonus, Joker) | 254.5896 | |
| no Joker | 253.9702 | −0.6194 |
| no Yahtzee bonus | 246.0873 | −8.5023 |
| no upper bonus | 237.8425 | −16.7471 |
| none of the three | 229.6385 | −24.9511 |
| forced Joker instead of free choice | 254.5877 | −0.0019 |

Optimal play earns the upper bonus's 35 points in 68.12% of games, 23.84 points on average, but the rule is worth only 16.75: chasing the bonus costs 7.09 points elsewhere.

## What should a player keep after the first roll?

Of the 7,776 ordered first rolls, 7,056 contain a repeated face. On 6,156 of those, keep every die of a most common face, full houses included. On the other 900, keep a straight draw or a single high die. From 1 1 2 3 6, keep the 6. `openings.csv` gives the best keep for each of the 252 first rolls; [openings.md](results/openings.md) has the examples and the closest decision.

## How far behind is greedy play?

37.28 points. Glenn's **greedy** strategy plays each turn for the most points that turn and ignores the upper bonus. With ties going to the first box on the card it scores 217.3074 (exact) and earns the upper bonus in only 2.62% of games. Glenn reports 218.54; with ties broken in his fallback order the value here is 219.05. Detail: [variants.md](results/variants.md).

## How close can a short card get?

Within about 9 points of optimal, and no closer in this search. A **card** is two ordered lists of short rules, for keeps and for boxes, with 13 par values. A card fixes every choice, so its expected score is exact. Five seeded searches grew cards one rule at a time (`learn.py`), and the best 30-rule card was pruned one rule at a time; 220 cards were scored. The frontier is the best found, not proved best. Detail, with Glenn's lists and other published strategies for people: [card-search.md](results/card-search.md).

<img src="frontier.svg" width="760" alt="Expected score against the number of rules on the card. The frontier rises from 194 with no rules to 243.2 with 8 rules and levels off near 245 from 20 rules on, about 9 points below the optimal 254.59. Glenn's 25-rule list sits at 226.">

*Each dot is a card. The blue line follows the best score found at each size.* Going from four rules to eight buys 3.88 points per game (239.30 to 243.18). Going from eight to forty buys about 2.2 more. [Scores by rule count](results/card-search.md).

The [same-length comparison](results/card-search.md#would-a-stronger-bonus-preference-or-earlier-straight-chase-help) tests two edits to the saved eight-rule sheet. Raising its upper-box multiplier to 3.5 loses 2.006 points per game; chasing three-long runs for Large Straight loses 10.249. Both are exact full-game replays, checked by forward and backward calculations. Neither replaces the saved sheet.

## What does common advice cost?

Each piece was taken from a strategy page, forum or rule booklet and made precise. A player follows it wherever it applies and plays optimally elsewhere. Its **cost** is 254.5896 minus that player's exact expected score. [advice.md](results/advice.md) has each source and quote, and how often each piece applies and is obeyed.

| Advice, as tested | Cost |
|---|---:|
| A full house goes in Full House, not Three of a Kind | 0.05 |
| With two pair before the last six turns, do not keep both pairs | 0.09 |
| Four 4s, 5s or 6s go in their upper box | 0.10 |
| Four of a kind goes in its upper box while the bonus is open | 0.11 |
| With a lone pair of 1s or 2s early on, do not keep the pair | 0.22 |
| With three or four of a kind and its upper box open, go for the Yahtzee | 0.33 |
| With three of a kind, keep them, except in the last three turns | 0.40 |
| Chance takes 21 or more, except in the last three turns | 0.44 |
| With a small straight after the first roll, chase the large straight | 0.50 |
| A forced zero goes in the upper section | 1.10 |
| Three or four 1s, 2s or 3s go in their upper box | 1.55 |
| Chance stays open for the first six turns | 2.08 |
| With two pair and Full House open, keep both pairs | 3.82 |
| The Yahtzee box is not scratched before the last turn | 4.69 |
| A roll that fits a lower box goes there, not in the upper section | 9.74 |
| Upper boxes take three or more of their face, or a zero | 9.79 |
| With three of a kind and the bonus not made, stop rolling | 36.18 |

## How often does optimal play beat the cheat sheet?

In 57.03% of games, with 0.62% ties and 42.35% losses. The rules give the game to the higher total. Here two players keep separate score cards and do not react to each other: one plays for the highest mean, the other follows the cheat sheet. The 11.41-point gap in means is small beside the spread of one game. The margin has median 12 points and quartiles −34 and 57, and the sheet wins by 50 points or more in 18.98% of games. All exact, from the two exact score distributions (`versus.py`, [`results/versus.json`](results/versus.json)). In 20,000 seeded games of each (seeds 3 and 4), optimal play won 57.32% (95% interval 56.63% to 58.00%).

What if you play to win outright? You know the other player’s strategy but can’t see their score. Against the sheet, the best such play wins 57.35% of games. Against optimal play for the mean, it wins 50.02%, while optimal play against itself wins 49.66% and ties 0.68%. Counting a tie as half a win, the best play against optimal scores 0.5036. Glenn's CIG 2007 paper reports about 0.503 under an equation that counts only strict wins. That disagrees with the 0.500195 here. His tail table mostly matches inclusive thresholds despite its strict label. [The source comparison](results/optimal.md#does-beating-a-score-include-a-tie) keeps those issues separate. Each local value comes from a solve using the opponent's final-score distribution, on GitHub Actions (branches `compute/yahtzee-target-44788982543` and `compute/yahtzee-target-sheet-44791753155`).

## What if your opponent has finished?

Only Chance is open. You have 230 points, including 50 in Yahtzee. Your dice show **1 1 1 1 6** with one reroll left. Five of a kind adds a 100-point bonus to the sum of the dice. Your opponent has 252. What would you keep?

Now they check their arithmetic. They have **253**. That one point changes the best move if you need to win outright.

| Their score | Keep the six | Keep four ones | Best of all ten keeps |
|---|---:|---:|---|
| 252 | 310/1,296 | 1/6 | Six |
| 253 | 206/1,296 | 1/6 | Four ones |
| 335 | 1/1,296 | 0 | Six |

Keep the six and your four new dice must total at least 17 to beat 252. Exactly 104 of the 1,296 ordered rolls total 17. All 104 wins become ties against 253. Keep the ones and only a fifth one wins against either score. Its chance is 216/1,296, just ten winning rolls ahead of the six at 253.

Give a tie half credit and the six comes back at 253. Its 206 wins and 104 ties are worth 258 wins out of 1,296. Against 335, a fifth one can only tie. Four fresh sixes get you to 360.

[All ten keeps](results/field.json) include standing pat and rerolling everything. Run `uv run python -m yahtzee.field` to count them.

## Does a larger field change the move?

Only Chance is open. You have 230 points, including 50 in Yahtzee, and roll **1 1 1 1 6** with one reroll left. Your opponents play independently for the highest mean. You know their strategy but cannot see their scores. A tie does not count as winning outright.

| Keep | Beat one opponent | Beat three | Beat nine |
|---|---:|---:|---:|
| The six | 51.50% | 13.83% | 0.33% |
| The four ones | 47.57% | 17.86% | 7.97% |

Keeping the six is best against one opponent. Keeping the ones is best against three or nine. The calculation checks every possible keep, including standing pat.

The four ones give a one-in-six chance of another Yahtzee and a final score of 335. Otherwise you finish on 236 to 240. Keeping the six guarantees at least 240. The likely modest score helps against one opponent. Against nine, the chance of 335 matters more. The four ones also give the higher mean, 254.17 against 250.08, so maximizing the mean would make the wrong choice against one opponent here.

If a score of $s$ beats one opponent with probability $q$, it beats $m$ independent opponents playing the same way with probability $q^m$. Average that value over the possible rerolls. Run `uv run python -m yahtzee.field` for [all keeps](results/field.json). The tests also enumerate ordered dice and construct a legal 230-point card.

Perkins uses this change of objective in [*Optimal Risk in Multiagent Blind Tournaments*](https://ala2019.vub.ac.be/papers/ALA2019_paper_19.pdf), §§3 and 8. His Yahtzee variant awards 50 points per extra Yahtzee. This example uses the repository's 100-point bonus and saved opponent distribution.

## What is the best chance of reaching a score?

Some players need T points, to set a record or to pass an opponent who has finished. They can do better than optimal play for the mean. Every target has its own best strategy. `target.py` stores in each state the best chance of scoring each number of points still needed, as Pawlewicz (2010) does, and solves all targets at once. The full game took 48 minutes on four cores of a GitHub Actions runner ([`results/target.json`](results/target.json)).

<img src="chances.svg" width="760" alt="The chance of scoring T or more against T from 100 to 500, for three curves: the best chance for each target, optimal play for the mean, and the cheat sheet. The best chance lies above optimal play everywhere, by up to 7.65 points of chance near 240, and optimal play lies above the cheat sheet.">

*The chance of scoring T or more. The top curve takes a different strategy for each T; the other two are one strategy each. All exact.*

| Target T | Best chance | Optimal play for the mean | Cheat sheet |
|---:|---:|---:|---:|
| 150 | 99.79% | 99.12% | 98.08% |
| 200 | 91.08% | 86.36% | 78.37% |
| 250 | 54.19% | 48.37% | 38.12% |
| 300 | 17.60% | 14.33% | 12.39% |
| 350 | 9.76% | 7.24% | 6.87% |
| 400 | 4.93% | 3.84% | 3.16% |
| 500 | 1.00% | 0.72% | 0.59% |

The gain is largest near 240 points, where the best chance is 7.65 points higher than optimal play's. The program is checked against `brute.py`, told to maximize the chance of a target, on five small games, one of them with three rolls; they agree to 10⁻¹². Each state computes only the targets that the rest of the game can still reach, and a test checks that computing every target changes nothing.

The top curve cannot be the score distribution of one player. For a small example, leave only Chance open, with the Yahtzee box scored zero. Roll five fours with one reroll left. If you need twenty points from Chance, keeping everything succeeds for sure. If you need twenty-one, the best move is to reroll one die: a five or six wins, for a chance of one third. But now the chance of reaching twenty is only one half. Every reroll risks falling below twenty, so no strategy achieves both best chances. The test in `tests/test_yahtzee_target.py` checks every keep and every resulting roll.

For any fixed strategy, summing its chances of reaching each positive integer target gives its mean score. Taking the best chance separately at each target gives an upper bound, not an attainable mean: choosing the strategy after choosing the target is an advantage. The sum is 264.4781 here, against Pawlewicz's 264.449. Since it exceeds the optimal mean of 254.5896, no single strategy can produce this curve. The difference, 0.029, remains unexplained. His slide rounds the optimal mean to 254.589, which does not distinguish truncating this solver's value from rounding the quoted fraction. That decimal supplies no evidence for a common cause. Comparing the rules or an intermediate state from his program would discriminate between the explanations.

## Data

| Source | What | License | Committed |
|---|---|---|---|
| Strategy pages, forums and rule booklets ([advice.md](results/advice.md) links each) | 17 pieces of advice | unknown | only short quotes, each under 15 words, with links |
| Glenn (2007) | his rule lists for keeps and boxes | publisher's copyright | paraphrased in `glenn.py` |
| [Hasbro rules](https://www.hasbro.com/common/instruct/40958.pdf) | the rules | publisher's copyright | no |

Every other file here is computed by the code in this folder.

## Sources

- T. Verhoeff, optimal solitaire Yahtzee: [trivia page](https://www-set.win.tue.nl/~wstomv/misc/yahtzee/trivia.html), [rules page](https://www-set.win.tue.nl/~wstomv/misc/yahtzee/rules.html), [slides](http://www.yahtzee.org.uk/optimal_yahtzee_TV.pdf) and [Proficiency Test](https://www-set.win.tue.nl/~wstomv/misc/yahtzee/instr-pt.html). Every value compared here agrees, except the share of games with no Yahtzee rolled (63.24% against 63.27%; he may count five of a kind after any roll).
- J. Glenn, [technical report](https://www.cs.loyola.edu/~jglenn/research/optimal_yahtzee.pdf) (2006) and [CIG 2007](https://doi.org/10.1109/CIG.2007.368089): the optimal value agrees. His count of impossible upper states matches the count below 63. [Another 42 sets of boxes cannot reach 63](results/method.md). His greedy value and his rule lists’ score still differ.
- K. Kelly and J. Liese, ["Let's Get Rolling! Exact Optimal Solitaire Yahtzee"](https://doi.org/10.1080/0025570X.2022.2055334), *Mathematics Magazine* 95, 2022, as quoted by Verhoeff; not read.
- P. Woodward, "Yahtzee: The Solution", *Chance* 16(1), 2003, also solved the solitaire game; not read.
- Pawlewicz, ["Nearly Optimal Computer Play in Multi-player Yahtzee"](https://doi.org/10.1007/978-3-642-17928-0_23), *Computers and Games* 2010, treats the game for several players, where the aim is to win. His [slides](https://mimuw.edu.pl/~pan/papers/yahtzee-cg2010.pdf) estimate 12.7 trillion stored values for an optimal two-player strategy, and report that a nearly optimal player wins about 4 more games in 100 than the best human players of an online site.
- Student reports at KTH give 221.68 ([Felldin and Sood 2012](https://www.csc.kth.se/utbildning/kth/kurser/DD143X/dkand12/Group5Mikael/report/MarkusFelldin_VinitSood.pdf)) and 211.04 ([Dahlbom Norgren and Svensson 2013](https://www.csc.kth.se/utbildning/kth/kurser/DD143X/dkand13/Group1Vahid/report/Optimal_Yahtzee_Nils_DN_&_Philip_S.pdf)) for heuristic programs without the Yahtzee bonus; not rescored here.

## Open questions

- Why Glenn's rule lists score 7.9 points more here than he reports. His tables leave open what a keep rule such as "Small straight" keeps, and whether a "tripleton" may be four of a kind.
- Whether the fraction quoted by Verhoeff matches Kelly and Liese's published result and rules. The rounding bound excludes ordinary binary64 rounding in this solver as the cause of the gap.
- Why Glenn reports about 0.503 for the best chance of a strict win against optimal solitaire play, against 0.500195 here. His threshold table mostly agrees after including ties, but that does not settle the best-response comparison.
- Whether a card can get closer than 9 points. The split of the sheet's loss suggests where to look: keeps that depend on more than the most common face, the longest run and the pairs.

## Usage

```bash
uv run python -m yahtzee.solver            # the optimal value; about a minute
uv run python -m yahtzee.study optimal     # checks, distribution, per box; about 6 minutes
uv run python -m yahtzee.study rules       # the table of rule values; about 6 minutes
uv run python -m yahtzee.study openings    # writes openings.csv
uv run python -m yahtzee.study greedy      # greedy play under three tie rules; about 5 minutes
uv run python -m yahtzee.study simulate    # 20,000 seeded games of each strategy; about 3 minutes
uv run python -m yahtzee.glenn             # Glenn's rule lists, exactly; half a minute
uv run python -m yahtzee.cards             # frontier, cheat sheet, figures; about 15 minutes
uv run python -m yahtzee.advice all        # every piece of advice; about 40 minutes
uv run python -m yahtzee.learn learn --start base --seed 1 --out yahtzee/results   # hours; run on GitHub Actions
uv run python -m yahtzee.versus            # head to head with the cheat sheet; about 10 minutes
uv run python -m yahtzee.target reach --workers 4 --out DIR   # best chance of each target; 48 min on Actions
uv run python -m yahtzee.target report --runs DIR             # results/target.json and chances.svg
```

## Files

| File | Contents |
|---|---|
| `rules.py`, `solver.py` | The scoring rules and variants; the dynamic program, with greedy play as a variant |
| `policy.py`, `simulate.py` | The states a strategy reaches, its exact distribution and per-box statistics; seeded games |
| `brute.py` | The brute-force check on small games |
| `study.py` | Every number of the optimal-play notes; writes `openings.csv` and `distribution.csv` |
| `human.py`, `learn.py`, `cards.py` | Strategy cards and their exact scores; the search; `results/cards.json` and both figures |
| `glenn.py`, `advice.py` | Glenn's rule lists; the advice, written to `results/advice.json` |
| `versus.py`, `target.py` | Head to head with the cheat sheet; the best chance of each target and the best play against a known opponent, written to `results/versus.json`, `results/target.json` and `chances.svg` |
| `results/` | Every card the searches recorded, and notes with the detail behind each section ([index](results/README.md)) |
