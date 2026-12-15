# How the solver works, and its checks

The state space, the dynamic program, the exact distribution, and every check. The [Yahtzee README](../README.md) keeps the short answers. "Exact" means computed by the dynamic program in double precision.

## How it works

The state between turns is Glenn's triple: the set of filled boxes, the upper total capped at 63, and whether the Yahtzee box holds 50. A higher total earns no more, so 63 stands for 63 or more. There are 2¹³ · 64 · 2 = 1,048,576 triples, and 536,448 of them can occur. A total can be impossible for the filled upper boxes; for example, a total of 1 cannot come from the Twos box alone. And the Yahtzee box cannot hold 50 while it is open.

Glenn reports 1,260 impossible pairs out of 4,096 in §4.3. Exactly 1,260 pairs are impossible **below** 63. At 63 there are 42 more, for 1,302 in all. For example, even five each of Aces, Fives and Sixes give only 60. Add the face values of the filled boxes and multiply by five. This maximum must be at least 63 to reach the cap, and rolling five matches per box attains it. The 42 sets with a sum at most 12 account for the entire numerical gap. The report does not say how Glenn counted the cap.

The test lists all seven choices per upper box (open or zero through five matches) and compares the resulting pairs with `upper_totals`. That leaves 4,096 − 1,260 − 42 = 2,794 reachable pairs. Multiply by 64 choices of which other lower boxes are filled and three states of the Yahtzee box (open, zero or 50) to get 536,448, Verhoeff's count.

Within a turn, a roll is a sorted multiset of dice (252 of them) and a keep is a multiset of zero to five dice (462). `solver.py` solves each turn backwards:

1. For each final roll, it takes the best open box: its points plus the value of the state it leads to.
2. For each keep, it averages over the rerolls, as a product with the 462 × 252 matrix of reroll chances.
3. For each roll, it takes the best keep inside it. That maximum is built up one die at a time, from the keeps of four dice down to the empty keep.

It does this for 2,048 states at once with numpy, layer by layer from full score cards down to the empty one. It takes about 50 seconds on one core.

`policy.py` then follows the optimal choices forward from the empty card. It records, for each of the 284,312 states that optimal play reaches, every way the turn can end: the next state, the points and the chance. Summing over those edges backwards gives the exact distribution of the final score. Each state's distribution is a mixture of the next states' distributions, shifted by the points earned. The per-box statistics are sums of each state's chance of being reached times what its turn earns.

## Checks

- `brute.py` solves small games by plain recursion, with exact fractions. Its dice are ordered, a keep is any subset of their positions, and the state is the whole score card. It shares nothing with the solver except the scoring rules. The tests compare the two on seven games with two to five dice, two to four faces and three to five boxes, each with an upper bonus at a lower threshold. Three of those games differ only in their Joker reading and have three different values. The values from the two methods differ by less than 10⁻¹³.
- One-box games have closed forms. Chance alone is worth 70/3, and its distribution is that of five independent dice. Yahtzee alone matches an independent chain over the largest group kept. With only Aces open and an upper total of 62, the value is 5 · 91/216 + 35 · (1 − (5/6)¹⁵).
- Three numbers differ by less than 10⁻¹³: the solver's value, the mean of the computed distribution and the sum of the per-box means. Seeded simulations of small games match their exact distributions.
- The tests check the published values above against the full solve, and check `openings.csv` and `distribution.csv` against it.

- A strategy card is scored by two programs that share only the card: the solver told to follow it (`solver.solve(rule=card)`), and the card's own forward and backward passes in `human.py`. They agree to 10⁻⁹ on every state the tests compare. Seeded games played by the card and scored by `rules.py` agree with the exact means: the cheat sheet, Glenn's lists and a test card that uses most of the rule vocabulary. The card's moves are worked out once per combination of open boxes, 50 in the Yahtzee box and bonus pace; a test checks that this gives the same moves as working them out state by state.
- The tests recompute the committed scores of the cheat sheet, Glenn's lists, the shortest cards on the frontier and one piece of advice, and check that the README holds the cheat sheet as `cards.py` writes it.

## Can rounding explain the disagreement?

The gap from the fraction quoted by Verhoeff is about 0.000236 points.
Ordinary rounding in this solver cannot account for it. An exact-rational
rerun would still check decisions and arithmetic, but promising that it would
settle this discrepancy overlooks the stability of the recurrence.

Let u = 2⁻⁵³ and γₖ = ku/(1 − ku). For a dot product, the standard
[rounding bound](https://www.tuhh.de/ti3/paper/rump/JeaRu13.pdf) applies to
any order of summation, assuming round-to-nearest arithmetic with no overflow
or underflow. Here all probabilities and continuation values are nonnegative.

Each average has at most 252 terms. Each probability is an exact rational
converted once to binary64. Along any term's path, allow that conversion,
one multiplication and at most 251 additions. Budgeting 512 rounding factors
per average is therefore conservative. Reward additions fit that budget too.
A turn contains three averages and one reward addition. Thirteen turns give
52 such stages.

A maximum does not magnify the largest input error. Even when a rounded
comparison chooses a different move, its computed value remains between the
same lower and upper error bounds on the true maximum. Rewards are nonnegative
integers, so adding one preserves the relative bounds. Induction therefore
bounds the root's absolute error by 2048 γ₂₆₆₂₄, less than 6.1 × 10⁻⁹ points.
The scale 2048 exceeds even 150 points on every turn plus the 35-point bonus.
The bound counts the stages on one game's path, rather than multiplying by
the number of stored states. A shared continuation does not add its errors
together when the alternatives are averaged.

The smallest positive path probability is at least 6⁻¹⁹⁵, since thirteen
turns permit at most 195 individual dice rolls. Both the positive values and
the score bound fit comfortably within normal binary64 range. This argument
assumes the stated arithmetic model and a correct implementation of the
recurrence. It does not certify the rules, indexing or external source.

Run `python -m yahtzee.roundoff` to evaluate the bound using exact fractions.
`tests/test_yahtzee_roundoff.py` independently enumerates every ordered reroll
for every keep and checks the production transition matrix against its exact
probabilities. It also checks that the bound, plus rounding of the printed
decimal, cannot reach the quoted fraction. The unresolved work is to compare
the source result and rules, or locate an implementation discrepancy.
