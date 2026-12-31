# Tenzi

<!-- shared:summary -->

Roll ten dice until they all match. You keep four sixes, then roll **2 2 2 2 2 3** with the other six dice. If switching is allowed and takes no extra time, keep the five twos. Switching whenever a bigger group turns up takes 15.29 rolls on average, the best possible mean. Sticking with the first face takes 15.35. For any number of fair dice with the same number of faces, keeping the largest group gives the best chance of finishing by every deadline under the one-face rule.

<!-- /shared -->

![Two rows of ten dice. In the first roll four dice show a one and are shaded; in the second row those four stay and a fifth one has come up among the six dice rolled again.](figures/rolls.svg)

*The first two turns of a seeded game. Shaded dice show the kept face and stay put; the rest are rolled again.*

[Paper](https://github.com/arclabs561/games/releases/latest/download/tenzi.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/tenzi-phone.pdf)

## Does switching save time?

Suppose each roll takes one second. You collect matches as usual. Looking through the remaining dice for a bigger group costs an extra tenth of a second, even when you find nothing. Picking the first face is free. Should you ever look?

**Look when you have two or three matches. Stop looking at four.** Of the eight rules that decide by match count alone, this one has the shortest mean time on that clock.

| Look after collecting | Checks per game | Seconds per game |
|---|---:|---:|
| No checks | 0 | 15.348 |
| Two or three matches | 0.246 | 15.324 |
| Two, three or four | 0.875 | 15.382 |

Why stop at four? The six dice left over have missed your number. Each can show any of five other faces. To beat four, you need five alike or all six alike. Only 125 of the 15,625 equally likely rolls work. Once you have five matches, the rest can at best tie.

How much time could you afford to spend looking? With one-second rolls, the limit is **849 milliseconds** at two matches, **154** at three and only **7.66** at four. The [paper](https://github.com/arclabs561/games/releases/latest/download/tenzi-phone.pdf) shows why the value of a single look gives the cutoff even if you can look again. [`speed.py`](speed.py) counts rolls and checks separately.

Nobody timed players. If checking slows **every roll** by the same fraction, a slowdown of just 0.35% wipes out the saving from always switching.

## Does the fastest rule win the most races?

Suppose you both need twelve rolls. You check once. Your opponent never checks. On a one-second clock you finish in 12.1 seconds and lose a race that would have been a tie.

Now give each roll an independent coin flip. Heads takes 0.9 seconds, tails 1.1. A roll still averages one second. Each check still costs 0.1 seconds. Both players pick a largest group on the first roll. Your opponent sticks to it. Give each player half a win for a tie.

| Check at | One second per roll | Coin flip per roll |
|---|---:|---:|
| Never | 50.000% | 50.000% |
| Two matches | **50.027%** | 50.057% |
| Two or three | 49.778% | **50.114%** |

Checking at two or three gives the best mean time on both clocks. It scores below 50% on the first and highest among these eight rules on the second. If you both roll twelve times but you get one more fast roll, you finish 0.2 seconds ahead before paying for the check. You still win by 0.1. [All eight rules](results.json) were checked through 110 rolls per player. Fewer than four races in a hundred million fall outside that count.

**More outright wins can still leave you behind.** On the one-second clock, checking at two or three wins more often than never checking. It also loses more often. Both players finish together less often.

| Check at | Win | Tie | Lose |
|---|---:|---:|---:|
| Never | 47.56% | 4.89% | 47.56% |
| Two or three | 47.79% | 3.98% | 48.23% |

The earlier table credits half a win for a tie. Here the extra losses outweigh the extra wins. Maximizing outright wins would be a different objective.

The [manufacturer](https://ilovetenzi.com/rules/) says to choose a number after the first roll and keep collecting it. The rules leave switching unspecified. Only the first roll is simultaneous. Neither clock models measured playing times.

## Can a tiny speed gain win extra games?

<!-- shared:speed -->

Give both players the named-face strategy and perfectly constant roll times. At equal speeds they tie whenever they need the same number of rolls. Awarding half a win for a tie gives each player 50%. Become arbitrarily slightly faster and every such tie becomes your win. The limiting chance is 52.3951%. The full jump from just slower to just faster is the tie probability, 0.0479014. This is the jump described in the [MathFest slides](http://sigmaa.maa.org/mcst/documents/TenziforMathfest.pdf).

More generally, at a reduced speed ratio a/b, ties occur when the two roll counts are ak and bk. Their total probability gives the jump. `speed.py` uses exact rational comparisons and bounds the discarded tail. In this model 0.1% and 1% extra speed give the same winning chance to four decimals. That apparent bargain depends on the clock. Give players independent continuous timing variation, however small, and the jump disappears. Actual timing measurements are needed to turn the roll analysis into speed advice.

<!-- /shared -->

## Rules as modeled

<!-- shared:rules -->

Roll ten dice. Choose a largest group of matching dice, breaking ties as you like. Keep that group and reroll the rest. Count each roll as a **turn**, including the first.

- **Fixed face.** Keep collecting that face until all ten dice match.
- **Switching.** Count new matches together with the dice you kept. Change faces if a larger group appears.

<!-- /shared -->

In the **face named first** variant, choose the number before rolling. In a **race** on a common clock, players roll independently. If several finish on the same turn, they tie.

## Results

All results are exact unless marked.

<!-- shared:results -->

| Result | Value | How it is known |
|---|---|---|
| Mean turns, fixed face | 15.35 (median 14, most likely 12) | Markov chain on the number of matched dice<!--raw-typst  (@fig-turns)--> |
| Mean turns, switching | 15.29 (15.2944) | the same<!--raw-typst  (@sec-switch)--> |
| Best mean over all strategies | 15.29, switching's own | policy iteration with exact fractions, over every choice of dice to keep<!--raw-typst  (@sec-best)--> |
| Largest chance of being done by turn t | switching’s, for every t | proof for one face, exact inequalities for any keep with ten six-sided dice<!--raw-typst  (@sec-deadline)--> |
| Mean turns, face named first | 16.56 (16.5648), standard deviation 6.83 | Markov chain, and in closed form<!--raw-typst  (@sec-named)--> |
| The same mean, from a formula | H₁₀ / ln(6/5) + 1/2, within 4.18·10<sup>−10</sup> | proved, with a Fourier series for the difference; checked in 60-digit arithmetic<!--raw-typst  (@sec-harmonic)--> |
| Games longer than 30 turns, fixed face | 3.3% | Markov chain |
| Mean winning turn in a race of four, face named first | 10.54 | exact, from the chain's distribution; sums stop at 200 turns<!--raw-typst  (@tab-race)--> |
| The means above | inside the 95% intervals of 100,000 simulated games each | simulated, seeds 1 to 5<!--raw-typst  (@tab-checks)--> |

<!-- /shared -->

![The chance that a game ends on each turn from 1 to 50, for three rules. Fixed face and switching nearly coincide and peak at turn 12 at about 0.072; naming the face first peaks later and lower.](figures/turns.svg)

*The exact distribution of the number of turns. Switching (dashed) and the fixed face differ by less than 0.001 on every turn; naming the face first moves the curve about a turn later.*

## When two faces help

<!-- shared:mixed -->

Suppose you may keep several faces. Ten dice show **1, 1, 2, 2, 3, 4, 5, 6, 7, 8**. Keep the ones and you could finish on the next roll. Keep both pairs and you give up that chance, but either pair could grow into a large group. The one-face model forbids the second choice.

With ten ten-sided dice, the better choice depends on how many rerolls remain. After the next throw, keep a largest group each time.

| Rerolls left | Keep one pair | Keep both pairs |
|---|---:|---:|
| 9 | 2.265844% | 2.260948% |
| 10 | 3.661354% | 3.662416% |

These are the chances of finishing before the rolls run out. Switching is optimal from every roll with one through nine rerolls left. With ten left, keeping both pairs wins by about 0.00106 percentage points. Ten nine-sided dice give the same reversal at 15 rerolls. Thus switching is not always best when mixed keeps are allowed.

**Eight-sided dice behave differently.** On the same displayed roll, keeping both pairs raises the mean size of the next largest group from 3.284 to 3.288. The gains come from small groups at the expense of big ones.

| On the next roll | Keep one pair | Keep both pairs |
|---|---:|---:|
| At least three alike | 86.02% | 88.74% |
| At least five alike | 7.59% | 5.92% |

With ten eight-sided dice, switching still gives the best chance of finishing by **every deadline**, even with mixed keeps allowed. The proof checks payoffs after one further roll. Its 960 exact inequalities cover 96 possible keeps and ten functions of the largest group<!--raw-typst  (@sec-eight)-->.

<!-- /shared -->

## How the results are checked

<!-- shared:checks -->

- The 95% simulation intervals cover the exact means (100,000 games per strategy) and the four-player result (20,000 races)<!--raw-typst  (@tab-checks)-->. The simulations use separate generators with seeds 1 to 5 in `tenzi.SEEDS`.
- For up to four dice and three faces, tests compare every keep with value iteration and every deadline studied with brute force. For ten six-sided dice, both rules are checked through turn 163. The proof for all deadlines in `optimal.py` tests 90 keeps against 10 functions of the largest group.
- The distributions sum to 1 within 10⁻¹². With 60-digit arithmetic, `maximum.py` checks the Fourier formula to 30 digits for 10, 20 and 50 dice.
- For ten eight-sided dice, `optimal.py` checks the last roll and 960 inequalities one roll earlier. For nine and ten sides, tests reproduce the first reversals with the full optimizer. They build transition rows one die at a time and reject a false transition.
- For paid checks, tests compare all eight rules at each cutoff. For speed ratios, tests swap the players and compare the jump with the chance of a tie. Both sums bound the missing tail, after 110 and 200 rolls respectively.
- Bacinski and Pennings report the same distribution with the first roll left out<!--raw-typst  (@sec-named)-->.

<!-- /shared -->

## Sources

- S. Bacinski and T. Pennings, [How to win at Tenzi](http://sigmaa.maa.org/mcst/documents/TenziforMathfest.pdf), MathFest slides: the face named first, the race, and the tables compared in the write-up.
- B. Eisenberg, [On the expectation of the maximum of IID geometric random variables](https://doi.org/10.1016/j.spl.2007.05.011), *Statistics and Probability Letters* (2008): the Fourier analysis of the remainder, and the periodic term of Szpankowski and Rego.

## Open questions

<!-- shared:open -->

- **Timing.** How long does checking for a switch take? With measured roll times, which checks save time and how often do they win the race?
- **Players who react.** The race proof assumes opponents ignore our dice. Can watching and reacting to each other change the best strategy?
- **Where mixed keeps help.** Two pairs beat one at 10 rerolls with ten ten-sided dice, and at 15 with ten nine-sided dice. For ten eight-sided dice, switching remains best at every deadline. Which combinations of dice and faces allow a strict improvement, and what is the first deadline for each?

<!-- /shared -->

## Usage

```bash
uv run python -m tenzi.report    # writes results.json, every number quoted here (about 20 seconds)
uv run tools/sync_docs.py tenzi   # fills this README's shared sections from docs/ and results.json
uv run python -m tenzi.tenzi
uv run python -m tenzi.optimal
uv run python -m tenzi.mixed     # eight-sided proof and nine- and ten-sided reversals
uv run python -m tenzi.maximum
uv run --group tenzi python -m tenzi.tenzi --plot   # also a histogram with a fitted gamma density
uv run tools/typst_vendor.py tenzi/tenzi.typ --all   # the PDF, the phone PDF and the HTML page
uv run python -m tenzi.figures   # the figures in figures/
```

## Files

- `tenzi.py` computes the distributions and the race, runs the simulations, and writes `turns.csv` for the figure in `tenzi.pdf`.
- `optimal.py` checks the inequalities for all deadlines. It also solves the decision process and the deadline programs and checks both against brute force on small games.
- `mixed.py` checks the eight-sided proof and the first deadline at which two pairs beat one with nine or ten sides. It prints exact fractions as well as decimals.
- `maximum.py` checks the harmonic-number formula and its Fourier remainder.
- `monte_carlo.py` simulates a million games while keeping the shortest and longest ones, and keeps a uniform sample without storing every game.
- `report.py` writes `results.json`, every number that the README and `tenzi.typ` quote.
- `docs/`: the sections that the README and the write-up share, with placeholders for the numbers in `results.json`.
- `figures.py` draws the figures in `figures/`; a test checks they are current.
- `tenzi.typ` is the write-up; `tenzi.pdf` and `tenzi-phone.pdf`, a narrow page for reading on a phone, are built from it. Neither they nor the HTML page that `--all` writes are committed.
