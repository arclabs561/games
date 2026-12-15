# Tenzi

<!-- shared:summary -->

You keep four sixes. On the next roll, five of the other dice come up twos. Switch to twos. In ten-die Tenzi, switching whenever a bigger group turns up takes 15.29 rolls on average, the best possible mean. Sticking with the first face takes 15.35. For any number of fair dice with the same number of faces, keeping the largest group gives the best chance of finishing by every deadline under the one-face rule.

<!-- /shared -->

![Two rows of ten dice. In the first roll four dice show a one and are shaded; in the second row those four stay and a fifth one has come up among the six dice rolled again.](figures/rolls.svg)

*The first two turns of a seeded game. Shaded dice show the kept face and stay put; the rest are rolled again.*

The analysis is written up in [`tenzi.pdf`](tenzi.pdf), with a narrow edition for phones in [`tenzi-phone.pdf`](tenzi-phone.pdf). Its section "A formula good to ten decimals" explains why H₁₀ / ln(6/5) + 1/2 is so close to the mean with the face named first, and compares the distribution with the MathFest slides of Bacinski and Pennings. "The race" has the race of 2 to 30 players against the slides, "The best strategy" the decision process, and "Is switching also best in a race?" the proofs for every deadline.

## Does switching save time?

The roll count assumes that inspecting and moving dice take no extra time. Let F be the fixed-face mean and S the switching mean in `results.json`. If a roll takes t seconds either way and switching adds a total of h seconds per game, switching is faster on average only when h < (F − S)t. If instead every roll takes a factor 1 + d longer while watching for switches, the condition is d < F/S − 1. The stored means give F − S ≈ 0.054 rolls and F/S − 1 ≈ 0.00354: about 0.35% extra time per roll cancels the gain. These compare mean completion times, not the chance of winning a race.

Time both strategies for the same player, alternate their order, and record scanning and moving separately. Until that comparison is measured, the smaller roll count supports a conditional time saving. The [manufacturer's rules](https://ilovetenzi.com/rules/) start everyone together only on the first roll; the lockstep race below is a different timing model.

## Can a tiny speed gain win extra games?

<!-- shared:speed -->

Give both players the named-face strategy and perfectly constant roll times. At equal speeds they tie whenever they need the same number of rolls. Awarding half a win for a tie gives each player 50%. Become arbitrarily slightly faster and every such tie becomes your win. The limiting chance is 52.3951%. The full jump from just slower to just faster is the tie probability, 0.0479014. This is the jump described in the [MathFest slides](http://sigmaa.maa.org/mcst/documents/TenziforMathfest.pdf).

More generally, at a reduced speed ratio a/b, ties occur when the two roll counts are ak and bk. Their total probability gives the jump. `speed.py` uses exact rational comparisons and bounds the discarded tail. In this model 0.1% and 1% extra speed give the same winning chance to four decimals. That apparent bargain depends on the clock. Give players independent continuous timing variation, however small, and the jump disappears. Actual timing measurements are needed to turn the roll analysis into speed advice.

<!-- /shared -->

## Rules as modeled

<!-- shared:rules -->

- Each player rolls ten dice, keeps the dice that show one face, and rerolls the rest until all ten match. A **turn** is one roll, and every turn count includes the first roll.
- **Fixed face:** keep the face that is most common after the first roll, and never change it. If two faces tie, either will do.
- **Switching:** switch faces whenever the rerolled dice show more of another face than are kept.
- **Face named first:** name the face before the first roll, as some players do.
- **A race:** players roll together and play independently, and the game ends on the first turn on which someone finishes. Two or more players tie on that turn unless exactly one finishes.

<!-- /shared -->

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

Suppose you may keep several faces. Ten dice show **1, 1, 2, 2, 3, 4, 5, 6, 7, 8**. Keep the ones and you could finish on the next roll. Keep both pairs and you give up that chance, but either pair could grow into a large group. The usual one-face rule forbids the second choice.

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

- Each exact mean lies inside the 95% interval of a seeded simulation of 100,000 games, and the race of four players inside that of 20,000 simulated races<!--raw-typst  (@tab-checks)-->. Each simulation draws its games from its own generator, with seeds 1 to 5 in `tenzi.SEEDS`, so the simulations share no random numbers and are independent checks.
- The decision process agrees with value iteration over every ordered roll and every subset of dice to keep, on small games up to four dice on three faces. The deadline programs agree with brute force on small games. For ten six-sided dice they check both rules through turn 163. A separate check in `optimal.py` covers all deadlines by testing 90 possible keeps against 10 functions of the largest group.
- `maximum.py` checks the harmonic-number formula and its Fourier remainder in 60-digit arithmetic.
- For ten eight-sided dice, `optimal.py` checks the last roll and 960 inequalities after one further roll. `mixed.py` finds the first reversals for nine and ten sides. Tests build all of these transition rows independently by rolling fresh dice one at a time, compare the reversals with the full optimizer, and reject a deliberately false transition.
- `speed.py` compares finish times at rational speed ratios with exact fractions. Tests independently enumerate pairs of finish times, check reversal of the players, and verify that the jump at a rational ratio equals its tie mass. Published sums stop at 200 rolls and retain a bound on the omitted outcomes.
- Bacinski and Pennings report the same distribution with the first roll left out<!--raw-typst  (@sec-named)-->.
- `report.py` writes every number quoted in the README and the paper to `results.json`. The tests recompute its exact parts and its simulations, and check that the README's shared sections are what `tools/sync_docs.py` writes from `docs/` and `results.json`, and that the committed figures are what `figures.py` draws. CI runs them.

<!-- /shared -->

## Sources

- S. Bacinski and T. Pennings, [How to win at Tenzi](http://sigmaa.maa.org/mcst/documents/TenziforMathfest.pdf), MathFest slides: the face named first, the race, and the tables compared in the write-up.
- B. Eisenberg, [On the expectation of the maximum of IID geometric random variables](https://doi.org/10.1016/j.spl.2007.05.011), *Statistics and Probability Letters* (2008): the Fourier analysis of the remainder, and the periodic term of Szpankowski and Rego.

## Open questions

<!-- shared:open -->

- **Timing.** How variable are actual roll times, and does inspecting a possible switch change their distribution? The constant-clock model explains the slides' speed discontinuity, but its jump disappears when completion times have independent continuous noise. The roll counts alone cannot estimate the benefit of moving faster in seconds.
- **Players who react.** What is the best strategy in a race against players who watch our dice and react to them? The race proof assumes that the other players make their choices independently of our dice.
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
- `tenzi.typ` is the write-up; `tenzi.pdf` and `tenzi-phone.pdf`, a narrow page for reading on a phone, are built from it. The HTML page that `--all` also writes is not committed.
