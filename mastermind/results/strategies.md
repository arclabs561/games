# Mastermind strategies in detail

The [Mastermind page](../README.md) has the rules and the main result. This page compares strategies, says how the best ones were found and how each number was checked.

## Results

| Result | Value | How it is known |
|---|---|---|
| Least total over all 1,296 codes | 5,625 (average 4.340) | exact, by exhaustive search (`optimal.py`); agrees with Koyama and Lai (1993) |
| Least total with at most five guesses for every code | 5,626 (average 4.341) | same |
| Every code within four guesses | impossible | same search |
| Best of five published heuristics (most parts) | 5,668 (average 4.373) | exact, every code played; matches Kooi (2005), Table 7 |

- **Ties.** The totals of the heuristic strategies depend on how ties are broken. Like Knuth, each strategy prefers a guess that could be the secret, then the lowest-numbered code, and guesses the first candidate when two or fewer remain.

## How good are the published heuristics?

Each strategy below is played against every code, so the numbers are exact:

| Strategy | Total guesses | Average | Worst case |
|---|---:|---:|---:|
| most parts | 5,668 | 4.373 | 6 |
| expected size | 5,696 | 4.395 | 6 |
| entropy | 5,722 | 4.415 | 6 |
| minimax | 5,801 | 4.476 | 5 |
| first consistent | 7,471 | 5.765 | 9 |

The totals match Table 7 of B. Kooi, "Yet another Mastermind strategy", *ICGA Journal* 28(1), 2005. Among these five, most parts has the lowest average and minimax is the only one that never needs a sixth guess, so those two are the Pareto frontier of average and worst case within the table.

![Grouped bars of how many codes four strategies solve in 1 to 6 guesses. Most parts solves 635 codes in four guesses and needs six for 7; minimax solves 533 in four and none needs six. The best tree solves 663 in four and needs six for 2; the best tree within five guesses solves 660 in four and none needs six.](../figures/guesses.svg)

*Two heuristics and the two optimal trees, over all 1,296 codes. Minimax gives up 102 codes solved in four guesses to avoid the 7 codes that need six. The tree that never needs a sixth guess gives up only 3 codes in four, for one guess more in all.*

## What is the best strategy?

The best totals are 5,625 guesses with any worst case and 5,626 with at most five guesses for every code. K. Koyama and T. W. Lai, "An optimal Mastermind strategy", *J. Recreational Mathematics* 25 (1993), found both by exhaustive search. The second uses fewer guesses on average than every row above. Its worst case ties minimax at five guesses and improves on the other rows. `optimal.py` repeats that search and gets the same two numbers:

| Best strategy | Total guesses | Average | Worst case | Codes solved in 1, 2, 3, 4, 5, 6 guesses |
|---|---:|---:|---:|---|
| any worst case | 5,625 | 4.340 | 6 | 1, 8, 83, 663, 539, 2 |
| at most five guesses | 5,626 | 4.341 | 5 | 1, 8, 83, 660, 544 |

These are exact. Both trees are committed in [`results/optimal.json`](optimal.json), written by `optimal.py --out` on a GitHub runner in 7 minutes (CPU time 185 s for the bound and 200 s for the two trees). CI reads them back and plays each against every code with `score` alone, so the totals and distributions above are checked on every run without the search. The search also shows that no strategy solves every code within four guesses. The totals are the optimal values; the distributions belong to the particular optimal trees the program reads back, and other optimal trees can spread the guesses differently. Both trees open with 1123 (a color twice, then two others), as Koyama and Lai's does.

The search tries every code as a guess, including codes ruled out by the replies so far. Permuting colors and permuting positions keep every reply, so it stores each set of candidates once under its least image, and tries one guess from each class that those maps fix. It skips a guess when a lower bound on its cost already reaches the best found, and it remembers each set's cost. It takes about ten minutes here.

## Who pays the extra guess?

The totals differ by one guess, but 27 secrets take different numbers of guesses in the two stored trees. The five-guess guarantee saves two guesses for one secret and one for twelve. It costs one extra guess for thirteen secrets and two for one. The other 1,269 secrets take the same number of guesses.

Secret 5343 takes six guesses in the best-average tree and four in the five-guess tree. Give every other code weight 1. At weight 1½ for 5343 the two trees tie, because half of its two-guess saving pays the entire one-guess cost. Double its weight and the totals become 5,631 and 5,630 over 1,297 units of probability. The five-guess tree now has the better average. A third tree might beat both under this new distribution.

## How the results are checked

- **The search.** The tests compare `optimal.py` with the plain recursion (every guess, every set, no bounds or symmetry) on six smaller games, from 2 colors and 2 pegs to 3 colors and 3 pegs, with and without depth limits.
- **The trees.** The trees read back from the search are committed in `results/optimal.json`. A test plays each against every code with `score` alone and gets 5,625 and 5,626, the totals the search reports. That checks that 5,625 and 5,626 can be reached; that nothing lower can rests on the search, and on its agreement with Koyama and Lai.
- **The heuristics.** The tests check every total against Kooi's Table 7.

CI runs the tests. The ten-minute search does not run in CI. The smaller cases do, and so does the replay of the committed optimal trees.

## What changes with more pegs?

With as many colors as positions, adapting each guess to earlier replies saves a factor of order log n. [Doerr and colleagues](https://doi.org/10.1145/2987372) show that fixing the guesses in advance takes order n log n queries. [Martinsson](https://arxiv.org/abs/2203.09496) gives a deterministic adaptive strategy using order n queries even if the only reply is how many colors are in the right places. Those bounds leave the one-guess difference on a four-peg board invisible.
