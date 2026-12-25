# Chess: what a rating says, and what a player at a rating plays

You and your opponent are both rated 1500. Winning a blitz game moves your rating to 1530. Has it lost its question mark? The rating change alone cannot tell you. With an established opponent, that change can imply enough confidence to remove the mark. With a less certain opponent, it can leave you above the cutoff. The [same-result comparison](#how-many-games-until-a-rating-settles) works through both cases.

[Paper](https://github.com/arclabs561/games/releases/latest/download/chess_ratings.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/chess_ratings-phone.pdf)

Under the study's fixed opponent assumptions, a new rating loses its question mark after ten games. Getting close to the player's fixed strength takes longer. Simulating 20,000 players at each of four strengths takes 35 to 48 games to put nine in ten within 100 points. Among 960 newcomers with long enough records and an inferred cutoff crossing, the median crossing was at game 11. That estimate assumes opponent rating deviation 60. The records do not directly report the deviation.

A second study asks how much a player's moves reveal. Maia-3 estimates rating from one game with mean absolute error 199 points, against 451 for guessing the sample mean. Its intervals are too narrow. A calibration raises coverage from 89% to 97% on a separate sample, while widening the median interval from about 730 to 1,030 points and increasing absolute error. All Maia-3 results here are exploratory.

![Two chess boards drawn with letters for pieces, the position after 1. e4 e5 2. Qh5 Nc6 3. Bc4 with Black to move. Arrows show Maia-3's likeliest replies: for players rated 1100, g6 71%, Nh6 9% and Nf6 6%; for players rated 1900, g6 58%, Qf6 21% and Qe7 15%. Nf6, which allows mate on f7, falls from 6.1% to 3.2%.](figures/board.svg)

*Black to move after 1. e4 e5 2. Qh5 Nc6 3. Bc4, which threatens mate on f7. Arrows: Maia-3's three likeliest replies for players rated 1100 (left) and 1900 (right).*

## Rules as modeled

- **Ratings** are Lichess's Glicko-2 for standard blitz, ported from lila and scalachess (read 2026-11-20). A new player starts at 1500 with deviation 500 and volatility 0.09. Each game is its own rating period. White gets 11.78 points of advantage in the expected score. Blitz gains are multiplied by 1.005. The deviation stays within 45 to 500, and a rating is provisional while its deviation is at least 110. `glicko.py` lists every constant and where it comes from.
- **The settling model.** Each opponent is rated what the player is rated now, with deviation 60. Opponents' true strengths equal their ratings, and colors alternate. Games are played back to back, so the deviation never grows between them. A game is won with the Elo chance 1 / (1 + 10^(−gap/400)), where the gap is the player's strength minus the opponent's. Draws are left out except in one variation.
- **Maia-3** (Monroe et al., ICLR 2026) predicts a human move. It reads the position, up to seven earlier positions, and both players' ratings. Maia3-5M, the smallest of its three main models, is used here, on a CPU; a 3M checkpoint exists only as an ablation. Maia-3 trained on Lichess blitz games from January 2023 to July 2025, and the first study uses September 2025 games and the calibration test uses August 2025. "Both players at rating R" means the model is given R for both.
- **A blunder** is Lichess's: a move that lowers the mover's winning chances by 0.3 or more on the scale from −1 to 1, with Lichess's separate rules for moves into or out of a forced mate. Each legal move is scored by a Stockfish 17.1 search of the position after it.

## Results

| Result | Value | How it is known |
|---|---|---|
| Games until the question mark goes, opponents' deviation 45 to 60 | 10 | exact: closed form, and iteration of Lichess's update |
| The same, opponents' deviation 80 or 110; 200; all opponents new (500) | 11; 14; 34 | exact |
| One game a day against opponents with deviation 60 | first below 110 on game 10, provisional again 7.94–8.13 hours later | all 59,049 win/draw/loss records; full volatility update |
| Newcomers observed for at least 30 consecutive games: first inferred deviation below 110 | median 11, quartiles 10 and 11 (960 players) | backed out of real rating changes, assuming opponents' deviation 60; Lichess 2025-09 |
| Chance of being within 100 of strength after 20 games: strength 1500; 1100 or 1900; 800; 2300 | 0.797; 0.783 to 0.785; 0.703; 0.631 | exact: all 2²⁰ records |
| Games until within 100 of strength nine times in ten: 1100; 1900; 800; 2300 | 36; 35; 43; 48 | simulated, 20,000 players each, seeds 100 to 104 |
| Spread of a settled rating around a fixed strength | standard deviation 31.5 to 31.7 | simulated (as above); 31.4 by a linear approximation |
| Two equal settled players' ratings differ by more than | 87 points, 5% of the time | from the 31.4, normal approximation |
| Real players with more than 60 games: rating within 100 of the rating at game 61, at game 20 | 0.70 (0.65 to 0.75), against 0.84 in the model | 323 real players, Wilson interval; model simulated, seed 300 |
| Decisive games for a 95% verdict, more likely than not: gaps of 50, 100, 200 points | 127, 29, 10 | exact binomial sums, Peggle's one-look rule |
| Maia-3, top move matches the move played, pilot games | 55.5% (1,266 of 2,281 positions) | exploratory; the paper reports 55.4% on other games |
| Rating from one game: mean absolute error; guessing the mean | 199 (183 to 215); 451 points | exploratory; 500 player-games, bootstrap interval |
| Rating from one game: 95% intervals that hold the rating | 86% | exploratory; same games |
| Rating from one game, mean error below 1400, August 2025: old method; rating map | +166 (142 to 190); +88 (62 to 114) | 400 player-games, scored once, bootstrap over games; plan committed, not merged |
| Rating from one game, 95% intervals that hold the rating, August 2025: old method; tempered likelihood | 88.9% (86.8 to 90.7); 96.7% (95.4 to 97.6) | 1,000 player-games from 500 games, player-level Wilson intervals; same plan |
| Rating from one game, mean absolute error, August 2025: old method; rating map; tempered | 189; 195; 205 | same games; bootstrap intervals in the text |
| Blunders in the 24 most common opening positions, below 1400 | played 1.03%, Maia-3 expected 1.74% | exploratory; 9,805 moves |

## How the results are checked

- The Glicko-2 port reproduces Glickman's worked example (1464.06, 151.52, 0.05999) and eleven test values from scalachess's tests, which include White's advantage and the starting values.
- The closed form for the deviation agrees with iteration for eight opponent deviations. The tests check that the deviation path does not depend on the results, for four records.
- The exact distribution after n games agrees with brute force over all 2ⁿ records, played one game at a time through the port, for n up to 8. The simulation's chance at 12 games falls inside its 95% interval around the exact value, and the vectorized update matches the port on 100 random games.
- The settled spread agrees with the linear approximation within 1.5 points.
- Peggle's threshold on wins is recomputed in floating point and checked against Peggle's exact one for n up to 300.
- Maia-3 as loaded here gives the same move probabilities as the authors' UCI engine, to seven decimals, in three positions (the pilot job prints them).
- `trajectories.py` is tested on a synthetic player whose record is generated by the port. It recovers the deviation path within 4 points from integer ratings, and game 10 as the first below 110.
- The files copied from the jobs into `results/` match the SHA-256 that the jobs printed. CI runs every test above.

## How many games until a rating settles?

![Left: the rating deviation after each of the first 40 games, from 500 down through 110 at game 10, with real players' medians as dots just above the model's line. Right: the chance of being within 100 of strength, by games played, for strengths 800, 1100, 1900 and 2300, all passing 0.9 between games 35 and 48.](figures/settle.svg)

*Left, deviation calculated in the model and inferred from rating changes in the selected newcomer records. Right, the simulated chance of being within 100 of fixed strength. Players farther from the starting rating of 1500 take longer. The 1100 curve lies under the 1900 one.*

Against evenly matched opponents with rating deviation 60, the question mark goes after 10 games. After each game, Glicko-2 sets 1/φ'² = 1/φ² + g(φ_opp)² E(1 − E), where φ is the deviation. When opponents are rated the player's current rating, E is 1/2 (up to White's small edge), whatever the results. So the deviation after n games is fixed in advance: on the Glicko-2 scale, 1/φ_n² = 1/φ_0² + n g(φ_opp)²/4. Against opponents with deviation 60 it falls from 500 to 109.2 at game 10. The files contain 18,285 apparent newcomers. Only 963 had 30 consecutive games on record, and 960 of those had a usable rating change below the cutoff. Short records do not enter the 11-game median. Across the available records the deviation, backed out of each game's rating change assuming opponents' deviation 60, has median 112.5 at game 10 and 107.4 at game 11. It is 2% to 4% above the model's at every game from 1 to 60, as if opponents' deviations were a little above 60.

The sample is selected twice: staying for 30 recorded games, then having a
usable change that crosses the inferred cutoff. The median of 11 describes
those 960 players, not all 18,285 apparent newcomers. A short record is not
evidence that its player never settled. The inferred deviation also depends on
the assumed opponent deviation; the public record does not directly supply the
quantity being inferred.

Being near one's strength takes longer. The first rating change is about 230 to 245 points (the real median is 242), and the changes shrink as the deviation does, so a player far from 1500 needs more games to get there. After 20 games the chance of being within 100 is 0.80 at strength 1500 and 0.63 at 2300, exactly. Nine times in ten takes 35 or 36 games at 1100 or 1900, 43 at 800 and 48 at 2300. With 10% draws it takes 42 games at 1100, and with opponents spread 100 points around the player, 38.

The selected players' ratings approach their game-61 ratings more slowly than this model predicts. Among the 323 new players with more than 60 games in the first ten files of September 2025, the rating at game 20 was within 100 of the rating at game 61 for 0.70 of them (0.65 to 0.75). The model, given the same final ratings as strengths, says 0.84. The gap is 0.15 at game 10 and 0.11 at game 30. Real strength is not fixed: new accounts include beginners who improve and strong players on new accounts. The model's strength is fixed.

Game 61 is a later observed rating, not a measurement of true strength.
The comparison already includes this noise on both sides: the simulation also
compares each early rating with that same simulated player's rating at game 61.
Its simulated strength is assigned from the observed final-rating histogram.
Thus noise in the reference alone is not a missing correction that explains the
gap. Changing strength, selection and model assumptions remain possible causes.

Only 5.27% of apparent newcomers have 30 consecutive games; only 1.77% have
more than 60. These are retention rates in the available files, not rates of
returning to Lichess. Varying the minimum record length requires the original
rows. `trajectories.summarize` accepts `minimum_games` and `opponent_rd` for
that comparison; the historical aggregates remain unchanged.

Opponent uncertainty can change the verdict on the same result. Take a blitz
win as White at 1500 against 1500. An exact gain of 30 implies a new deviation
of 104.5 if the opponent’s deviation is 60, but 112.5 if it is 200. Only the
second rating is provisional. With Black, the same gain implies 101.1 and
109.3. Both fall below the cutoff. The model expects a little more from White.

In the model with evenly matched ratings, deviations
60, 200 and 500 require 10, 14 and 34 games respectively. These are assumptions
to check, not alternative estimates from the human records.

A settled rating does not stop moving. At the floor deviation of 45, each decisive game moves the rating about 5.6 points. For a player of fixed strength the rating then has a standard deviation of 31.5 points (simulated) or 31.4 (by the AR(1) approximation in `settle.noise_floor`). So two settled players of equal strength have ratings more than 87 points apart 5% of the time.

Head-to-head games tell two players apart slowly too. Peggle's one-look rule declares a player better when the posterior chance, under a uniform prior, reaches 95%. For a player 100 points stronger, who wins 64% of decisive games, that verdict is more likely than not after 29 decisive games and has chance 0.9 after 103. A 50-point gap needs 127 and 412 games, and a 200-point gap 10 and 27.

### Can the question mark come back?

One game a day still puts the deviation below 110 after game 10 against
evenly rated opponents with deviation 60. But it returns above 110 before
the next game, after just 7.94 to 8.13 hours. Playing once a week first
clears the cutoff on game 11 and loses it again about nine to ten hours
later. Both statements cover every win/draw/loss record up to that first
crossing, with the full volatility update.

Longer gaps expose another assumption. At 25 days between games, freezing
volatility at its starting value predicts that the question mark never goes.
Allow volatility to adapt and 37 consecutive draws remove it. Alternating
wins as White and losses as Black needs 158 games. The [calendar calculation](results/calendar.md)
shows why the outcome path matters once time passes between games. These are
specified records under the matching model, without a prediction of real play.

## What would a 1500 play here?

`whatwould.py` prints Maia-3's move probabilities for each rating. The output below comes from the saved Hugging Face job.

```
$ uv run python -m chess_ratings.whatwould --checkpoint maia3-5m.pt --moves e2e4 e7e5 d1h5 b8c6 f1c4
r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3
Black to move; both players at the rating shown.
move        800   1100   1500   1900   2300
g6        63.2%  71.4%  61.2%  58.2%  82.3%
Qf6        1.9%   5.4%  18.0%  20.9%   6.1%
Qe7        6.4%   6.0%  10.4%  15.4%   9.3%
Nf6       11.8%   6.1%   5.2%   3.2%   1.1%
Nh6       10.8%   8.8%   3.5%   0.9%   0.2%
other      6.0%   2.3%   1.6%   1.4%   1.1%
```

For a player rated 1500, Maia-3 assigns g6, defending f7, a probability of 61%, and Nf6, which loses to Qxf7 mate, 5.2%; at 800 it assigns Nf6 11.8%, at 2300 1.1%. In the Two Knights after 4. Ng5, its probability for d5 rises from 47% at 800 to 81% at 2300. After Nf6, Maia-3 gives Qxf7 mate 80% to 94%, and it is not highest at the lowest rating: at 1100 and 1500, the model assigns 13% to the retreat Qf3. The other two runs are in `results/whatwould.txt`. Given a FEN instead of moves, the model sees no earlier positions, as the authors' UCI engine does by default.

## Rating from one game

An estimate from one game is off by 199 points on average (183 to 215), against 451 for guessing the sample's mean rating. Its 95% intervals hold the recorded rating 86% of the time, and below 1400 Maia-3 rates players about 200 points above their ratings. This is exploratory: the plan was not merged before the run.

![For each prefix length, the error using that prefix and all moves from the same player-games. Five moves: 331 versus 199 over 500 player-games. Ten: 263 versus 199 over 500. Twenty: 215 versus 196 over 493. Thirty: 193 versus 185 over 319. Forty: 174 versus 172 over 151. Below, mean error by rating band, using all 500 player-games.](figures/estimate.svg)

*Compare each prefix with the full game on the same row. At 40 moves, only 151 player-games remain. Their full-game estimates are already more accurate than those of the original 500.*

The sample contains 250 rated blitz games from file 40 of September 2025, 50 in each of five bands of the players’ mean rating. Each game supplies two estimates, one per player. The median is 32 usable moves per player.

Each game lasted at least 40 half-moves. Neither rating changed by more than 15 points. Does that exclude provisional players? Suppose White (2000, deviation 500) beats Black (1200, deviation 60). White gains 13 displayed points and Black loses one. The game qualifies even though White’s deviation stays above 480. The records do not give deviations, so we cannot count how often this happened.

For each candidate rating R, give both players that rating and multiply Maia-3’s probabilities for the player’s moves. As in training, stop when the player first has less than 30 seconds left. The **estimate** is the posterior mean with a flat prior from 600 to 2600. The pilot games (files 30 and 31) determined how many earlier positions to use and favored the posterior mean over the maximum likelihood estimate. The test games were scored once.

| Band (mean rating) | Players | Mean absolute error | Mean error | 95% interval holds the rating |
|---|---:|---:|---:|---:|
| 600 to 1000 | 100 | 249 (208 to 294) | +206 | 79% |
| 1000 to 1400 | 100 | 249 (207 to 293) | +199 | 83% |
| 1400 to 1800 | 100 | 174 (145 to 205) | +82 | 89% |
| 1800 to 2200 | 100 | 176 (149 to 206) | −5 | 89% |
| 2200 to 2700 | 100 | 145 (124 to 168) | −31 | 90% |
| all | 500 | 199 (183 to 215) | +90 | 86% |

Bootstrap intervals, 10,000 resamples of player-games, seeds 7 to 10. The maximum of the likelihood does a little worse than the posterior mean (210, interval 193 to 227), and its intervals hold the rating 84% of the time.

Stopping at five moves instead of ten raises the mean error from 263 to 331 on the same 500 player-games. Beyond ten moves the groups shrink, so a falling curve mixes extra evidence with different players and games. Among the 151 player-games that reach 40 usable moves, using the rest lowers the mean error by only 1.9 points. That does not establish a 40-move rule for new players. The likelihood treats a player's moves as independent given the positions. Dependence and model misspecification can both make its intervals too narrow. Their median width is 720 points.

The bias below 1400 is the largest error. Maia-3 finds weaker players' moves likelier for stronger players than for players at their own rating. The next section tests why, and repairs part of it. As a check on the model itself, its top move matched the move played in 8,541 of 15,186 positions (56.2%) at the players' own ratings, on Maia-3's protocol. That is 51.6% in the lowest band and 59.2% in the 1800 to 2200 band. The paper reports 55.4% for this model on 2022 games.

## Why the estimate is biased and overconfident, and a repair

On August 2025 games held out from both Maia-3's training and the calibration fit, a rating map halves the bias below 1400, and a tempered likelihood brings the 95% intervals to 97% coverage. Neither removes the error. The plan, written before the test games were read, is [`results/calibration-plan.md`](results/calibration-plan.md). It was committed on a branch, not merged, so under `experiments/METHOD.md` the result is exploratory. The diagnosis is in [`results/calibration.md`](results/calibration.md).

![Two panels of bars by rating band, for the old method, the tempered likelihood and the rating map with tempering. Left, mean error: +174, +158, +43, -1 and -31 for the old method; +202, +182, +53, +19 and +30 tempered; +81, +95, -4, -24 and -2 with the rating map. Right, coverage of the 95% intervals: 85%, 84%, 92%, 89% and 96% for the old method; 96%, 94%, 98%, 97% and 100% tempered; 99%, 96%, 96%, 95% and 100% with the rating map.](figures/calibration.svg)

*Left: the rating map removes about half of the bias below 1400. Above 1400, mean errors remain at −4, −24 and −2 points. Right: the tempered intervals, fitted for 95% on pilot games, hold the rating 97% of the time on new ones.*

**The diagnosis**, on 998 player-games from September 2025 (files 32 to 39), each scored at ratings 400 to 3000:

- **Removing the prior leaves most of the bias.** The likelihood's maximum, with no prior, keeps 85% to 92% of the bias. Players rated 650 to 950 make moves that Maia-3 finds likeliest at a rating 120 to 170 points higher.
- **Bins and clipping are not the cause.** Maia-3 takes a rating as a continuous input, and it tells low ratings apart more sharply than middle ones, not less.
- **Longer games show more of it.** Below 1400, the old method is off by +120 at 3 minutes and +260 at 5 minutes plus 3 seconds a move. Maia-3 does not see the clock. It assigns higher ratings to moves from these slower games; this comparison does not isolate the effect of thinking time.
- **The shift extends beyond opening moves and improving players.** The shift appears in every phase of the game, and players whose rating later rose are biased only a little more than the rest.
- **Dependence is a plausible contributor to the narrow intervals.** Godambe's ratio of information to score variance is 0.58, close to the power 0.56 fitted for 95% coverage. The bias costs only about 2 points of coverage.

**The repairs.** Eight were fitted on the pilot games and compared by twofold cross-validation. The plan's rule picked the tempered likelihood (F2): the likelihood raised to the power 0.56. A dated amendment, written before the test, scored the bias question with the rating map (F7), the arm with the best cross-validated log score. It queries Maia-3 at h(R) instead of R, where h is fitted on the pilot by isotonic regression, and then tempers by 0.68. A correction applied after the fact removed the mean bias on the pilot but had the worst log score, so it was not used.

**The test.** August 2025 is the first month after Maia-3's training data. 100 games in each band came from file 40, 500 games and 1,000 player-games in all, and 300 games of the whole population came from file 41. The old method is recomputed on the same games.

| Band | Old: mean error | Rating map: mean error | Old: coverage | Tempered: coverage | Rating map: coverage |
|---|---:|---:|---:|---:|---:|
| 600 to 1000 | +174 | +81 | 85% | 96% | 99% |
| 1000 to 1400 | +158 | +95 | 84% | 94% | 96% |
| 1400 to 1800 | +43 | −4 | 92% | 98% | 96% |
| 1800 to 2200 | −1 | −24 | 89% | 97% | 95% |
| 2200 to 2700 | −31 | −2 | 96% | 100% | 100% |
| all | +69 | +29 | 88.9% | 96.7% | 97.0% |

- **Primary 1, bias below 1400:** +166 (142 to 190) with the old method, +88 (62 to 114) with the rating map. The bias falls by 78 points (74 to 82), with Holm-adjusted p = 0.0001. That is half of it; the other half remains.
- **Primary 2, coverage:** 88.9% (86.8 to 90.7) for the old method, 96.7% (95.4 to 97.6) tempered. The new intervals cover 78 additional player-games and lose none. The Wilson intervals and the planned McNemar test (p below 10⁻²⁰) count the two players in each game separately. Count whole games instead: even if every gain came in pairs, at least 39 games gained coverage and none lost it. A one-sided sign test over independent games gives p at most 2⁻³⁹. The published totals omit the pairing needed for a game-bootstrap interval. The new intervals are a little too wide on these games: their median width is 1,030 points, against 730.
- **Accuracy:** the mean absolute error is 189 (179 to 200) for the old method, 195 (185 to 205) with the rating map and 205 (194 to 216) tempered. The repairs cost 5.5 (1 to 10) and 16 (12 to 19) points. The old grid stops at 600 and 2600, which keeps estimates for players near its ends close to them. Guessing the mean rating is off by 451.
- **Population prior.** On 600 player-games drawn without regard to rating, the tempered likelihood with Lichess's rating distribution for the time control has a mean error of 163, against 189 for the old method, with 97.2% coverage. It pulls the ends toward the middle: players in games above 2200 by −259 and below 1000 by +274, 28 and 26 player-games. It helps for a random player and hurts at the ends, the fault being fixed here.

**What the calibration buys.** Raising coverage from 88.9% to 96.7% expands median width from about
728 to 1,033 rating points on the same test sample. The tempered estimate also
has greater absolute error. Even after calibration, a single game leaves a wide range of ratings to distinguish.

The average-rating guess above is a point baseline, not a test of a prior-only
95% interval. The frozen population prior does permit a narrower check without
any move data:

| Clock | Prior mean | Central 95% interval | Width |
|---|---:|---:|---:|
| 3 minutes | 1,733 | 1,004 to 2,393 | 1,390 |
| 5 minutes | 1,547 | 849 to 2,174 | 1,325 |
| 5 minutes + 3 seconds | 1,450 | 793 to 2,088 | 1,295 |

These are distributions before seeing moves, not measured coverage. A constant
estimate can be perfectly accurate for a player at its mean while its interval
is unhelpfully wide. The historical summaries lack the rating-by-clock pairs
needed to score these priors on the same people. `calibration.prior_comparison`
evaluates the frozen arm against its own prior without moves, by rating band
and exact clock. It reports error, width and coverage, and resamples whole games
for the paired gain in absolute error. This evaluator is tested but has not been
run on the original records; the published study has not been rescored.

Reproduce the retention rates, assumption checks and prior intervals with
`uv run python -m chess_ratings.trajectories`; the output is
[stored here](results/sensitivity.json). No model fitting is involved.

Maia-3's top move matched the move played 55.0% of the time at the players' own ratings, as on the September games.

## Blunder odds

![Pairs of bars by rating band: blunders played in the 24 most common opening positions, 1.53%, 0.96%, 0.45%, 0.25% and 0.24% of moves from the lowest band to the highest, against Maia-3's 3.41%, 1.49%, 0.64%, 0.23% and 0.17%.](figures/blunders.svg)

*Real players blunder less than Maia-3 expects below 1800, in the opening positions they meet most often.*

In the 24 positions that occur most often after 6 to 14 half-moves, in the first 200,000 rated blitz games of file 50, 209 of 39,975 moves were blunders. Maia-3, given each position alone (as a FEN), expected 307. The excess is all below 1800: players rated 600 to 1000 blundered on 1.53% of moves where Maia-3 expected 3.41%, and those rated 1400 to 1800 on 0.45% against 0.64%. Above 1800 the two agree (0.25% and 0.23%). One position goes the other way. In the Four Knights with White to move, players blundered 45 times where Maia-3 expected 16, and Maia-3's chance of a blunder there rises above 2000. The Stockfish searches are 1,000,000 nodes per move.

In the middle of real games the comparison is small and noisy. One position per player-game was taken, between half-moves 20 and 59, from the 500 test player-games. 85% of them had at least one blunder among their legal moves, which averaged 33. Players blundered in 40 of the 500, and Maia-3 at the player's rating, with history, expected 52. By band, from the lowest: 10, 7, 11, 9 and 3 blunders in 100 positions each, against 11.6, 12.1, 10.7, 8.4 and 9.0 expected. The top band has the largest shortfall, 3 of 100 against 9.0 expected. Its pointwise Wilson interval is 1.0% to 8.5%, but selecting it from five bands does not establish a discrepancy beyond chance. That interval assumes independent observations with one common probability. Maia assigns different probabilities to different positions, and the archived totals do not retain those probabilities for a position-specific calibration test. Treat this as an exploratory signal. The searches here are 100,000 nodes per move, light enough that some labels may change at a deeper search.

## Does a puzzle have a single difficulty?

In [YBAfU](https://lichess.org/training/YBAfU) a black knight takes a
pawn on e4. White can check with the queen on a4, then take the knight
after Black blocks. How strong must you be to find both moves half the time?

![Maia3-5M's chance of playing the two listed moves in puzzle YBAfU rises through 50% between ratings 1400 and 1500, peaks near 2300, and falls below 50% again between 2900 and 3000.](figures/puzzle-thresholds.svg)

*Each dot is an archived model estimate. The shaded strips bracket the two
crossings. Choosing the first crossing gives a different answer from assigning
3000 whenever the last estimate lies below half.*

| Rating given to both players | Give the check | Take the knight after the block | Find both |
|---|---:|---:|---:|
| 1500 | 53.8% | 98.4% | 53.0% |
| 2300 | 92.4% | 99.8% | 92.2% |
| 3000 | 21.8% | 99.9% | 21.7% |

Those are Maia3-5M's estimates for the listed moves in a game. Multiply the
first probability by the second, conditional on reaching that position.
The model changes its mind about giving check. Once there, taking the
knight is nearly automatic. [Chessformer, §4](https://proceedings.iclr.cc/paper_files/paper/2026/file/3d167db04a90885ad5208fe8b273668b-Paper-Conference.pdf)
describes training on blitz games. A player told there is a puzzle has
a different task. These numbers cannot tell us whether stronger people
actually miss the check more often.

[Plan R1](../experiments/plans/R1.md) proposes reading difficulty off the
rating where the product crosses one half. We checked all 10,000 archived
**validation** puzzles, at 100-point steps from 400 through 3000. Only
3,646 cross once upward. Another 1,291 cross more than once, nine cross
once downward, 4,978 stay below and 76 stay at or above. The example above
was selected for the largest margin on both sides among multiple crossings.
Restricting the grid to 600 through 2600 still leaves 445 multiple crossings.

This matters for 1,251 puzzles that start below half, reach it and end
below it. The plan's endpoint rule assigns 3000. The [archived code](https://github.com/arclabs561/games/blob/01932ad0d0f814923080455ee43e5249b3b11f69/chess_ratings/puzzles.py)
takes the first upward crossing. For YBAfU that's between 1400 and 1500.
Choose and record a rule before scoring the test set. Count actual crossings
separately from ratings clipped to an endpoint. This check leaves R1's
prediction comparison open.

[Counts and examples](results/puzzle-thresholds.json) come from
`uv run python -m chess_ratings.puzzle_thresholds --repo .` with the
archived compute commit available. Each curve uses up to eight solver
moves. Exact halves count as reaching the threshold. No model was refit.

## Data and licenses

| Source | What it is | License | Committed |
|---|---|---|---|
| [Lichess chess puzzles](https://huggingface.co/datasets/Lichess/chess-puzzles), revision `4617259` | R1 validation puzzles | CC0-1.0 | counts and two example curves |
| [Lichess open database](https://database.lichess.org), as the Hugging Face dataset `Lichess/standard-chess-games`, August and September 2025 | rated games with ratings, rating changes, clocks and moves | "Database exports are released under the Creative Commons CC0 license." The dataset is tagged cc0-1.0. | aggregates only, in `results/` |
| Maia3-5M (`UofTCSSLab/Maia3-5M`) and the `maia3` package (github.com/CSSLab/maia3, commit 1e13597) | the model and its inference code | code AGPL-3.0; the 5M card says "see repo for code/weights license", and the 79M card says "AGPLv3" | no; installed and downloaded only inside the job |
| Stockfish 17.1 (Debian package) | engine evaluations | GPL-3.0 | no; run as a separate program inside the job |
| python-chess | moves, PGN parsing, the UCI client | GPL-3.0-or-later | no; a dependency from PyPI |
| lila and scalachess (Lichess) | Glicko-2 constants and steps; scalachess's test vectors | lila AGPL-3.0, scalachess MIT | no code; constants and test values, with their source |

The boards are drawn here with letters. No piece artwork is used: the Cburnett set that python-chess's SVG module and Lichess use is GFDL and CC BY-SA on Wikimedia Commons.

## Sources

- M. E. Glickman, [Example of the Glicko-2 system](https://www.glicko.net/glicko/glicko2.pdf).
- D. Monroe, G. Eilender, P. Chalmers, Z. Tang and A. Anderson, Chessformer: A Unified Architecture for Chess Modeling, ICLR 2026 (arXiv:2605.19091). The paper reports 55.4% move matching for Maia3-5M and 57.1% for Maia3-79M on the Allie test set of 2022 games.
- Y. Zhang, A. P. Jacob, V. Lai, D. Fried and D. Ippolito, Human-aligned Chess with a Bit of Search, ICLR 2025 (arXiv:2410.03893; Allie).
- Y. Zhang, the Allie 2.1 README (github.com/y0mingzhang/allie, read 2026-11-20). It reports that Allie 2.1, with 9.2B parameters, matches 60.29% of moves on Maia-3's protocol, against 59.06% for Maia3-79M on the same July 2026 positions. Not reproduced here: the model needs about 10 GB in int8.
- Lichess's lila (modules/rating, modules/round, modules/tree) and scalachess (rating, core eval), read at commits 63ce123 and 176d2f7.
- Peggle in this repository, for the one-look rule and the 95% thresholds.

Maia-3's paper reports it ahead of every model it compares with, Allie among them. The Allie 2.1 README, from October 2026, reports a larger model ahead of Maia-3. That model does not fit this work's CPU budget, so Maia3-5M stands in for the state of the art here.

## Open questions

- How much of the gap between real and model settling comes from players who improve, and how much from strong players on new accounts? Splitting real players by their rating at game 61 against their first results would separate them.
- Does Maia-3 expect fewer opening blunders when it sees the moves that led to a position? Running the common positions with each occurrence's history would tell.
- Does a rating map fitted separately for each time control remove the rest of the bias below 1400? The pilot's bias was twice as large at 5 minutes plus 3 seconds as at 3 minutes, and the map here was fitted on all time controls together.
- Would Maia3-79M or Allie 2.1 estimate a rating from one game better than Maia3-5M, and is the error floor set by the model or by the noise in the rating itself (about 31 points)?
- With real gaps and opponent deviations, how often does the question mark return after its first disappearance? The [calendar model](results/calendar.md) shows that it can return before the next daily game. Public PGN records omit the deviations and volatility needed to replay the same calculation for a person.

## Usage

```bash
uv run python -m chess_ratings.settle          # about 5 seconds; writes results/settle.json and compare.json
uv run python -m chess_ratings.figures         # redraws figures/*.svg from results/
uv run python -m chess_ratings.whatwould "<FEN>" --checkpoint maia3-5m.pt   # needs torch and maia3
```

`whatwould` and `job` need torch and the authors' `maia3` package, which this repository does not install:

```bash
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install "maia3 @ git+https://github.com/CSSLab/maia3@1e13597c42d4858b7cfd7cfdae01e297263364b2"
```

The jobs ran on Hugging Face Jobs (cpu-upgrade, 8 vCPU) with the September 2025 Parquet files and the model mounted read-only: `python -m chess_ratings.job pilot`, then `trajectories`, `whatwould,middlegame,estimate` and `common --nodes 1000000`, and `compact` to shorten the outputs for `results/`. The jobs used about 70 minutes of cpu-upgrade ($0.03 an hour) and a few minutes of cpu-basic, about $0.04 in all.

The calibration study ran `calib-records` for each split and sample, then `calib-diagnose` on cpu-basic and `calib-test` once. Maia-3's speed on cpu-upgrade fell from about 230 to 20 to 50 queries a second during the day, so the stratified pilot and the test ran on one T4 (`MAIA_DEVICE=cuda`, about 1,750 queries a second), by a dated amendment. The study used about 5.9 hours of cpu-upgrade, much of it in jobs that timed out or were stopped, and about 40 minutes of T4, about $0.45 in all.

## Files

- `glicko.py`: Lichess's Glicko-2 for one game.
- `settle.py`: the deviation path, the exact rating distribution, the simulations, the noise floor, the Peggle comparison and the comparison with real players.
- `calendar.py`: exhaustive daily and weekly records, inactivity crossings and the effect of changing volatility.
- `trajectories.py`: new players' records from the Lichess Parquet files, reduced to aggregates.
- `maia.py`, `whatwould.py`: Maia-3's move probabilities and the command line.
- `games.py`, `estimate.py`, `blunders.py`: parsing and sampling games, the rating estimate from one game, and Lichess's blunder rule with Stockfish.
- `calibrate.py`, `calibration.py`: the diagnosis, the eight repairs, cross-validation and the test's scoring, on stored log-probabilities.
- `job.py`: the parts that ran on Hugging Face Jobs.
- `board_svg.py`, `figures.py`: the figures in `figures/`.
- `results/`: `settle.json` and `compare.json` (written here); `trajectories.json`, `whatwould.txt`, `common.json`, `estimate.json`, `middlegame.json`, `calibration-pilot.json`, `calibration-fit.json` and `calibration-test.json` (copied from the jobs, checked by SHA-256); `calibration-plan.md` and `calibration.md`, the plan and the diagnosis.
