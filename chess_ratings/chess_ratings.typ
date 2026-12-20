#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "How uncertain is a chess rating?", game: "Chess ratings")

#let scale = 173.7178
#let discount(d) = 1 / calc.sqrt(1 + 3 * calc.pow(d / scale, 2) / calc.pow(calc.pi, 2))
#let expectation(d, color) = 1 / (1 + calc.exp(-discount(d) * color * 11.782457 / scale))
#let after(d, color) = calc.sqrt(30 * scale / (1.005 * discount(d) * (1 - expectation(d, color))))
#let before(d, color) = {
 let post = after(d, color) / scale
 let e = expectation(d, color)
 scale / calc.sqrt(1 / calc.pow(post, 2) - calc.pow(discount(d), 2) * e * (1 - e))
}
#assert(after(60, 1) < 110)
#assert(before(60, 1) < 110)
#assert(after(200, 1) > 110)
#assert(before(200, 1) > 110)
#assert(after(200, -1) < 110)
#let settled = json("results/settle.json")
#let calibration = json("results/calibration-test.json")
#let dec(x) = str(calc.round(x, digits: 1))

Two players win a blitz game, each starting at 1500 and gaining exactly 30 points. One finishes with a question mark beside 1530. The other does not. Their results and ratings agree, but the evidence behind those ratings need not agree.

A rating estimates playing strength. Its *rating deviation*, abbreviated RD, measures the system's uncertainty. In the Lichess implementation studied here, a deviation of at least 110 makes a rating provisional. An opponent with a well-established rating provides a firmer reference point than an opponent whose rating is uncertain. The same gain can therefore accompany different deviations.

There are three questions to keep apart. Has the uncertainty crossed the site's cutoff? Is the rating near the player's strength? Does an interval advertised as 95% contain its target about 95% of the time? This paper works through the first question exactly in a specified model, then uses retained calculations and observations to examine the other two.

The arithmetic examples and tables carry the main story. The proofs explain why the examples generalize. The final sections examine estimates made from chess moves and provide exercises that can be checked without a chess engine.

= Two wins worth 30 points

Suppose both players win as White against an opponent rated 1500. White moves first, and the rating update allows White a small advantage. In the first two rows below, vary the opponent's deviation and solve for the winner's pregame deviation that produces the same exact gain. These are constructed exact-gain examples, with no waiting time immediately before the update and no active rating caps.

#table(columns: (1fr, 1fr, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Opponent RD], [Winner before], [Winner after]), table.hline(),
 [60, White], [#dec(before(60, 1))], [#dec(after(60, 1))],
 [200, White], [#dec(before(200, 1))], [#dec(after(200, 1))],
 [60, Black], [#dec(before(60, -1))], [#dec(after(60, -1))],
 [200, Black], [#dec(before(200, -1))], [#dec(after(200, -1))], table.hline())

The last two columns give the winner's deviation, not the rating. Only the second row finishes provisional. Neither White player crosses the cutoff during the win. The first starts below 110 and stays below it. The second starts above 110 and stays above it. Changing both winners to Black lowers the inferred final deviation enough that both finish below the cutoff.

A visible change from 1500 to 1530 is less precise than this construction. The port uses integer truncation for displayed ratings. If these two displayed values conceal fractional internal values, the internal gain lies strictly between 29 and 31. It need not equal 30. A separately displayed change may have its own formatting rule. The algebra below concerns internal values, so a screenshot alone does not establish its premises.

Nor does the table reconstruct a person's full history. It shows that plausible pregame deviations can produce the same exact gain with different provisional status. Recovering a real history would require the missing opponent uncertainty, elapsed time, and internal ratings.

= Reading the update backward

Glicko-2, developed by Mark Glickman, uses a rescaled rating and deviation. Write $r$ for a rating, $d$ for its deviation, and $c = 173.7178$ for the conversion factor. The rescaled quantities are

$ mu = (r - 1500) / c, quad phi = d / c. $

For an opponent with rescaled deviation $phi_o$, define the discount

$ g(phi_o) = 1 / sqrt(1 + 3 phi_o^2 / pi^2). $

This number is near one for a well-established opponent and smaller for an uncertain opponent. Let $r_o$ be the opponent's rating and let $A$ be the color adjustment, positive for White and negative for Black. The expected score is

$ E = 1 / (1 + exp(-g(phi_o)(r - r_o + A)/c)). $

A win scores $s = 1$, a draw $s = 1/2$, and a loss $s = 0$. Expected score is not generally a win probability when draws are possible. The pinned Lichess code uses $A = 11.782457$ for White in standard chess. At equal ratings, White's expected score is consequently a little above one half.

For a single game without a per-game uncertainty increase, the uncapped posterior deviation and rating change obey

$ 1 / (phi')^2 = 1 / phi^2 + g(phi_o)^2 E(1-E), $
$ Delta r = c (phi')^2 g(phi_o)(s-E). $

The second formula says to multiply the surprise of the result by a responsiveness factor. A win that was nearly certain has little surprise. A player whose own rating remains uncertain receives a larger adjustment.

Lichess adds implementation choices to the Glicko-2 formulas. In the pinned version, positive blitz changes are multiplied by $b = 1.005$. Ratings and deviations also have bounds. The following inversion assumes a positive uncapped gain and an inactive deviation floor. With a win and exact gain $D$, substitution of $d' = c phi'$ gives

$ (d')^2 = (D c) / (b g(phi_o)(1-E)). $

*Proof.* Insert $s=1$ into the rating-change equation, multiply by the positive-gain regulator, then divide by $b g(phi_o)(1-E)$. All terms in that denominator are positive. Taking the positive square root gives the unique final deviation for these specified inputs. ∎

To obtain the pregame deviation in the table, rearrange the precision update,

$ 1 / phi^2 = 1 / (phi')^2 - g(phi_o)^2 E(1-E). $

The right side must be positive. It is positive for all four examples. Against deviation 60, White has an expected score near 0.517 and the discount is near 0.982. Substitution gives a final deviation about 104.5 and a pregame deviation about 109.4. Against deviation 200, the discount is smaller, and the same calculation gives about 112.5 afterward.

This is an identifiability result. A number is identifiable from observations when those observations determine it uniquely. The exact gain identifies the final deviation only after the opponent's deviation, rating gap, color, regulator, and absence of active bounds have been specified. A gain by itself does not identify the uncertainty.

= Why ten games can remove the mark

Consider a controlled sequence. Every opponent is rated exactly what the player is rated immediately before the game. Every opponent has deviation 60. Games occur back to back, so there is no inactivity increase. Colors alternate, beginning with White. The player begins at rating 1500 and deviation 500.

For the moment omit the color adjustment. Equal ratings give $E=1/2$. Define $a=g(phi_o)^2/4$, the information supplied by one game. Repeating the update gives

$ 1 / phi_n^2 = 1 / phi_0^2 + n a. $

Here $phi_n$ is the deviation after $n$ games, in Glicko units, before the floor becomes active.

*Proof.* The one-game update adds $a$ to the inverse squared deviation. After zero games the formula holds by definition. If it holds after $n$ games, the next update adds one more $a$, yielding the formula for $n+1$. Induction proves the claim. ∎

The scores never entered this proof. Under this matching rule, winning every game and losing every game produce the same uncertainty path, although their ratings differ greatly. Each game gives the same amount of information about a local comparison. The next opponent follows the player's changing rating, so this is not a sequence against one fixed person.

The color adjustment leaves the conclusion intact. White's and Black's expectations sum to one at equal ratings, and $E(1-E)$ is unchanged when $E$ is replaced by $1-E$. Replace $a$ by that common information term. The exact formula then applies until the deviation floor of 45 is reached.

#table(columns: (1fr, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Games played], [Deviation]), table.hline(),
 [0], [500], [1], [#settled.deviation_path.at(0)],
 [5], [#settled.deviation_path.at(4)], [9], [#settled.deviation_path.at(8)],
 [10], [#settled.deviation_path.at(9)], [20], [#settled.deviation_path.at(19)], table.hline())

The table reads the retained update results, including the color advantage. Game nine remains above 110. Game ten falls below it. The unadjusted formula also gives ten, but its numerical deviation is not exactly the color-adjusted value.

The crossing condition is strict. In the no-color formula, the first acceptable integer $n$ satisfies

$ n > ((c/110)^2 - (c/500)^2) / a. $

If the right side is an integer, that integer is still provisional. One more game is required. Against opponents with deviations 200 and 500, the recorded iteration requires fourteen and thirty-four games respectively. Ten is a consequence of the opponent assumptions, not a universal account age.

= How soon can the question mark return?

The preceding proof relies on zero elapsed time. Lichess also tracks a volatility $sigma$, which governs how quickly uncertainty returns during inactivity. With $t$ days since the last game, its live deviation, before bounds, obeys

$ d_("live")^2 = d^2 + 0.21436 t(c sigma)^2. $

The rating itself stays fixed during this wait. Uncertainty grows because the system allows strength to change while it receives no new evidence. The factor $c^2$ matters because volatility is stored on the Glicko scale.

In the retained calendar calculation, a new player draws once a day against an equally rated opponent with deviation 60, alternating colors from White. After the tenth draw the deviation is approximately 109.9197. During the following wait, with $h$ measured in hours, it is approximately

$ sqrt(109.9197^2 + 2.1742 h). $

Setting the squared expression equal to $110^2$ gives

$ h = (110^2 - 109.9197^2)/2.1742 approx 8.13. $

This example concerns the live deviation read by the pinned profile code. It does not assume that the browser instantly refreshes a mark already on screen. The formula describes when the rating is provisional on a fresh read.

The calendar program also enumerates all $3^10 = 59049$ ten-game win, draw, and loss records under the daily schedule. Every record first crosses below 110 on game ten. Return times range from 7.94 to 8.13 hours. Those are exhaustive extrema, not a confidence interval. No probabilities were assigned to the records.

With waiting, volatility changes after each game and influences the next wait. Different results can now produce different deviation paths. The earlier result-independence proof therefore cannot be transferred to daily play.

A useful approximation freezes volatility. Let $x$ be squared deviation in Glicko units immediately after a game, and let $v$ denote the variance added during a fixed wait. The next postgame variance is

$ F(x) = (x+v)/(1+a(x+v)). $

A positive fixed point satisfies $a x(x+v)=v$. Solving this quadratic gives the long-run postgame variance of the approximation. Before the next game the variance is $x+v$, so remaining nonprovisional throughout the wait is a stronger requirement than crossing just after a game.

The recorded frozen-volatility calculation with twenty-one-day gaps approaches deviation 105.84 after play and 110.91 before the next game. It therefore crosses twice per cycle. But freezing volatility can change the qualitative answer. With twenty-five-day gaps the approximation never crosses below 110, while the full update crosses on game 37 for an all-draw record. Volatility has fallen. This counterexample marks the approximation's limit rather than a recommended playing schedule.

= Removing the mark is not finding the strength

To ask about accuracy, the study gives a simulated player a fixed strength $R$ and makes opponents' true strengths equal their current model ratings $r_o$. Decisive results are drawn with probability

$ p(R,r_o)=1/(1+10^((r_o-R)/400)). $

This is the result-generating model, distinct from the Glicko expected-score formula used to update ratings. The base model excludes draws and strength changes. A new player still starts at 1500, even if $R$ is far away.

For twenty games, all $2^20$ win/loss records can be evaluated. Starting from one state of probability one, a state at rating $r$ branches into a win and a loss, weighted by $p(R,r)$ and $1-p(R,r)$. Apply the appropriate rating update to each child. Repeating this construction gives the exact finite distribution under the stated model, up to floating-point evaluation.

*Why the weights are valid.* At each node the two conditional probabilities sum to one. Multiplication along a path gives its joint probability by the chain rule. Distinct result records partition the possible histories. Summing weights of endpoints within 100 of $R$ therefore gives the desired probability. Counting records equally would be wrong, since their opponents and conditional win chances differ.

#table(columns: (1fr, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Fixed strength], [Within 100 at game 20]), table.hline(),
 ..("800", "1100", "1500", "1900", "2300").map(k => (
 [#k], [#calc.round(100 * settled.exact.at(k).at("20").within_100, digits: 1)%]
 )).flatten(), table.hline())

All five players have lost the question mark by game ten in this model. Yet their chances of being within 100 differ substantially even at game twenty. Deviation measures the update system's uncertainty under its assumptions. It is not a certificate of closeness to an independently known strength.

The observed newcomer comparison has an additional limitation. Of 18,285 apparent newcomers in the retained files, 963 had thirty consecutive recorded games, and 960 had a usable inferred crossing. The reported median crossing at game eleven describes those 960. Opponent deviations are absent from the public records and were assumed to be 60 in the inversion. Short records do not show that their players failed to settle.

For 323 selected players with more than sixty games, about 70% had their game-twenty rating within 100 of their game-sixty-one rating. The Wilson interval was 65% to 75%. The matched simulation gave about 84%. Game sixty-one is another noisy rating, not true strength. The simulated comparison also uses its own game-sixty-one rating, so reference noise was already included on both sides. Changing strength, selection, and mismatched assumptions remain possible explanations for the gap.

= Can moves provide a better estimate?

A result compresses a game into a win, draw, or loss. A move model can instead ask which rating makes the moves most plausible. The archived study uses Maia3-5M, a human-move model trained on Lichess blitz. Let $m_i$ be the observed move at position and history $H_i$, and let $q(m_i|H_i,R)$ be the model probability at a candidate rating $R$, with the remaining model inputs held as specified by the estimator.

The move likelihood and a posterior over a finite rating grid have the form

$ L(R)= product_i q(m_i|H_i,R), $
$ P(R | "moves") = (L(R) pi(R)) / (sum_u L(u) pi(u)). $

The function $pi$ supplies prior weights. A flat prior assigns equal weight to each grid point. The denominator normalizes the weights to sum to one. This formula does not guarantee that the model describes actual players at those ratings.

For example, suppose a move has probability 0.8 at each of two candidate ratings. Its likelihood ratio is one, so it cannot distinguish them, however strong the move looks. A second move with probabilities 0.4 and 0.2 doubles the odds in favor of the first rating. Evidence comes from how probabilities differ across ratings, not simply from selecting a good move.

A third move may repeat the same kind of evidence. Multiplying conditional probabilities is valid for a correct joint model, but an imperfect move model can still produce overly sharp game-level evidence. Dependence omitted from its inputs and errors in its probabilities can both matter. The retained pilot could not separate those causes.

One repair is *tempering*, replacing $L$ by $L^tau$ with $0<tau<1$. For equal priors, a likelihood ratio of 16 becomes 4 when $tau=1/2$. The evidence still favors the same candidate but less strongly. This is an explicit calibration device, not a new batch of observations.

*Proposition.* With a flat positive prior and positive likelihoods, tempering preserves every likelihood maximizer.

*Proof.* Raising positive numbers to a positive power preserves their order. Multiplying by a common prior weight and dividing by a common normalizer also preserves their order. Thus the largest posterior weights occur at the same grid points. ∎

The posterior mean can nevertheless change, especially near grid boundaries. Tempering is therefore not guaranteed to preserve point-estimate accuracy. It chiefly addresses how much confidence the likelihood deserves.

= Calibration asks a different question from error

An interval with nominal probability 95% is calibrated on a specified population when it contains its target about 95% of the time. In this study the target is the recorded rating, not a directly measured latent strength. Calibration depends on the population and sampling rule.

The retained test uses 1,000 player-games from 500 August 2025 games, balanced across five rating bands. The repairs were selected on a separate September pilot. The plan was committed, though not merged before the work. The table reads the held-out results directly from the stored output.

The original method is F0. The tempered method F2 uses $tau = 0.56$. The map-plus-tempering method F7 uses $tau = 0.68$ and evaluates the likelihood at $h(R)$ instead of $R$. These fitted constants are retained in the #link("https://github.com/arclabs561/games/blob/main/chess_ratings/results/calibration-fit.json")[archived fit, including all map knots]. The map $h$ is piecewise linear through those knots, with slope one beyond either end. Its knots match recorded-rating bins to the model ratings that maximize pooled pilot likelihood, constrained to increase. F2 and F7 use a 400–3000 grid, while F0 uses 600–2600, all at 100-point spacing. Thus the F0-to-F2 comparison includes the grid change as well as tempering.

#let arms = calibration.secondary.arms
#table(columns: (1fr, 1fr, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Method], [95% coverage], [Mean absolute error]), table.hline(),
 [Original], [#dec(100 * arms.F0.all.coverage)%], [#dec(arms.F0.all.mae)],
 [Tempered + wider grid], [#dec(100 * arms.F2.all.coverage)%], [#dec(arms.F2.all.mae)],
 [Map + temper], [#dec(100 * arms.F7.all.coverage)%], [#dec(arms.F7.all.mae)], table.hline())

The selected combination of tempering and a wider grid raises coverage from 88.9% to 96.7%, while mean absolute error rises from about 189 to 205 rating points. Its median interval width grows from about 728 to 1,033 points. Better coverage here costs precision and does not improve the central estimate.

The separately specified F7 map-plus-tempering arm addresses scale bias. Below 1400, its mean error falls from about +166 to +88 points. The paired bootstrap interval for the reduction is about 74 to 82 points, resampling games. Residual positive bias remains. Correcting the direction of an average error and making uncertainty credible are different achievements.

The published Wilson coverage intervals are player-level intervals, even though the two player-games from one game are linked. They should not be read as fully accounting for within-game dependence. The retained report does not supply a game-level bootstrap interval for the coverage gain. Nor does balanced sampling across rating bands reproduce the site's overall player distribution. A prior fitted to the population can improve average error while pulling rare low and high ratings toward the middle.

A useful estimate should name its target, population, error measure, and uncertainty check. A bare rating guessed from one impressive game does none of those things. The same discipline applies to the site's question mark. A cutoff in an uncertainty variable answers a precise administrative question, while accuracy requires external comparison and assumptions about changing strength.

= Checks, sources, and questions to try

The formulas follow #link("https://www.glicko.net/glicko/glicko2.pdf")[Mark Glickman's worked Glicko-2 example]. Site-specific constants and behavior refer to the pinned #link("https://github.com/lichess-org/lila/tree/63ce123/modules/rating")[Lichess rating implementation] and #link("https://github.com/lichess-org/scalachess/tree/176d2f7/rating")[scalachess rating code]. They describe those versions, not a promise about every future deployment.

The repository's #link("https://github.com/arclabs561/games/blob/main/chess_ratings/glicko.py")[single-game port] checks against Glickman's example and scalachess test vectors. The #link("https://github.com/arclabs561/games/blob/main/chess_ratings/settle.py")[settling calculation] compares the endpoint distribution with brute-force replay for up to eight games. The #link("https://github.com/arclabs561/games/blob/main/chess_ratings/results/calendar.md")[calendar report] records the exhaustive daily schedules and the frozen-volatility counterexample. The exact-gain table in this paper is computed in the source, with assertions checking the cutoff distinctions.

Move-model attribution belongs to Monroe, Eilender, Chalmers, Tang, and Anderson's #link("https://proceedings.iclr.cc/paper_files/paper/2026/file/3d167db04a90885ad5208fe8b273668b-Paper-Conference.pdf")[Chessformer study]. The #link("https://github.com/arclabs561/games/blob/main/chess_ratings/results/calibration-plan.md")[calibration plan] and #link("https://github.com/arclabs561/games/blob/main/chess_ratings/results/calibration.md")[pilot diagnosis] distinguish exploratory repairs from the held-out test. The paper uses retained aggregates and no newly run model experiment. Lichess game exports are CC0. Model code and weights have separate licensing conditions, recorded in the study README.

*Exercise 1.* At equal ratings without color advantage, show that doubling an opponent's deviation does not halve the information per game. Hint, square the discount formula. The ratio is $(1+z)/(1+4z)$, where $z=3(d_o/c)^2/pi^2$. It depends on the starting deviation and approaches one quarter only as $z$ grows without bound.

*Exercise 2.* Suppose the postgame deviation is 109 and inactivity adds two squared rating points per hour. When does provisional status return? The answer is $(110^2-109^2)/2=109.5$ hours. The calculation uses added variance, not an added two deviation points per hour.

*Exercise 3.* Two rating candidates have likelihood ratio nine and equal priors. Temper with $tau=1/2$. The odds become three to one, so the favored candidate has posterior probability $3/4$, rather than $9/10$. The favored rating stays the same while certainty changes.

*Open question.* How much of the observed settling gap comes from improving players, and how much from experienced players opening new accounts? A useful next analysis would separate histories by early results and later ratings, retain the same selection criteria, and compare several minimum record lengths. Public rating changes alone cannot recover all of the missing uncertainty state. Any answer must preserve that limit.
