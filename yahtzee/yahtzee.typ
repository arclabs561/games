#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "The score you need changes the dice you keep", game: "Yahtzee")

#let field = json("results/field.json")
#let targets = json("results/target.json")
#let six = field.keeps.find(x => x.keep == (6,))
#let ones = field.keeps.find(x => x.keep == (1,1,1,1))
#assert(six.posted_score.wins.at("252") == 310)
#assert(six.posted_score.wins.at("253") == 206)
#assert(six.posted_score.ties_at_253 == 104)
#assert(field.keeps.len() == 10)
#let pct(x) = str(calc.round(100*x, digits: 2)) + "%"

Your opponent has finished on 252. Your Yahtzee card holds 230 points, including 50 in the Yahtzee box. Only Chance remains open. With one reroll left, your dice show *1 1 1 1 6*. Keep the four ones for a possible extra Yahtzee, or keep the six for a better sum?

To win outright, keep the six. But your opponent checks the addition and corrects the total to 253. Now keep the four ones. One point changes the best move, even though it changes neither your dice nor your scorecard.

A visible score gives you a target. An unseen opponent gives you a distribution of targets. How should either of those change what you keep?

= The rules that matter

In Yahtzee, five fair six-sided dice are rolled on each of thirteen turns. After the first roll, a player may keep any subset and reroll the rest, twice at most. Kept dice may be reconsidered on the next roll. The turn ends by filling one unused box, possibly with zero. The upper boxes score the sum of a specified face. An upper subtotal of at least 63 earns 35 extra points. Lower boxes reward matching groups, straights, a full house, five of a kind, or simply the sum in Chance.

A first Yahtzee scores 50 in its box. If that box already contains 50, a later five of a kind earns a 100-point bonus. If the box contains zero, the bonus is unavailable. Extra Yahtzees also interact with the Joker rule and the availability of the matching upper box. Those placement restrictions matter in a whole-game solver. They do not complicate this last-turn example because all boxes except Chance are already filled. Chance still scores the sum of the dice.

These are the #link("https://www.hasbro.com/common/instruct/40958.pdf")[Hasbro rules] implemented by the repository. A variant with a different extra-Yahtzee bonus can change the recommendations. Nor is 230 an arbitrary unreachable premise. The repository's field tests construct a legal card with precisely this total and a live Yahtzee bonus.

The last-turn choice has ten distinct keeps. One may keep zero through four ones, independently of whether one keeps the six. Individual dice with the same face are interchangeable. Keeping all five represents stopping. Thus a comparison of two attractive keeps can be checked against the complete legal action set.

= The 104 rolls that change sides

Keeping the six leaves four dice to roll. Write their sum as $R$. Unless all four become sixes, the final score is $236+R$. Four sixes instead give $230+30+100=360$. To beat 252, the ordinary sum needs $R >= 17$. To beat 253, it needs $R >= 18$. The bonus outcome already passes both thresholds.

There are $6^4=1296$ equally likely ordered rolls. The following counts put both keeps over this common denominator. With four ones kept, each face of the one rerolled die represents 216 of these equally weighted outcomes.

#table(columns: (1fr,1fr,1fr), stroke:none, inset:6pt,
 table.hline(),table.header([Opponent],[Keep six],[Keep four ones]),table.hline(),
 [252],[310],[216], [253],[206],[216], [335],[1],[0],table.hline())

*Table 1.* Numbers of outright wins per 1,296 outcomes. The saved enumeration checks all ten keeps and gives these winning keeps as unique optima, rather than merely the better of two candidates.

The difference between 310 and 206 can be checked by hand. Replace each rerolled value $x$ by $7-x$. A sum of 17 becomes a sum of 11. Without an upper bound on a positive die value, the number of ordered positive quadruples summing to 11 is $binom(10,3)=120$. If a specified die is at least seven, subtract six from it. There are $binom(4,3)=4$ resulting positive quadruples. There are four choices of that die, and two dice cannot both exceed six at total 11. Therefore the number is

$ binom(10,3)-4 binom(4,3)=104. $

The same reflection counts sums at least 17 by counting sums at most 11. Introduce a nonnegative slack variable for the unused part of the allowance. Before enforcing the die cap there are $binom(11,4)=330$ possibilities. A specified die exceeds six in $binom(5,4)=5$ cases. Subtracting the four exclusions gives $330-20=310$. Removing the 104 boundary rolls leaves 206.

Keeping four ones has a simpler distribution. A one completes a Yahtzee and finishes on 335. The other five faces finish on 236 through 240, one score per face. Thus the outright win probability against either 252 or 253 is $1/6=216/1296$. At 253 this beats the six by only $10/1296$, about 0.77 percentage points.

#block(breakable: false)[
A tie convention is part of the problem. Give ties half a win and the six's value at 253 becomes

$ (206 + 104/2)/1296 = 258/1296. $
]

That exceeds $216/1296$, restoring the six. Against 335, however, the four ones can only tie on their successful roll. For an outright win, the six can still reach 360 with probability $1/1296$. A large target does not imply that any visibly matching group is worth keeping.

= An unseen opponent is a distribution

Suppose the opponent has not revealed a final score. Let $X$ be that score, with a known distribution, and let $S$ be your own final score. Define $q(s)=Pr(X<s)$. The strict inequality encodes outright victory. If your keep produces score $s$ with probability $p(s)$, its winning chance is

$ sum_s p(s) q(s). $

This expression first evaluates each possible final score against the opponent, then averages over your dice. It does not compare average scores. Independence is needed here. Your dice and the opponent's score must be independent under the stated strategies and information.

For the example, use the saved distribution of an opponent who plays every decision to maximize expected final score. The computation gives the following values from the legal 230-point state.

#table(columns:(1fr,1fr,1fr),stroke:none,inset:6pt,
 table.hline(),table.header([Opponents],[Keep six],[Keep four ones]),table.hline(),
 [One],[#pct(six.strict_win.at("1"))],[#pct(ones.strict_win.at("1"))],
 [Three],[#pct(six.strict_win.at("3"))],[#pct(ones.strict_win.at("3"))],
 [Nine],[#pct(six.strict_win.at("9"))],[#pct(ones.strict_win.at("9"))],table.hline())

*Table 2.* Outright victory against every opponent. Opponents are independent, use the same fixed strategy, and do not react to the player's card. All ten keeps were evaluated.

With one opponent the six is best. Yet keeping four ones has the larger expected final score. Its mean is

$ (335+236+237+238+239+240)/6 = 1525/6. $

This is about 254.17. Keeping the six has ordinary mean $230+6+4(3.5)=250$, plus the bonus contribution $100/1296$, for about 250.08. The higher mean loses this particular comparison of winning chances. The low outcomes and the isolated high outcome matter separately.

For $m$ independent opponents with this same distribution, a score of $s$ wins outright with probability $q(s)^m$. The keep's value becomes

$ sum_s p(s) q(s)^m. $

For example, a score with a one-half chance of beating one opponent has a one-in-512 chance of beating nine. A moderately good score rapidly loses tournament value. The rare score of 335 retains much more of its value, which explains the switch to four ones against three or nine opponents.

The exponent belongs inside the average. Raising the one-opponent winning probability to the ninth power would average over your score first. That would implicitly redraw your own score separately against each opponent. In the actual game, everyone competes against the same realization of your score.

If opponents have different independent distributions, replace the power by the product of their separate probabilities of falling below $s$. Correlated opponents require their joint distribution. If opponents adapt their play to visible cards, their final distributions are no longer a fixed external input. These are distinct models, not small numerical corrections.

= One recurrence, several objectives

A strategy tells the player what to do at every information state. To optimize a strategy, start with a utility $u(s)$ assigned to final score $s$. Maximizing the mean uses $u(s)=s$. Reaching target $T$ uses a utility of one when $s>=T$ and zero otherwise. Beating a posted score $b$ uses target $T=b+1$. Against the independent hidden field, use $u(s)=q(s)^m$.

Let $V(z)$ be the best expected terminal utility from state $z$. At a decision with legal actions $a$, successor states $z'$, and transition probabilities $P(z'|z,a)$, backward induction uses

$ V(z)=max_a sum_(z') P(z'|z,a)V(z'). $

At a finished card, set $V(z)=u(s)$. At a scoring decision, each action fills a legal open box and updates the card. At a reroll decision, each action chooses a submultiset of the current dice. The probabilities average over the dice that were not kept.

*Why backward induction is optimal.* There is a finite number of decisions remaining. At a finished card the assigned utility is the objective itself. Suppose all successor values are optimal. Conditional on choosing one action now, their probability-weighted average is the best attainable value after that action, because the player can select an optimal continuation separately after each observed outcome. Taking the largest action value is therefore optimal at the present state. Induction from the last decision proves the initial value. Randomizing between actions cannot improve the maximum because a weighted average of action values cannot exceed their largest value.

The expectation is taken before the next observed outcome, while continuation decisions are made afterward. Reversing that order would grant advance knowledge of the dice. The same concern will reappear when targets are optimized separately.

For mean optimization, the score already banked adds the same constant to every choice. It can be omitted from the continuation state. Between turns the solver retains the filled boxes, the upper subtotal capped at 63, and whether the Yahtzee box holds 50. The cap preserves every future upper-bonus decision. The live-bonus flag distinguishes cards that would otherwise look identical.

For a target objective, banked points cannot simply disappear. The solver instead records the number of points still needed. Awarding $r$ points changes that target from $t$ to $t-r$. On an empty remainder of the card, the success value is one exactly when $t<=0$. Arrays of these values allow one traversal to solve many targets, with a potentially different best action at each target.

Dice symmetry reduces arithmetic without changing the policy space. A roll is a vector of six nonnegative face counts summing to five. There are $binom(10,5)=252$ such multisets. A reroll of $n$ dice yielding counts $c_1,...,c_6$ has probability

$ n! / (c_1! c_2! c_3! c_4! c_5! c_6!) 6^(-n). $

The multinomial coefficient counts the ordered rolls represented by that multiset. Treating the 252 multisets as equally likely would be wrong. Five ones has only one ordering, while five distinct faces has 120.

= The best curve is not a player

For a fixed strategy $pi$, write $H_pi (T)=Pr_pi (S>=T)$. Now define $H^*(T)$ as the largest such probability over strategies. This upper envelope answers a legitimate question at each target. It need not be the distribution of a single optimal player.

Consider a final Chance turn with five fours showing, one reroll left, and the Yahtzee box scored zero. Subtract the points already banked from each target. To get twenty more points from Chance, stop. Success is certain. Any action that rerolls at least one die has positive probability of rolling only ones and falling below twenty. Therefore every strategy guaranteeing twenty must stop.

To obtain twenty-one, stopping fails. Rerolling one die succeeds on five or six, with probability one third. The finite comparison below checks the other possibilities. Only the number of dice rerolled matters because all five current dice are fours.

#let counts = {
  let dist = (1,)
  let wins = (0,)
  for n in range(1,6) {
    dist = range(6*n+1).map(s => {
      range(1,7).map(d => if s >= d and s - d < dist.len() {dist.at(s - d)} else {0}).sum()
    })
    wins.push(dist.slice(4*n+1).sum())
    assert(dist.sum() == calc.pow(6,n))
  }
  assert(wins == (0,2,10,56,310,1722))
  wins
}
#table(columns:(1fr,1fr,1fr),stroke:none,inset:6pt,
 table.hline(),table.header([Dice rerolled],[Winning rolls],[All rolls]),table.hline(),
 ..range(6).map(n => ([#n],[#counts.at(n)],[#calc.pow(6,n)])).flatten(),table.hline())

*Table 3.* Reaching twenty-one from five fours with no bonus. A reroll of $n$ dice must total at least $4n+1$. Ordered outcomes are counted, so the columns have different denominators.

Rerolling one die is best, but now the probability of reaching twenty is only one half, from a new die of four, five or six. No strategy can achieve both the best chance at twenty and the best chance at twenty-one. Mixing the two actions cannot restore certainty at twenty unless all weight is placed on stopping, which loses the chance at twenty-one.

There is also a whole-game test. For every nonnegative integer score $S$,

$ S = sum_(T=1)^infinity bold(1)[S>=T]. $

For a particular score, the sum contains exactly that many ones. Averaging this identity gives the tail-sum formula

$ E_pi[S]=sum_(T=1)^infinity H_pi (T). $

The finite score bound makes exchanging expectation and summation harmless here. Since each fixed strategy lies below the envelope,

$ max_pi E_pi[S] <= sum_(T=1)^infinity H^*(T). $

The right side gives the player a different strategy for each summand. Equality is not promised. In the repository's full-game computation it is about #calc.round(targets.mean_of_best_chances,digits:4), while the best expected score is about 254.5896. This strict numerical gap rules out a single player with the envelope as its tail distribution, independently of the small Chance example.

= How much does a target change the answer?

The retained whole-game results give the following comparison. Each row of the middle column has its own strategy. The last column uses one policy optimized for the mean throughout.

#table(columns:(1fr,1fr,1fr),stroke:none,inset:6pt,
 table.hline(),table.header([Target],[Best chance],[Mean policy]),table.hline(),
 ..targets.targets.map(r => ([#r.target],[#pct(r.best)],[#pct(r.optimal)])).flatten(),table.hline())

*Table 4.* Probability of reaching at least the target. These are finite dynamic-program calculations in double precision, not estimates from sampled games.

At 250, the distinction buys about six percentage points of success. At 500, the absolute improvement is much smaller, though the relative improvement is substantial. The action that attains one point on the curve may miss another, as it did with the five fours.

An observed opponent's final score supplies precisely such a target. A hidden opponent instead supplies a distribution of targets. The best action for that mixture need not be the action for the opponent's mean or median. Table 2 makes the same point about a field size.

= Evidence, limits, and a check to try

The reproducibility record distinguishes small exhaustive checks from the retained full-game computations. #link("https://github.com/arclabs561/games/blob/main/yahtzee/field.py")[The field calculation] enumerates every legal keep in the opening position. Its #link("https://github.com/arclabs561/games/blob/main/yahtzee/results/field.json")[saved results] provide the values in Table 2. Independent ordered-dice tests verify the counts, the strict opponent distribution, and the legal 230-point card. The target tests compare small games against plain recursion and check the five-fours counterexample. No new full-game search is needed to check the opening argument.

#link("https://github.com/arclabs561/games/blob/main/yahtzee/results/target.json")[The target results] supply Table 4 and the envelope sum. #link("https://github.com/arclabs561/games/blob/main/yahtzee/results/method.md")[The method note] describes state compression, independent small-game checks and the distinction between exhaustive computation and exact rational arithmetic. The full-size programs use floating point. Their numerical conclusions presuppose correct rules and transitions.

The whole-game method builds on J. Glenn's #link("https://www.cs.loyola.edu/~jglenn/research/optimal_yahtzee.pdf")[optimal-Yahtzee technical report] and the target approach of J. Pawlewicz's #link("https://doi.org/10.1007/978-3-642-17928-0_23")[Nearly Optimal Computer Play in Multi-player Yahtzee]. Pawlewicz's slides report an envelope sum of 264.449, differing from the retained result here by about 0.029. That discrepancy remains unresolved. Matching an intermediate state or comparing rule implementations would be more informative than inferring its cause from rounded headline values.

The independent-field objective also appears in #link("https://ala2019.vub.ac.be/papers/ALA2019_paper_19.pdf")[Perkins's Optimal Risk in Multiagent Blind Tournaments]. His Yahtzee variant uses a 50-point extra bonus. This paper's example uses 100 points, so the numerical recommendations cannot be transferred unchanged.

*Exercise.* Against the posted score 253, give a tie credit $c$, between zero and one. At what value of $c$ do the six and the four ones have equal utility? Verify the result from Table 1 before consulting the answer.

The equality is $206+104c=216$, giving $c=5/52$. Can any of the other eight keeps win for some choice of $c$ between zero and one?

Give those eight keeps full credit for ties. Even then, the best of them, rerolling all five dice, scores only $(461+305)/7776=766/7776$. Keeping four ones scores $1/6=1296/7776$ even with no credit for ties. So none of the eight can catch up.

#let others = field.keeps.filter(r => r.keep != six.keep and r.keep != ones.keep)
#assert.eq(others.len(), 8)
#for r in others {
  let p = r.posted_score
  assert((p.wins.at("253") + p.ties_at_253) * 7776 <= 766 * p.outcomes)
}
#let none-kept = others.find(r => r.keep.len() == 0).posted_score
#assert.eq((none-kept.wins.at("253"), none-kept.ties_at_253, none-kept.outcomes), (461,305,7776))
Keep the four ones below $5/52$ and the six above it. At exactly $5/52$, either is optimal.
