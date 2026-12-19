#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "What is one more guess worth?", game: "Codenames")

A clue can improve its expected score and make its team less likely to win. A clue can work with one partner and fail with another. Even the rule “stop increasing the count as soon as the score falls” needs a condition on who is guessing. These are three different problems, although each can look like a search for the best clue.

Start with a constructed position. Both teams have four words left. A safe clue finds one word. A risky clue finds two with probability $3/4$, or finds one of ours followed by one of theirs with probability $1/4$. After this turn, each side finds two words on every turn, or finishes if fewer remain. The opponent moves next. The safe clue loses. The risky clue wins with probability $3/4$.

Now give both teams five words instead. Nothing about either clue changes. The safe clue wins and the risky clue still wins with probability $3/4$. A score that rewards our words and penalizes theirs cannot notice this reversal unless it also represents the race.

This paper develops an exact model of a turn, proves two useful decision rules, and then separates their conclusions from the evidence about model partners and human guesses. The exact calculations describe a specified listener. Whether that listener describes your teammate is an empirical question.

= The game and the modeled turn

In Codenames, twenty-five word cards lie between two teams. Each spymaster sees a secret key identifying team words, opponent words, neutral words, and one assassin. Teammates see only the words. The spymaster supplies a clue and a number. A correct guess permits another guess. An incorrect guess ends the turn. Choosing the assassin loses the game. A team wins when all its words are revealed.

The #link("https://czechgames.com/en/codenames/")[Czech Games Edition rules] allow the team to stop after a correct guess and ordinarily permit one more guess than the stated number. The experiments considered here use a simpler turn. The listener makes up to the stated number of guesses, stopping at the first wrong word. Embedding listeners do not voluntarily stop earlier. Zero and unlimited clues are omitted. A simulated opening board has nine team words, eight opponent words, seven neutral words, and one assassin. Only one team plays in the main turn evaluations.

The experiments also distinguish a mechanical clue filter from printed legality. A substring filter forbids a clue if it contains a board word or is contained in one. This can reject LAND when ENGLAND is present, although the printed rule permits that relation. It can miss a forbidden inflection. A mathematical optimum over the filtered vocabulary need not be an admissible clue at your table.

For a concrete board, consider the recorded clue *planetary, three*. EARTH, MOON, BALL, CAMERA, and ROSE are team words. COFFEE is the assassin. These six words do not determine the answer. Nineteen other cards compete for attention. The #link("https://github.com/arclabs561/games/blob/main/codenames/results/diagnostics/cases/c10-015.md")[recorded diagnostic case] supplies the full board.

The potion listener expects to find 1.87 team words with *planetary, two* and 2.25 with *planetary, three*. The assassin probability rises from 1.0% to 5.5%. With an assassin cost of nine points, that increase alone costs about $9 times 0.045 = 0.405$ points. The extra 0.38 expected team words does not pay that bill. These are rounded outputs of a model on one selected board, not frequencies measured from human play.

= Calculating a turn exactly

Assign each unrevealed word $i$ a positive weight $w_i$. A Luce listener chooses a word with probability proportional to its weight among the words still available. After a correct pick, remove that word and use the same weights on the rest. A common construction sets the weight to the exponential of clue–word similarity divided by a temperature. The temperature controls how concentrated the choices are. None of this says that weights are probabilities before normalization.

Consider a small, constructed remaining board. Two team words have weights 3 and 1. One assassin has weight 1. There are no other cards. Give the assassin a fixed cost of two. At count one, the expected reward is

$ R(1) = 4/5 - 2 dot 1/5 = 2/5. $

At count two, both team words are found with probability

$ (3/5)(1/2) + (1/5)(3/4) = 9/20. $

The second pick is the first assassin pick with probability

$ (3/5)(1/2) + (1/5)(1/4) = 7/20. $

Consequently the extra guess changes the score by $9/20 - 2 dot 7/20 = -1/4$. The count-two value is $3/20$. Asking for one is better even though the second guess produces nearly half an expected team word. Counting only correct words hides the reason.

#assert(4/5 - 2/5 == 2/5)
#assert(calc.abs((4/5 - 2/5) + 9/20 - 2*7/20 - 3/20) < 0.000001)

For the general calculation, let $T$ be the set of team words and $W$ the sum of all word weights. For a subset $S$ of team words, write $W(S)$ for its weight sum. Define $p(S)$ as the probability that the first $|S|$ picks are exactly the members of $S$, in any order. Then

$ p(emptyset) = 1, $
$ p(S) = sum_(x in S) p(S without {x}) w_x / (W - W(S without {x})). $

*Proof.* Partition the event by its final pick $x$. The earlier picks must be exactly the other members of $S$. Their probability is the smaller-set term. Conditional on those picks, the denominator is the total weight remaining and the numerator is the weight of $x$. Different final picks are disjoint events. Adding their probabilities proves the recurrence.

For each positive integer $j$, let $q_j$ be the probability that the first $j$ guesses are all team words. Let $f_(a,j)$ be the probability that guess $j$ is the first wrong guess and has kind $a$, where the kinds are opponent, neutral, and assassin. If $W_a$ is the total weight of kind $a$, then

$ q_j = sum_(S subset.eq T, |S|=j) p(S), $
$ f_(a,j) = sum_(S subset.eq T, |S|=j-1) p(S) W_a / (W-W(S)). $

The expected number of correct picks up to count $n$ is $sum_(j=1)^n q_j$. This is the tail-sum identity. A realized run with $k$ correct guesses contributes one to exactly the first $k$ indicators. Taking expectations gives the identity without an independence assumption.

For fixed nonnegative wrong-word costs $c_a$, the expected turn value is

$ R(n) = sum_(j=1)^n (q_j - sum_a c_a f_(a,j)). $

The implementation uses costs one for an opponent word, zero for a neutral word, and the number of team words remaining at the start of the evaluated turn for the assassin. The fixed cost is a scoring convention. It is not an exact conversion from losing a game to points.

A neutral word has zero direct penalty but is not harmless. It ends the turn and prevents later successes. That loss already enters through the smaller probabilities $q_j$. Adding another arbitrary penalty for the lost guesses would count some consequences twice.

The recurrence keeps subsets instead of all orders. With nine team words and counts through four, it visits $1+9+36+84+126=256$ subsets. Each subset collects many orders. The reduction is exact because, under this listener, future choice probabilities depend on the remaining words and not on the order in which the removed words were found.

#assert(1+9+36+84+126 == 256)

= What a higher assassin cost can change

Suppose that the clue and the listener stay fixed, but the assassin cost $c$ changes. Write $B(n)$ for the probability of touching the assassin within $n$ guesses, and $A(n)$ for the expected value excluding that penalty. Then

$ R_c(n) = A(n) - c B(n). $

*Proposition.* On a fixed finite set of allowed counts, the largest maximizing count cannot increase when the assassin cost increases.

*Proof.* For counts $v>u$, the probability difference $B(v)-B(u)$ is nonnegative. Allowing extra guesses cannot erase an assassin pick that would already have occurred. Thus

$ R_c(v)-R_c(u) = A(v)-A(u)-c(B(v)-B(u)) $

is nonincreasing in $c$. Suppose that the largest optimum at a higher cost were $v$, larger than the largest optimum $u$ at a lower cost. At the higher cost, $v$ weakly beats $u$. The displayed difference says that $v$ also weakly beats $u$ at the lower cost. Since $u$ is already optimal there, $v$ must tie it, contradicting the choice of the largest optimum. This argument includes ties.

This is a simple instance of monotone comparative statics, associated with Topkis. It needs no Luce assumption. It needs the same underlying guess process as the count varies. A person who interprets “three” differently from “two” can violate that premise. The proposition also does not compare different clues. A safer clue might support a larger number even when the assassin becomes more costly.

= When stopping at the first decline is justified

A narrower question concerns searching counts for one clue. Can its value fall at two and recover at three? For one Luce listener with fixed positive weights and fixed costs, the repository's #link("https://github.com/arclabs561/games/blob/main/codenames/results/single-peak.md")[single-peak proof] shows that it cannot. The result concerns expected turn value as a function of the announced limit. It is not a rule about when a human should stop during a turn.

A fully elementary special case shows the mechanism. Suppose that all $m$ team words have the same weight $w>0$. Let $B>0$ be the total wrong-word weight and let $D=sum_a c_a W_a$ be its cost-weighted sum. Conditional on having made $k$ correct picks, the remaining team weight is $(m-k)w$. Raising the limit from $k$ to $k+1$ changes the value by

$ R(k+1)-R(k) = q_k ((m-k)w-D)/((m-k)w+B), $

where $q_0=1$. The probability of reaching that next guess is $q_k$. Once it is reached, success earns one and the wrong outcomes incur the costs in $D$. This proves the formula. Its denominator and $q_k$ are positive. Its numerator strictly decreases with $k$, so the increments change sign at most once. There is one maximum or two adjacent tied maxima, allowing count zero for this mathematical statement.

For three equal team weights of one and an assassin of weight one and cost one, $q_1=3/4$, $q_2=1/2$, and $q_3=1/4$. The three increments are $1/2$, $1/4$, and zero. Values at counts one, two, and three are $1/2$, $3/4$, and $3/4$. The tie is real, not a rounding artifact.

Unequal weights make the proof harder. It is insufficient to say that every successful pick removes weight. Runs surviving to different depths are different populations of runs. The general proof represents Luce sampling by independent exponential clocks, each with rate equal to the word's weight. It compares the expected team weight remaining when the first wrong clock arrives after exactly $k$ successes. A weighted-subset argument shows that this conditional remaining weight decreases with $k$. That result supplies the decreasing sign term that equal weights gave directly. The linked proof supplies the subset lemma and its conditioning steps. The elementary proof here does not substitute for them.

= Uncertainty about a partner changes the shape

Now suppose that the listener itself is uncertain. There are three team words and one assassin of weight one and cost three. Partner A assigns team weights $(100,0.001,0.001)$. Partner B assigns $(100,100,100)$. These are artificial weights chosen to expose a failure, not estimates of human behavior.

#let odds(ws, count) = {
  let rec(left, k) = {
    if k == 0 { return 0.0 }
    let total = left.sum() + 1
    let value = -3.0 / total
    for i in range(left.len()) {
      let rest = left.enumerate().filter(pair => pair.at(0) != i).map(pair => pair.at(1))
      value += left.at(i)/total * (1 + rec(rest, k - 1))
    }
    value
  }
  rec(ws, count)
}
#let aa = range(1,4).map(n => odds((100.0,0.001,0.001),n))
#let bb = range(1,4).map(n => odds((100.0,100.0,100.0),n))
#let mix = range(3).map(i => (aa.at(i)+2*bb.at(i))/3)
#assert(mix.at(1) < mix.at(0) and mix.at(2) > mix.at(0))
#let dec(x) = str(calc.round(x, digits: 3))

Values computed by enumerating the possible correct prefixes are shown below. The last row gives A probability one third and B probability two thirds.

#table(columns:(1fr,auto,auto,auto), stroke:none, inset:5pt,
 table.hline(), table.header([Partner],[One],[Two],[Three]), table.hline(),
 [A], ..aa.map(x => [#dec(x)]),
 [B], ..bb.map(x => [#dec(x)]),
 [Mixture], ..mix.map(x => [#dec(x)]), table.hline())

The mixture falls at two and rises to its best value at three. Stopping the count search at the first decline would select one and miss three.

Why? Partner A usually takes the obvious team word and then the assassin. The cost of that mistake is largely incurred by count two. Few A runs survive to the third guess. Partner B usually survives and collects another point. Later guesses are made by a different mix of surviving runs. Averaging single-peaked curves need not preserve a single peak.

This does not contradict the assassin-cost proposition. For this fixed mixture, increasing the assassin cost still cannot increase the largest best count. One claim varies cost. The other varies count at a fixed cost. They are different comparisons.

= A turn score is not a game value

Return to the opening race. The safe clue scores one. The risky clue has expected score

$ (3/4) dot 2 + (1/4) dot (1-1) = 3/2. $

Neither clue risks the assassin. The risky clue has a half-point advantage under the turn metric in both positions. The complete-game comparison is different.

#table(columns:(1fr,auto,auto),stroke:none,inset:5pt,
 table.hline(),table.header([Words left on each side],[Safe win chance],[Risky win chance]),table.hline(),
 [Four],[0],[3/4], [Five],[1],[3/4],table.hline())

After the safe clue from four, the counts are three for us and four for them. They take two, we take two, and they finish before our last word. From five, the counts become four and five. They take two, we take two, they take two, and we finish while they still need one.

After a successful risky clue, from either starting position we finish before the opponent. After its failed branch, the counts become three each or four each. With the opponent moving next, equal remaining counts lose under the assumed two-per-turn continuation.

More generally, if our remaining count is $a$ and theirs is $b$ after the clue, our number of future turns needed is $ceil(a/2)$ and theirs is $ceil(b/2)$. Because they move next, we win precisely when

$ ceil(a/2) < ceil(b/2). $

This ceiling function is the source of the reversal. Saving one word sometimes saves an entire turn and sometimes saves none. The construction follows #link("https://boardgames.stackexchange.com/questions/51555/if-you-have-two-words-left-to-link-as-spymaster-but-they-are-extremely-related")[Benjamin Cosman's discussion of clue risk and the race to finish]. Its probabilities and deterministic continuation are assumptions, not measured results.

An exact game value would include the opponent's remaining words, the future clues available, turn order, and beliefs about both teams. A tractable turn score can still guide a search. It should be validated against winning when the claim concerns winning.

= What the recorded experiments establish

The repository separates giving a useful clue from predicting a recorded human choice. These tasks share language but have different targets. Correctly predicting that a person picks an opponent word earns full prediction credit. Giving a clue that causes the same mistake earns a penalty.

In #link("https://github.com/arclabs561/games/blob/main/codenames/results/c3.md")[C3], training a clue giver with several word-vector partners improved its score against a held-out word-vector listener by 0.31 points per turn over training with a copy of itself. The reported 95% interval is 0.26 to 0.36. The design used 200 boards, two giver models, seven held-out partners, and five seeds, yielding seventy runs. The scores are exact expectations under the modeled listeners. Exact evaluation removes guessing noise within a board. It does not remove uncertainty about boards, training seeds, or the listener model.

A revealing exploratory comparison chose the clue with the highest probability of a correct first guess and always asked for one. Population training beat that rule by only 0.009 points per turn, with interval −0.016 to 0.034. The cautious rule recovered 97% of the measured gain over self-play, with interval 89% to 105%. This does not prove that training learned only caution. It shows that the principal score advantage did not distinguish training from this much simpler behavior on those boards.

The #link("https://github.com/arclabs561/games/blob/main/codenames/results/archived-followups.md")[C13 follow-up] changed the listeners. On the same 375 boards, population training gained 0.289 points with word-vector listeners and lost 0.170 with GPT and Llama. The reported interval for the latter difference is −0.275 to −0.059. Only two of the original fourteen tasks were replayed. On the 269 boards where every candidate passed the stricter legality check, the interval for the loss included zero. The result supports a listener-dependent reversal in the tested sample. It does not establish a universal disadvantage with language models or people.

A separate #link("https://github.com/arclabs561/games/blob/main/codenames/results/bench.md")[competition-bot check] used a score equal to turns taken on a win and 25 on a loss. Population training scored 1.24 higher, hence worse, than self-play, with interval 0.48 to 2.00. This is not a difference in average finishing time. Across three framework listeners on 200 boards, population training won 459 of 600 games and self-play won 435. Among their respective wins, mean finishing times were 11.3 and 8.8 turns. The population policy won more often but its successful games took longer. The check used one training seed and was exploratory. Changing the objective or the partner changes the question being answered.

Human prediction introduces another limit. In #link("https://github.com/arclabs561/games/blob/main/codenames/results/c4.md")[C4], gpt-oss-120b matched 358 of 551 single-word human picks, about 65%. Those turns came from 68 Codenames Duet games. Every test game shared a player with training games. The test games formed twenty groups connected by shared players. Resampling those groups widened the interval from 60.8–69.3% to 58.7–71.9%. Counting turns as independent evidence would overstate what was learned about unfamiliar people.

The dataset's board vocabulary contained only one hundred words. On 263 test turns exactly one available word had previously been picked for that clue in training. People selected it 231 times. An exploratory rule using the most popular available previous reply, with an embedding-model fallback, reached 71.4% agreement. Its advantage over GPT was uncertain under the player-group resampling. Familiar associations are predictive, but this setting cannot cleanly measure generalization to new players and new vocabularies.

The human data are from Duet, whereas the main simulated boards use classic Codenames colors and risks. The same human test set was used sequentially in several studies, and one result helped select a later teacher model. Possible pretraining exposure to the public dataset is unknown. These conditions limit claims about independent confirmation. No clue-giving result above measures an improvement with human partners.

= Reproduction and questions worth testing

The exact recurrence is implemented in #link("https://github.com/arclabs561/games/blob/main/codenames/luce.py")[the turn-odds module]. Its independent ordered-sequence implementation checks small cases. #link("https://github.com/arclabs561/games/blob/main/tests/test_codenames.py")[The Codenames tests] also compare outcomes with simulation, check probability totals, and retain the two-listener counterexample. This paper computes its artificial mixture directly in Typst and asserts the fall-and-recovery inequality during every build. Its hand examples use rational probabilities. None requires a live model call.

The empirical quantities above are transcribed from retained reports, whose #link("https://github.com/arclabs561/games/blob/main/codenames/results/README.md")[experiment index] links plans, outputs, reproduction commands, and the bibliography. Reported confidence intervals concern those particular designs. They are not confidence intervals for human win rates. The competition framing follows Summerville and colleagues (2019) and Kim and colleagues (2019). Cultural Codes, by Shaikh and colleagues (2023), supplies the human Duet guesses. The repository retains the distinction between those sources and its own follow-up analyses.

*Exercise.* Repeat the race with six words per team and then seven. Under the same continuation rule, prove that safe loses for every even starting count at least four and wins for every odd starting count at least five. Show that the risky clue retains win probability $3/4$. The ceiling formula gives a direct check.

*Exercise.* In the three-equal-team-word example, change the assassin cost from one to two. The increments become $1/4$, zero, and $-1/4$. Check them from the conditional formula and find both best counts. This tests the tie convention in the monotonicity proposition.

*Open empirical question.* With human partners and printed-rule-legal clues, which policy wins more complete games, self-play training, population training, or the one-word rule? A useful comparison would assign the same board conditions across policies, separate players between training and evaluation, and treat repeated games by a player as related observations. It would report both turn outcomes and complete-game wins. That experiment would connect the exact decision mathematics to the person across the table.
