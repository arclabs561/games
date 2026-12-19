#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "Which words can the dice give you?", game: "Boggle")

#let probs = json("results/word-probabilities.json")
#let unseen = json("results/unseen-notebook.json")
#let ana = json("results/anagrams.json")
#let frac(s) = { let p = s.split("/"); float(p.at(0)) / float(p.at(1)) }
#assert(probs.anagrams.tea.expected_paths == probs.anagrams.eat.expected_paths)
#assert(unseen.possible - unseen.seen == 119548)
#assert(ana.given_tea.both.boards <= ana.given_tea.eat.boards)

CUP and CAKE can each appear in New Boggle. CUPCAKE cannot, even if you choose every face and arrange the dice yourself. There are enough Cs, enough Ps and enough Ks when each letter is checked separately. The shortage appears when the letters compete for the same dice.

That is the first of three distinctions this paper follows. A word may be impossible on every board, possible but rare, or present without being found. Even after it is found, its contribution to the final score depends on the other players. Keeping those questions separate produces exact answers to some of them and exposes what the others still need.

= A word is a route

In ordinary four-by-four Boggle, sixteen dice show letters. A word follows a sequence of neighboring squares, with horizontal, vertical and diagonal steps allowed. It may not visit a square twice. The same square may be used again in a different word. The Qu face supplies two letters in one step. In the rules considered here, words need at least three letters. A word scores once regardless of how many routes spell it.

The #link("https://www.hasbro.com/common/instruct/Boggle_(1997).pdf")[1997 Hasbro rules] award one point for three or four letters, two for five, three for six, five for seven and eleven for eight or more. Players remove words shared with another player. A dictionary determines which remaining strings count as words. The mathematical examples below distinguish this scoring rule from the simpler question of what strings a board contains.

The dice matter. This paper uses the set called New Boggle in the repository, with six equally likely faces per die and a uniformly random placement of the sixteen distinct dice. Uniform placement is a model of a shake, not a measured claim about how people shake the box. Repeated faces are counted separately when calculating probabilities. A die with two Es shows E with probability two sixths, not one fifth.

The physical restriction is on dice, not printed letters. QUIT needs three squares, whereas an isolated Q cannot be supplied at all. Throughout the matching arguments, a “face occurrence” means one required square, with Qu treated as a unit.

= CUPCAKE runs out of dice

Start by assigning actual dice to the short words. In the following table each row describes one occurrence and one die that can supply it. Read either column downward.

#table(columns: (1fr, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([CUP], [CAKE]), table.hline(),
 [C from CIMOTU], [C from ACHOPS],
 [U from EEINSU], [A from AAEEGN],
 [P from AFFKPS], [K from AFFKPS],
 [], [E from EEGHNW], table.hline())

These are separate assignments. Sharing AFFKPS between the two columns is harmless because the columns describe different words. Joining the words changes the requirement. CUPCAKE needs two Cs, a P and a K, and only the following dice can supply any of those letters.

#table(columns: (1fr, auto, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Die], [C], [P], [K]), table.hline(),
 [ACHOPS], [yes], [yes], [—],
 [CIMOTU], [yes], [—], [—],
 [AFFKPS], [—], [yes], [yes], table.hline())

Both Cs consume ACHOPS and CIMOTU. The remaining P and K then demand AFFKPS twice. Equivalently, four required occurrences have only three candidate dice. No rearrangement of the board repairs that shortage.

The obstruction is more subtle than a repeated-letter limit. Delete any one occurrence from C, C, P, K and the other three can be assigned. Delete K and use both C dice plus AFFKPS for P. Delete P and use AFFKPS for K. Delete a C and use CIMOTU for C, ACHOPS for P and AFFKPS for K. Thus every three-occurrence subproblem works while the four-occurrence problem fails.

The classic dice do permit CUPCAKE. One assignment, in word order, is AACIOT, DKNOTU, EHINPS, ACDEMP, ABILTY, EGKLUY, DENOSW. Select C, U, P, C, A, K, E respectively. This is a checkable certificate, not merely a claim that a search succeeded. The edition changes the answer.

= A complete test for possibility

Let a word require $m$ face occurrences. Make two lists, its occurrences on the left and the sixteen dice on the right. Connect an occurrence to every die carrying its face. A matching is a choice of connections with no repeated occurrence and no repeated die. Repeated letters remain separate occurrences on the left.

For a set $S$ of occurrences, let $N(S)$ be the set of dice connected to at least one member of $S$. Vertical bars denote the number of members in a finite set. The supply condition is

$ |N(S)| >= |S|. $

*Theorem 1.* A word can occur on some four-by-four board made from the specified sixteen dice exactly when it has valid face units and every set of its face occurrences satisfies the supply condition.

*Proof of the matching condition.* Necessity follows by counting. If every occurrence in $S$ has a different die, those dice are distinct members of $N(S)$.

For sufficiency, take a matching covering as many occurrences as possible. Suppose that an occurrence remains unmatched. Starting there, follow an unused connection to a die, then the matching connection back to its occurrence if that die is already used. Continue exploring in this alternating way.

If an unused die is reached, take a shortest such route. Reverse which connections along it belong to the matching. Each internal occurrence and die still has one matching connection, and the formerly unmatched starting occurrence gains one. This increases the matching, contrary to its maximality.

Otherwise every reached die is matched. Let $S$ contain the starting occurrence and all occurrences reached in the exploration. All neighbors of those occurrences are reached dice. Each reached die is matched to a reached occurrence other than the starting one, and every reached occurrence except the starting one is reached from its matched die. Therefore

$ |N(S)| = |S| - 1. $

This violates the supply condition. A maximum matching must therefore cover every occurrence. This is the finite matching argument behind #link("https://doi.org/10.1112/jlms/s1-10.37.26")[Philip Hall’s 1935 theorem].

*From matching to a board.* A matching uses at most sixteen dice. Place the matched dice in word order along the beginning of the following route. Put unused dice in the remaining positions and turn every assigned die to the required face.

#table(columns: (auto, auto, auto, auto), stroke: none, inset: 7pt,
 [1], [2], [3], [4],
 [8], [7], [6], [5],
 [9], [10], [11], [12],
 [16], [15], [14], [13])

Successive numbers occupy neighboring squares. The word is now a legal route. Conversely, a route on a legal board directly gives a matching, because its squares hold distinct dice. This proves the theorem.

The route is the reason geometry disappears from the question “can this word ever occur?” Geometry returns as soon as the board is fixed. A successful matching says nothing about whether the needed letters happen to be adjacent on the board in front of you.

A failed matching also gives an explanation. Instead of returning only “impossible,” the alternating exploration returns a set of occurrences demanding more dice than their neighbors supply. CUPCAKE supplies a small example of such a certificate. Testing each distinct letter alone is necessary but not sufficient, because it misses competing letters.

= Equal path counts, unequal chances

Now suppose that a word passes the supply test. How likely is it to appear? Counting its routes seems like a natural first step, but routes and appearances are different random quantities.

For a word $w$, let $X_w$ be its number of directed routes on a random board. Let $I_w$ equal one if the word appears and zero otherwise. The probability of appearance is the average of $I_w$, whereas the expected route count is the average of $X_w$. A board with five routes contributes five to the second average and only one to the first.

Here is a small constructed example that isolates the difference. Only four squares are playable. They occupy the upper-left, upper-right, center and lower-left positions of a three-by-three grid. The three outer squares each touch the center and none touch each other. Place T, E, E, A uniformly among these positions. Treat the two Es as labeled during the shuffle, then forget their labels.

#visb[
#align(center)[#table(columns: (auto, auto, auto), stroke: none, inset: 8pt,
 [outer], [], [outer],
 [], [center], [],
 [outer], [], [])]
]

Every three-square route passes through the center. TEA therefore needs E in the center. This happens half the time, and then the unique T and A give exactly one TEA route. EAT needs A in the center. This happens a quarter of the time, and then either of the two outer Es can start a route to the unique T.

#table(columns: (1fr, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Word], [Mean routes], [Appears]), table.hline(),
 [TEA], [$1/2$], [$1/2$],
 [EAT], [$1/2$], [$1/4$], table.hline())

Equal means do not imply equal probabilities of being nonzero. In EAT, the routes arrive in pairs. They cannot compensate for boards with no EAT if the question is whether the word can score.

For any word with positive appearance probability, splitting the average into boards with and without the word gives the exact identity

$ bb(E)[X_w] = bb(P)(X_w > 0) bb(E)[X_w | X_w > 0]. $

Here $bb(E)$ means an average under the specified random-board model, $bb(P)$ means probability, and the expression after the vertical bar means that only boards containing the word are counted. With the mean route count fixed, a larger average multiplicity on successful boards means a smaller appearance probability.

= Why the anagram means agree

*Theorem 2.* Under uniformly random placement of the sixteen dice, words with the same multiset of face units have equal expected route counts. The faces need not have equal frequencies, and dice may have repeated faces.

*Proof.* Fix one directed route of the required number of distinct squares. Take any outcome of the die rolls and placements that spells the first word along it. Permute the dice occupying those squares to put the face units in the order of the second word. For repeated face units, fix a correspondence between their occurrences beforehand. Use the inverse permutation to undo the operation.

This is a bijection of outcomes. It preserves the faces rolled on every die. Uniform placement assigns equal probabilities to the original placement and the permuted one, regardless of the face frequencies. The chance of spelling either word on the fixed route is therefore equal. Sum these chances over all directed routes. Linearity of expectation gives the claimed equality, without requiring different routes to be independent.

The condition concerns face units. Rearranging printed letters can separate Q from U, changing whether the string can be formed at all. Nor does the bijection preserve the number of other routes elsewhere on the board. That is why it proves equality of expectations and not equality of appearance probabilities.

The repository’s exact enumeration gives the following results for the full New Boggle model. Percentages are rounded from the stored rational values.

#table(columns: (1fr, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Word], [Mean routes], [Appears]), table.hline(),
 ..("tea", "ate", "eat").map(w => (
 upper(w), [272/945], [#(calc.round(100 * frac(probs.anagrams.at(w).probability), digits: 4))%]
 )).flatten(), table.hline())

There are 408 directed routes of three distinct squares on the board. One way to verify the count is to fix the middle square. If it has $d$ neighbors, there are $d(d-1)$ ordered choices of distinct endpoints. The four corners have degree three, the eight other edge squares degree five and the four interior squares degree eight. Thus

$ 4 dot 3 dot 2 + 8 dot 5 dot 4 + 4 dot 8 dot 7 = 408. $

#assert(4*3*2 + 8*5*4 + 4*8*7 == 408)

For these anagrams the common mean is about 0.288 routes per board. Dividing by each appearance probability gives about 1.63, 1.67 and 1.72 routes per successful board for TEA, ATE and EAT. The four-square example and the full enumeration exhibit the same mechanism.

Reversal is stronger than arbitrary rearrangement. On every fixed board, reversing each route spelling NET gives a route spelling TEN, and reversing again recovers the original. Thus NET and TEN have equal route counts board by board and equal appearance probabilities under any distribution of boards. TEA and EAT lack that boardwise guarantee.

= What finding TEA tells you

A particular TEA route already supplies the links T–E and E–A. On those same three squares, EAT and ATE each require the remaining A–T link. Either both are available on that trio or neither is. Turning a corner is insufficient. In a three-by-three square, the path upper-left T, center E, lower-left A bends, but the endpoints are two rows apart.

Other copies of the letters can change the answer for the whole board. This legal New Boggle board contains all three words without a single trio supplying all three.

#table(columns: (auto, auto, auto, auto), stroke: none, inset: 7pt,
 [W], [M], [O], [E],
 [O], [E], [F], [V],
 [A], [S], [T], [M],
 [T], [A], [R], [N])

Number rows and columns from one at the top left. TEA follows (3,3), (2,2), (3,1). ATE follows (4,2), (3,3), (2,2). EAT follows (2,2), (3,1), (4,1). Only the E at (2,2) can participate. Among its neighboring As and Ts, the A at (3,1) and T at (3,3) do not touch. So there is no T–E–A triangle even though all three words occur.

The retained simulation used #ana.boards boards with seed #ana.seed. It found TEA on #ana.tea_boards boards. Among those, #ana.given_tea.eat.boards contained EAT, #ana.given_tea.ate.boards contained ATE and #ana.given_tea.both.boards contained both. These conditional frequencies describe opportunities given that TEA exists. They do not describe the boards on which a particular person notices TEA. Attention may favor easy routes, central letters or familiar patterns. A recommendation about practice needs that additional evidence.

= Scoring is another filter

Let $s(w)$ be the rulebook score of word $w$. The total available score on a board is

$ V = sum_(w in D) s(w) I_w, $

where $D$ is the chosen dictionary. Taking averages gives

$ bb(E)[V] = sum_(w in D) s(w) bb(P)(X_w > 0). $

No independence between words is needed. However, replacing the appearance probability with the expected route count overcounts words with multiple routes. Length adds another distinction. One eight-letter word scores eleven points, while eleven different three-letter words are needed to match it. This does not imply that hunting long words is better within a time limit. Search time, findability and missed alternatives are absent from the formula.

Cancellation has a useful exact simplification for two players. Let $A$ and $B$ be their sets of valid written words. Let $S(A)$ denote the sum of the word scores in $A$. After shared words are crossed off, the margin is

#block(breakable: false)[
$ (S(A)-S(A inter B)) - (S(B)-S(A inter B)) $
$ = S(A)-S(B). $
]

The symbol $inter$ denotes the words in both sets. Cancellation leaves the margin unchanged. Adding one valid word of value $v$ to your list improves your margin by $v$ whether the opponent has it or not, holding all other words fixed. If they have it, you deny their points. If they do not, you earn yours. This is a statement about the round’s margin, not about the time cost of searching or progress toward a cumulative target.

Three players break the cancellation identity. Suppose A writes TEA, EAT and ATE, B writes SEA and SET, and C writes TEA and EAT. All five words occur on the board above and each is worth one point. Before cancellation the scores are 3, 2, 2. After cancellation they are 1, 2, 0. B wins because different players lose different shared totals.

= Familiar boards do not exhaust the vocabulary

Even exhaustive word finding on many sampled boards can leave most possible words unseen. The retained study found #unseen.seen distinct words in #unseen.training_boards training boards, out of #unseen.possible words that pass the dice-matching test. The missing vocabulary is therefore #(unseen.possible - unseen.seen). Yet the next #unseen.heldout.boards boards contained only #unseen.heldout.unseen_appearances appearances of previously unseen words, an average of #unseen.heldout.mean_new per board.

These numbers answer different questions. A huge collection of extremely rare words can add little to the number of discoveries on the next shake. To see why singletons predict discovery, let $Q_1$ be the number of words occurring on exactly one of $n$ training boards. Temporarily remove one board and count the words on it that disappear from the remaining sample. Sum this count over the $n$ possible removals.

A word found on one board contributes once. A word found on two or more contributes nothing, because another board still contains it. Consequently the average number lost is exactly

$ Q_1 / n. $

This is a deterministic identity for any collection of boards. Under independent identically distributed shakes, leaving out a board also makes it a fresh test board relative to the other $n-1$. The identity then estimates expected discovery after $n-1$ training boards. Using it after $n$ boards adds a one-board extrapolation.

Here the singleton count is #unseen.once, giving #(calc.round(unseen.once / unseen.training_boards, digits: 3)) expected new words per board by that extrapolation. The held-out mean is #unseen.heldout.mean_new, with an approximate board-based 95% interval of 0.629 to 0.817. Whole boards, rather than individual words, are the sampling units because words on the same board can arrive together. The interval describes sampling variation in this check, not all possible training histories.

In fact #unseen.heldout.boards_with_new of the held-out boards contain at least one new word. A mean number of new words is not the probability of seeing any new word. The same distinction between counts and nonzero events has appeared again.

= Checks, sources and a question to try

The paper’s dependency chain is short. The possibility theorem uses the matching argument and the explicit snake route. The anagram theorem uses uniform placement and a bijection. The score and singleton identities use finite sums. The numerical appearance probabilities and held-out findings come from retained computational records, not those hand proofs.

The #link("https://github.com/arclabs561/games/tree/main/boggle")[repository’s Boggle study] retains the cube definitions, word finder, matching checker and witness-board construction in its board module. Its word-probability module counts boards once even when several routes spell a word. The associated tests compare this method with exhaustive tiny boards and all outcomes of small dice sets. The anagram and unseen-word records retain seeds and denominators. This paper reads its principal tables and sample counts directly from those records and checks central arithmetic during compilation.

The word list is the repository’s copy of ENABLE, not every possible edition of a list with that name. It contains a repeated ARE and omits AREOLE relative to another widely used copy. The repository documents its digest and public-domain provenance. Its cube listings agree with #link("https://coursera.cs.princeton.edu/algs4/assignments/boggle/files/BoggleBoard.java")[Princeton’s BoggleBoard source] and three other published listings, although the dates assigned to the editions differ. These qualifications matter for reproducing counts.

The incidence interpretation of the unseen-word calculation follows #link("https://doi.org/10.1890/07-2147.1")[Chao, Colwell, Lin and Gotelli (2009)]. It estimates discoveries in sampled boards, not words human players will notice. The repository also compares a richness lower-bound estimate with the known possible vocabulary. A useful estimate of discoveries on the next board is not evidence of a nearly complete dictionary census.

*Exercise.* On the four-square star, place two Ts, one E and one A uniformly. Find the appearance probabilities and mean route counts of TEA and EAT. Which word is more common now?

*Check.* TEA needs the unique E at the center, so it appears with probability one quarter and has two routes when it appears. EAT needs the unique A at the center, also with probability one quarter and two routes when it appears. Both means are one half. Moving the repeated letter from E to T removes the earlier inequality.

*Open question.* The exact three-face probabilities are known in the retained analysis, but exact probabilities for longer words remain uncomputed there. Every occurrence of a long word contains each consecutive three-face window. Its probability is therefore at most the least of those window probabilities. When is this upper bound close, and which arrangements make it very loose? Any answer must account for overlapping routes and repeated letters. Multiplying window probabilities would assume away precisely the dependence that makes the problem interesting.
