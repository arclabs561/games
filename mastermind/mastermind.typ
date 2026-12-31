#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "The cost of a guarantee", game: "Mastermind")
#let record = json("results/optimal.json")
#let curious = json("results/curiosities.json")
#let free = record.trees.at(0)
#let safe = record.trees.at(1)
#let thousands(n) = str(n).replace(regex("(\d)(\d{3})$"), m => m.captures.join(","))
#assert(free.distribution.sum() == 1296)
#assert(safe.distribution.sum() == 1296)
#assert(free.distribution.enumerate().map(p => (p.at(0)+1)*p.at(1)).sum() == free.total)
#assert(safe.total - free.total == 1)

In four-position, six-color Mastermind, the best five-guess guarantee costs one extra guess across all 1,296 possible secrets. The best unrestricted tree uses #thousands(free.total) guesses in total. The best tree that always finishes within five uses #thousands(safe.total). With a uniformly chosen secret, the difference is $1/1296$ of a guess per game.

Sometimes the only way to keep that guarantee is to enter a code you’ve already ruled out. What could you learn from the reply that you couldn’t learn by guessing a possible answer?

= The rules that make the question precise

The codemaker chooses a sequence of four colors, with repeats allowed. Write the colors as digits 1 through 6. Thus 1123 is legal, and order matters. Every one of the $6^4=1296$ sequences is a possible secret. The codebreaker may enter any such sequence on every turn, even a sequence inconsistent with earlier replies.

A reply gives two counts. A black peg means a correct color in the correct position. A white peg means a correct color in another position. Each peg can contribute at most once. Four black pegs win. Merely deducing the answer does not win until the answer is entered.

For example, secret 1112 and guess 1222 produce two black pegs and no white pegs. Positions one and four match. The guess's two other copies of color 2 do not match extra pegs in the secret. Counting every appearance of a color against every other appearance would give the wrong answer.

Let $s$ be the secret and $g$ the guess. Let $n_c (s)$ count occurrences of color $c$ in $s$. The black count $b$ and white count $w$ are

$ b = sum_(i=1)^4 [s_i = g_i], $
$ w = sum_(c=1)^6 min(n_c (s), n_c (g)) - b. $

The brackets in the first formula mean 1 when the equality holds and 0 otherwise. The second formula first counts all matchable colors, then removes the matches already credited as black. It makes the reply symmetric in secret and guess, although their roles in the game differ.

The reply $(3,1)$ is impossible. Once three positions agree, only one unmatched position remains on each side. If their colors agree, the fourth peg is black. If they disagree, neither can supply a white match. There are at most fourteen replies, from the fifteen pairs of nonnegative integers whose sum is at most four, with $(3,1)$ removed.

= A deduction a person can keep on paper

Wayne Goddard's #link("https://people.cs.clemson.edu/~goddard/papers/computerMastermindGrid.pdf")[grid strategy] begins an example with 1111 receiving no pegs. Color 1 is absent. There are now $5^4=625$ possible secrets.

Next, 1222 receives two black pegs and no white pegs. Exactly two of the last three positions contain color 2. The first position cannot contain color 2. To see why, the two black pegs already account for two twos, while the guess contains three. A third two anywhere would create another color match, contradicting the total of two pegs. Color 1 is absent, so both black pegs must come from the twos.

This also gives the candidate count without a computer. Choose which two of the final three places contain color 2 in three ways. Each remaining place can be any of colors 3, 4, 5, 6. Hence there are $3 dot 4^2=48$ candidates.

The complete worked example continues as follows. The last column counts secrets consistent with every reply so far, not just the newest reply.

#table(columns: (1fr, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Guess], [Reply $(b,w)$], [Remaining]), table.hline(),
 [1111], [$(0,0)$], [625],
 [1222], [$(2,0)$], [48],
 [3233], [$(2,0)$], [12],
 [4424], [$(0,1)$], [4],
 [3555], [$(0,1)$], [1], table.hline())

The unique survivor is 6232. Checking its replies is short. Guess 3233 matches positions two and three. Guess 4424 has one color match, the 2, in the wrong place. Guess 3555 has one match, the 3, also in the wrong place. Entering 6232 is the sixth guess.

The first two counts above have hand proofs. The later survivor counts are finite enumerations checked in the repository's hand-deduction test. This example illustrates easy bookkeeping, not an optimal opening. Minimizing mental work and minimizing the number of guesses are different design problems.

= What a guess does to the remaining possibilities

Let $S$ denote the set of secrets still possible. For a proposed guess $g$ and reply $r$, define

$ S_r (g) = {s in S : "reply"(s,g)=r}. $

These sets partition $S$. After receiving reply $r$, the codebreaker replaces $S$ with $S_r (g)$. No probabilities are needed for that deduction. Probabilities enter when deciding which partition is preferable.

Several familiar rules compare the sizes of these sets. Minimax minimizes the largest reply group. Expected-size play minimizes the expected number of survivors. If each member of $S$ is equally likely and the nonempty group sizes are $a_1, dots, a_k$, that expectation is

$ sum_(j=1)^k (a_j / abs(S)) a_j = (sum_(j=1)^k a_j^2)/abs(S). $

Entropy instead favors information measured by $-sum_j p_j log_2 p_j$, with $p_j=a_j/abs(S)$. Most-parts play simply maximizes $k$. These rules ask different questions. Even the entire list of group sizes omits how the codes within a group compare on future guesses.

There is another omission. A singleton reply group can represent either a win now or a secret identified for the next turn. If the guess is that secret, four black pegs end the game immediately. Otherwise the codebreaker still owes one guess. A decision tree must record guesses as well as group sizes.

= A wrong answer that is the right question

Follow the stored five-guess tree through 1123, 1415, and 1256. Suppose every reply is $(1,1)$. The surviving sets have sizes 230, 39, and 6. The six remaining codes and their responses to 1161 are below.

#table(columns: (1fr, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Possible secret], [Reply to 1161]), table.hline(),
 ..curious.remaining.zip(curious.replies).map(p => ([#p.at(0)], [#p.at(1).at(0) black, #p.at(1).at(1) white])).flatten(),
 table.hline())

All six replies differ. For example, 1364 matches the first and third positions of 1161, giving $(2,0)$. For 6116, one position matches and three colors can be matched in total, giving $(1,2)$. Code 2453 shares no color with the probe, giving $(0,0)$.

*Two-turn criterion.* Suppose the nonempty candidate set is $S$ and exactly two guesses remain. A guess guarantees victory if and only if each of its nonwinning reply groups contains at most one candidate.

*Proof.* A nonwinning reply leaves only one guess. If two secrets survive, a single next guess cannot equal both, so no continuation guarantees victory. Conversely, if every nonwinning reply determines at most one secret, enter that secret on the final turn. A winning reply already finishes the game. This covers every possible reply. $qed$

The criterion proves that 1161 preserves the five-guess guarantee at this position. It cannot win on guess four, since it is not a survivor, but it tells the player exactly what to enter on guess five.

Could a surviving candidate do the same while offering a chance to win immediately? No. The next table gives a collision for each candidate guess. The two named secrets are both different from that guess and produce the same reply.

#table(columns: (auto, 1fr, auto), stroke: none, inset: 4pt,
 table.hline(), table.header([Guess], [Indistinguishable secrets], [Reply]), table.hline(),
 [1364], [2453 and 3155], [$(0, 2)$],
 [1634], [2453 and 3155], [$(0, 2)$],
 [1661], [1364 and 1634], [$(2, 0)$],
 [2453], [1364 and 1634], [$(0, 2)$],
 [3155], [1364 and 1634], [$(0, 2)$],
 [6116], [1364 and 1634], [$(0, 2)$],
 table.hline())

Each row is a short certificate of failure under the two-turn criterion. Thus every winning continuation with two turns left must use an eliminated code at this position. The recorded enumeration finds 58 separating guesses among all 1,296 legal guesses, and none among the six candidates. The six rows suffice to prove the second claim without trusting the full enumeration. This is a local necessity, not a claim that every position rewards an impossible guess.

= Counting the cost of a whole tree

#block(breakable: false)[
A strategy is a tree whose nodes are guesses and whose outgoing edges are replies. The next guess depends only on the replies already received. For each secret $s$, let $d(s)$ be the number of guesses on its path, including the successful guess. Under the uniform distribution, the average cost is

$ 1/1296 sum_s d(s). $
]


The maximum of $d(s)$ is the worst case. These objectives need not have the same minimizer. The committed trees have the following depth distributions.

#table(columns: (auto, 1fr, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Guesses], [Best total], [Best within five]), table.hline(),
 ..range(6).map(i => ([#(i+1)], [#free.distribution.at(i)], [#safe.distribution.at(i, default: 0)])).flatten(),
 table.hline(), [Total], [#thousands(free.total)], [#thousands(safe.total)], table.hline())

Multiplying each row's depth by its count and adding gives the totals. The second tree loses three codes at depth four, gains five at depth five, and loses two at depth six. Its change in total is therefore

$ -3 dot 4 + 5 dot 5 - 2 dot 6 = 1. $

This comparison is between histograms. It does not say that precisely three individual secrets move from four guesses to five. In fact, 27 secrets change depth between the stored trees. Twelve save one guess and one saves two. Thirteen cost one extra guess and one costs two. The remaining 1,269 keep the same depth. The net change is again $-12-2+13+2=1$.

The distinction matters when the secret is not uniform. Secret 5343 takes six guesses in the unrestricted tree and four in the five-guess tree. Give that secret weight $t$ and every other secret weight 1. The difference between the five-guess tree's weighted total and the unrestricted tree's total becomes

$ 1 - 2(t-1) = 3-2t. $

Both averages share denominator $1295+t$. They tie at $t=3/2$. At $t=2$, the recorded weighted totals are 5,630 for the five-guess tree and 5,631 for the unrestricted tree. The guarantee now comes with a better average too. This comparison concerns two fixed trees. It does not prove that either tree is optimal for the new distribution.

Other guessing games need not have this tension. D. Bertsimas and A. Paskov, “An Exact Solution to Wordle,” #link("https://doi.org/10.1287/opre.2022.0434")[_Operations Research_ 73 (2025)], report that the best average for the original 2,315 answers, each equally likely, is 3.421 guesses. Their tree already finishes within five, so on that list a five-guess guarantee costs nothing.

= Where the optimality claim comes from

The totals 5,625 and 5,626 are attributed to K. Koyama and T. W. Lai, “An optimal Mastermind strategy,” _Journal of Recreational Mathematics_ 25 (1993). Their exhaustive-search result distinguishes unrestricted expected cost from expected cost subject to a five-guess limit. Both stored trees here begin with 1123. The repository's search reproduces the totals and reports that four guesses cannot suffice in the worst case.

There are two logically different things to check. Replaying a stored tree against every secret establishes that it achieves a total and a worst case. It gives an upper bound on what is possible. It does not establish that no better tree exists. That lower-bound claim depends on covering the alternatives in the search, or on an independent published optimality argument.

The search recurrence explains what must be covered. Let $C_h (S)$ be the smallest total number of additional guesses over all secrets in $S$, among strategies that finish within $h$ further guesses. Give impossible states cost infinity. Let $R$ be the nonwinning replies. Then

$ C_h (S) = |S| + min_g sum_(r in R) C_(h-1) (S_r (g)). $

The boundary values are $C_h (emptyset)=0$ and $C_0 (S)=infinity$ for nonempty $S$. Empty reply groups contribute zero. The minimization ranges over all 1,296 legal codes, not merely the surviving candidates.

*Why the recurrence is exact.* Every secret pays one guess at the current node, contributing $|S|$. The winning reply needs no continuation. Each other reply reveals which disjoint group contains the secret. The continuations can therefore be optimized independently. Every legal strategy has a first guess and such continuations, so it costs at least the displayed minimum. Conversely, combining a minimizing guess with minimizing feasible continuations constructs a strategy attaining that minimum. Induction on $h$ completes the argument. $qed$

This proof validates the recurrence, not every detail of an optimized implementation. The implementation reduces repeated work using color and position symmetries. Renaming colors bijectively preserves equalities and color multiplicities. Permuting positions in both secret and guess preserves positional equality and leaves multiplicities unchanged. Thus both transformations preserve every reply, giving equivalent decision problems.

In particular, first guesses have only five repetition patterns, represented by 1111, 1112, 1122, 1123, and 1234. Trying one representative per pattern loses no first-guess possibilities. Later reductions must preserve the actual candidate set as well. A symmetry valid for the initial game need not fix a particular history's survivors.

An implementation can also prune a branch when a proved lower bound on its cost already reaches the incumbent's cost. Such pruning is sound only if the bound never overestimates the attainable minimum. Small-game comparisons against plain recursion test the optimized search, but do not replace a proof of each pruning rule or independently certify the full-size lower bound.

= A tempting counting argument and its limit

Fourteen reply labels might suggest that three guesses could distinguish $14^3$ secrets, more than 1,296. That count ignores winning. At a guess node, only one secret can win immediately, and at most thirteen reply groups continue.

Let $M_h$ be an upper bound on the number of secrets any tree can solve within $h$ guesses, ignoring whether its partitions can actually be realized by Mastermind scores. Then $M_0=0$ and

$ M_h = 1+13M_(h-1). $

This gives $M_1=1$, $M_2=14$, and $M_3=183$. Consequently no three-guess strategy can solve all 1,296 secrets. The next value is $M_4=2380$, so this argument cannot rule out four guesses. Having room in an abstract tree does not mean legal guesses can produce the required branches. The stronger five-guess lower bound needs the structure that this counting argument deliberately discarded.

This also explains why a partition heuristic can be useful without being globally optimal. It measures an immediate shape. A full search asks whether the subtrees demanded by that shape are actually achievable with the remaining turns.

= Reproducibility and questions to try

The #link("https://github.com/arclabs561/games/blob/main/mastermind/results/optimal.json")[stored decision trees] contain guesses, reply edges, totals, and distributions. The #link("https://github.com/arclabs561/games/blob/main/mastermind/mastermind.py")[scoring function] implements the multiplicity formula. The #link("https://github.com/arclabs561/games/blob/main/tests/test_mastermind_optimal.py")[optimal-tree tests] replay every secret and compare optimized search with plain recursion on small games. The #link("https://github.com/arclabs561/games/blob/main/mastermind/results/curiosities.json")[local-position record] supplies the six-secret example and the comparison between trees.

No new full-size search is needed to audit the achieved costs. Replay is a much smaller check than searching for a better tree. The mathematical dependencies are the scoring rule, the two-turn criterion and recurrence proved here, the finite tree replay for achieved performance, and exhaustive-search evidence for the lower bounds.

Try changing the win condition so that identifying the secret counts as finishing, without entering it. In the six-secret example, 1161 now finishes the game immediately after its reply. The two-turn criterion is no longer the relevant boundary. This variation shows why the cost convention belongs beside every quoted optimum.

For a checkable exercise, derive the count 48 after the first two grid guesses without enumerating codes, then verify all six collision rows by hand. For a further question, give the secret 5343 variable weight and find whether a third strategy beats both stored trees near $t=3/2$. The crossing of two known costs identifies where their ordering changes. It does not identify the lower envelope of every possible strategy.
