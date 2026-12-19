#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "The card the deck remembers", game: "Spot It")

#let choose(n, k) = { let p = 1; for i in range(k) { p = p * (n - i) / (i + 1) }; int(calc.round(p)) }
#assert(choose(14, 7) / 2 == 1716)
#assert(42 * 8 + 14 * 7 + 6 == 55 * 8)
#assert(42 * choose(8, 3) + 14 * choose(7, 3) + choose(6, 3) == 2862)
#assert(2862 * 55 == choose(55, 3) * 6)

Two Spot It cards share exactly one picture. Find it before the other player does. That small rule also lets the deck answer questions no player needs to ask during a race. Which picture was copied wrong? Which two cards are absent? Can nine face-up cards fail to contain three with a common picture?

The answers depend on different information. A broken pair can point to a transcription error. The number of available pictures forces missing cards. An extra card still in the box makes a nine-card dead end impossible. Keeping those hypotheses separate is the point of this paper.

= A picture copied wrong

A transcription of 55 scanned cards contained one wrong picture. Each row listed eight distinct symbols. The following comparisons are from the recorded scan check, not a constructed puzzle.

#table(columns: (auto, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([*Cards*], [*Shared pictures*]), table.hline(),
 [6 and 50], [One-way sign and lightbulb],
 [11 and 50], [Lightbulb and target],
 [50 and 51], [None],
 [50 and 52], [None],
 [51 and 52], [Snowman], table.hline())

Suppose exactly one symbol was replaced on one card. Card 50 occurs in all four broken pairs. Removing its lightbulb fixes both double matches shown here. To meet both cards 51 and 52, the replacement must be their common picture, the snowman. The full scan confirms the correction.

Across the complete transcription, five pairs had no match and seven had two. All twelve involved card 50. After the change, all 1,485 pairs match exactly once. This is stronger evidence than fixing the five displayed comparisons. A local explanation should survive the full invariant.

The hypothesis matters. If several rows contain errors, a card appearing in many broken pairs need not be the only damaged row. Nor does agreement with the matching rule establish that an image was read correctly. It establishes that the transcription is a valid design. The image and the combinatorial check supply different evidence.

The retained #link("https://github.com/arclabs561/games/blob/main/spot_it/results/observed.md")[scan-check notes] document the snowman correction and the source images. The source dataset's license is listed as unknown, so this paper uses symbol names and generic examples rather than reproducing its scans.

= What a complete deck means

A mathematical deck of order $q$ has $q^2 + q + 1$ cards and the same number of symbols. Each card has $q + 1$ symbols. Every pair of cards shares exactly one symbol, and every pair of symbols appears together on exactly one card. This is a *projective plane*, with cards as lines and symbols as points.

For $q = 7$, those numbers are 57 and eight. The ordinary box studied here contains 55 cards using 57 symbols. A plane with two cards removed supplies such a box. We will prove that these numerical assumptions force that explanation, rather than merely fitting it.

A smaller complete deck makes the incidence rules visible. The following seven cards form the plane of order two. The letters stand for pictures.

#let small = (("a", "b", "c"), ("a", "d", "e"), ("a", "f", "g"), ("b", "d", "f"), ("b", "e", "g"), ("c", "d", "g"), ("c", "e", "f"))
#for i in range(7) { for j in range(i) { assert(small.at(i).filter(x => small.at(j).contains(x)).len() == 1) } }
#table(columns: (auto, 1fr), stroke: none, inset: 4pt,
 table.hline(), table.header([*Card*], [*Pictures*]), table.hline(),
 ..small.enumerate().map(((i, c)) => (str(i + 1), c.join("  "))).flatten(), table.hline())

Card 1 meets cards 2 and 3 at a, cards 4 and 5 at b, and cards 6 and 7 at c. Each picture lies on three cards. The same balance holds at every card and every picture.

The matching rule alone does not force a finite plane. Put a star on every card, then give each card seven private pictures. Any pair matches at the star, and arbitrarily many cards can be added. For 55 cards this construction uses 386 pictures. The observed alphabet of 57 rules it out.

= Counting what is missing

Fix an integer $n >= 2$. Suppose there are $m$ cards, each with $n + 1$ symbols drawn from a fixed alphabet of size $v = n^2 + n + 1$. Every pair of distinct cards meets exactly once. Unused symbols are included in the alphabet. Write $c(s)$ for the number of cards containing symbol $s$.

Define its *deficit* by $delta(s) = n + 1 - c(s)$ and the number of missing cards by $d = v - m$. These names anticipate a completion, but the proof will not assume one exists.

First, all deficits are nonnegative. Cards through a symbol $s$ have no other symbols in common. They therefore use $1 + n c(s)$ different symbols. That cannot exceed $v$, so $c(s) <= n + 1$.

Three counting identities control the reconstruction.

$ sum_s delta(s) = d(n + 1), $
$ sum_s delta(s)(delta(s) - 1) = d(d - 1), $
$ sum_(s in A) delta(s) = d. $

The last identity holds for each existing card $A$. Here the sum means adding the indicated quantity over all symbols, or over the symbols on $A$.

*Proof.* Count incidences between cards and pictures to obtain $sum_s c(s) = m(n + 1)$. Subtract this from $v(n + 1)$ for the first identity. Each ordered pair of distinct cards has one common symbol, giving

$ sum_s c(s)(c(s) - 1) = m(m - 1). $

Expand $delta(s)(delta(s)-1)$ using its definition and substitute these two sums. Since $n(n+1)=v-1$, the result is $(v-m)(v-m-1)$.

Finally, the other $m-1$ cards each meet $A$ once. Thus $sum_(s in A)(c(s)-1)=m-1$. Subtracting from the total possible incidence count on its $n+1$ symbols gives $sum_(s in A)delta(s)=v-m$. This proves the three identities.

For the box, $n=7$ and $d=2$. The second sum is two. An integer deficit of three would contribute six, already too much. Exactly one symbol has deficit two, and every other deficit is zero or one. The first sum is sixteen, so fourteen symbols have deficit one. The remaining 42 have deficit zero.

#table(columns: (auto, auto, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([*Copies*], [*Symbols*], [*Missing copies*]), table.hline(),
 [6], [1], [2], [7], [14], [14], [8], [42], [0], table.hline())

The profile is forced before any reconstruction is attempted. It also checks the total number of printed pictures, since $6+14 dot 7+42 dot 8=440=55 dot 8$.

= The card forced by one picture

Suppose a symbol $x$ has deficit one. It occurs on exactly $n$ cards. Those cards show $1+n^2$ symbols in all. There are exactly $n$ symbols never printed beside $x$. Let $N(x)$ be their set.

*Forced-card lemma.* The card consisting of $x$ and all of $N(x)$ meets each existing card exactly once. It is the only possible new card containing $x$.

*Proof.* A card containing $x$ contains none of $N(x)$, so it meets the proposed card just at $x$. A card $B$ without $x$ meets the $n$ cards through $x$ at $n$ distinct symbols. These symbols are distinct because those cards share only $x$. Card $B$ has one symbol left. It cannot be another symbol appearing beside $x$, because that would make a double match with one of the $n$ cards. Its last symbol is therefore in $N(x)$.

Any added card through $x$ must avoid every symbol already seen beside $x$, or it would make a double match. Only $x$ and $N(x)$ remain available. Their number is exactly the required card size, proving uniqueness.

In the seven-card example, remove cards 1 and 2. Picture a remains once, b, c, d and e remain twice, and f and g remain three times. Picture b has deficit one. Among all seven pictures, only a and c never appear beside b in the five retained cards. The forced card is therefore a b c, restoring card 1. After that, the same operation restores a d e.

In the 55-card box, the picture seen six times lies on both missing cards. The fourteen pictures seen seven times split into two groups of seven. Two such pictures belong on the same missing card exactly when they never appear together in the box. If they belonged to different missing cards, the unique full-plane card through them would still be present.

Counts alone cannot make that split. There are

$ binom(14, 7) / 2 = "1,716" $

partitions into two unnamed groups of seven. Every partition repairs the frequency profile. Only one repairs all the pairwise matches. The co-occurrence information, discarded by the frequency table, is what identifies the answer.

= Why completion is guaranteed

The forced-card lemma is an algorithm, but could it get stuck before reaching 57 cards? The deficit identities settle that question over a much wider range.

*Completion theorem.* Under the assumptions of Section 3, a family extends uniquely to a projective plane if $d <= n+1$. The same is true when $n$ is odd and $d=n+2$.

*Proof.* If $d=0$, all deficits vanish. Every symbol appears $n+1$ times. No pair of symbols can lie on two cards, and the cards together contain

$ v binom(n+1, 2) = binom(v, 2) $

symbol pairs. Thus each pair occurs exactly once, completing the plane axioms.

If $d>0$ and no symbol has deficit one, every deficit is zero or at least two. Each term then satisfies $delta(delta-1) >= delta$. The counting identities imply

$ d(d-1) >= d(n+1), $

so $d >= n+2$. This is impossible when $d <= n+1$. In the boundary case $d=n+2$, equality requires every deficit to be zero or two. But the deficits on an existing card sum to $d$. When $n$ is odd, $d=n+2$ is odd, and a sum of zeros and twos cannot equal it.

There is therefore a symbol with deficit one. Add its forced card. The new family has one fewer missing card and still satisfies the theorem's condition. Repeating reaches a plane. Any completion must include the forced card, so induction also proves uniqueness.

For order seven, any 48 or more cards on the fixed 57-symbol alphabet complete uniquely. This is the threshold needed below. It is a sufficient threshold, not a claim that every smaller family is ambiguous.

The general $n^2$ threshold is associated with Vanstone's extendability theorem in dual form. Fowler proved the stronger $n^2-1$ threshold for every order. The elementary argument above proves that improvement for odd orders, which suffices here. The broader literature must not be credited to this short parity proof.

= Repairing three substitutions

Keep the identities of the rows and the names of the 57 symbols fixed. A substitution removes one picture from a row and inserts another, leaving eight distinct pictures. These conditions exclude duplicated symbols, merged symbol names, and row insertions from the error model.

*Repair theorem.* If one row is lost from a valid 55-card box and at most three substitutions affect the remaining rows, there is at most one valid correction of those 54 rows within that budget. Their full plane is also determined.

*Proof.* Compare two candidate corrections. Each changes at most three entries, so at most six rows can differ between them. At least $54-6=48$ rows agree. The completion theorem forces both corrections into the same plane.

Different cards in that plane share only one of their eight symbols. Changing one into the other requires seven substitutions. But the two corrections are at most six substitutions apart, by going through the observed transcription. They therefore cannot disagree on even one surviving row.

This is a uniqueness argument. Finding the correction is a separate computational task, implemented in the repository's repair procedure. The uncorrupted original guarantees existence under the stated error model.

Four substitutions can leave a tie even with one row lost. Choose two distinct cards $A$ and $B$ of a full plane, with shared picture $s$, and choose 53 other cards as fixed rows. Form an observed row using four pictures from $A$ without $s$ and four from $B$ without $s$. Replacing four pictures can turn it into $A$, or into $B$. Either choice makes 54 valid surviving rows. Add the same further card $C$, distinct from all these cards, to obtain two valid 55-card boxes. Losing row $C$ produces the same damaged observation under either explanation. Keeping $C$ instead gives the corresponding four-error ambiguity without a lost row. Thus three is a sharp uniform correction guarantee in both settings.

A lost row also leaves an identification limit after repair. The completed plane has three cards absent from the 54 survivors. Any one could have been the lost card, with the other two absent from the original box. The survivors determine the plane but do not distinguish loss from nonprinting.

= Why nine cards force a triplet

Triplet asks for three cards with a common picture. Pairwise matches alone do not provide one. In the small deck, cards 1, 2 and 4 match at a, b and d, respectively. All pairs match, but no picture is on all three.

Now take nine cards with eight pictures each, from a deck containing at least one further card. Suppose no picture occurs on three of the nine. Each card meets the other eight at eight different pictures. Its entire supply of pictures is used, so every picture visible in the hand appears exactly twice.

Take a tenth card. It must meet each of the nine exactly once. A picture on it that occurs in the hand accounts for two matches. A picture absent from the hand accounts for none. These contributions cannot total nine, an odd number. The supposed triplet-free hand is impossible.

This proof uses neither coordinates nor the 57-symbol alphabet. It uses the tenth card. To see why that is essential, label nine cards with the numbers 1 through 9. Give every unordered pair of numbers its own picture and put it on those two cards. There are 36 pictures. Each card has eight, every pair matches once, and no picture appears three times. Such a nine-card deck cannot accept a tenth card satisfying the matching rule.

The argument is the dual of Bose's parity bound. In the dual view, cards become points and pictures become lines joining the cards that contain them. A triplet-free hand is an *arc*, a set of points with no three on one line. The proof shows that an arc in a plane of odd order $q$ has at most $q+1$ points. A preliminary counting bound gives at most $q+2$, and parity rules out that last possibility.

Eight is attainable for order seven. In coordinates modulo seven, consider the seven points $(1,t,t^2)$ for $t=0,1,...,6$, together with $(0,0,1)$. A line has equation $a x+b y+c z=0$ with coefficients not all zero. On the first seven points, incidence becomes $a+b t+c t^2=0$, which has at most two roots. If the last point is on the line, then $c=0$, leaving at most one finite root. No line therefore contains three of the eight points. By duality these give eight cards without a triplet.

This construction uses the elementary fact that a nonzero polynomial of degree two over a field has at most two roots. It establishes existence, not a classification. Segre's theorem says that every arc of $q+1$ points in the Desarguesian plane $"PG"(2,q)$, for odd $q$, is a conic. Here Desarguesian means the coordinate plane over a finite field, as in the construction above. The repository separately compares its enumerated maximum hands with quadratic zero sets for order seven.

= A probability that survives two missing cards

Draw three distinct cards uniformly from the full 57-card plane. After the first two cards, their common picture is fixed. It appears on eight cards altogether. Six of the remaining 55 cards have it, so the triplet probability is $6/55$.

The same value holds in the 55-card box, although the conditional chance after a particular pair need not be $6/55$. Count favorable unordered triples by their common symbol. A triple cannot have two common symbols, since then each pair would match twice. The forced frequency profile gives

$ 42 binom(8,3)+14 binom(7,3)+binom(6,3) = "2,862". $

Divide by $binom(55,3)="26,235"$ to get $6/55$ again. The assertions embedded in this paper check the arithmetic independently of the printed digits.

A pair whose common symbol appears only six times has four favorable choices among the remaining 53 cards. A pair whose symbol appears eight times has six. The identical average does not imply identical conditional probabilities, and it does not imply that checking a particular picture first improves reaction time.

Among nine uniformly drawn cards, let $X$ count three-card subsets with a common picture. There are $binom(9,3)=84$ subsets. Adding their indicator expectations gives

$ E[X]=84 dot 6/55=504/55. $

This calculation needs no independence between triples. It also does not prove a triplet must exist. A positive expectation can coexist with a positive probability of zero. The parity proof supplies the guarantee that the expectation alone cannot.

= Checks, sources, and a question to try

The paper's arguments depend on three layers. The frequency identities and forced-card lemma prove completion. Completion proves the substitution guarantee. The triplet bound is independent of that chain and needs only an extra card. The chance calculation uses the forced frequency profile and uniform sampling.

The #link("https://github.com/arclabs561/games/tree/main/spot_it")[repository] retains the implementations and detailed result notes. Its plane module builds decks in two ways. Its missing-card module compares frequency recovery with an independent exact-cover search. Recorded checks cover all 1,596 removed pairs for order seven. The extension module checks the deficit identities and implements forced completion. The repair tests exercise each possible lost row. These finite checks support the implementations. The proofs above explain why the guarantees hold beyond the checked examples.

The construction and interpretation follow the finite-geometric account in M. Bourrigan's #link("https://images.math.cnrs.fr/freeze/Dobble-et-la-geometrie-finie.html")[Dobble et la géométrie finie] (2011). Bose's “Mathematical theory of the symmetrical factorial design,” _Sankhyā_ 8 (1947), supplies the odd-order parity bound. Segre's “Ovals in a finite projective plane,” _Canadian Journal of Mathematics_ 7 (1955), supplies the conic classification.

Vanstone's extendability result is stated in dual form in Erdős, Mullin, Sós and Stinson, #link("https://renyi.hu/~p_erdos/1983-05.pdf")[Finite linear spaces and projective planes] (1983), Lemma 2.1. Fowler's #link("https://doi.org/10.7907/d8gp-ka37")[Topics in Linear Spaces and Projective Planes] (1984), Theorem 1.1, gives the stronger general threshold. The repository's proof notes distinguish these cited results from the elementary odd-order proof reproduced here.

*Try it.* Remove cards 1 and 2 from the seven-card table. Recover both without referring to the removed rows. Then try the parity proof with five cards of four pictures each and a sixth card available. Which number must be even, and where does the contradiction occur?

*Check.* Pictures b and c force a b c, while d and e force a d e. In the second problem, a hypothetical five-card hand without a triplet uses every picture twice. The sixth card would have to cover five cards in pairs. The same obstruction guarantees a triplet. For even order the corresponding hand size is even, so this particular contradiction disappears. A failed proof at that boundary is not a theorem about what must happen there.
