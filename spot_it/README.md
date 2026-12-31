# Spot It

Two cards are supposed to have one picture in common. On a [list copied from a real box](results/observed.md#can-the-cards-correct-a-reading-error), five pairs had none and seven had two. Can you [find and fix the error without seeing the cards](../QUESTIONS.md#spot-it)?

[Paper](https://github.com/arclabs561/games/releases/latest/download/spot_it.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/spot_it-phone.pdf)

![Two round cards with eight generic symbols each, shapes in colors; exactly one symbol, a gold square, is on both cards and is circled with a dashed line on each.](figures/pair.svg)

*Here the match is the gold square. Both its shape and its color have to agree.*

You can even reconstruct the two cards left out of the box. Count how often each symbol appears on the 55 cards. One appears six times. It belongs on both missing cards. Fourteen others appear seven times. If two of those never appear together, they belong on the same missing card. That gives exactly one way to draw the pair. A program checks all 1,596 ways to remove two cards from the full deck.

## Rules as modeled

Spot It, sold as Dobble in Europe, has 55 round cards with 8 symbols on each. The rules say that "between any 2 cards, there is always 1—and only 1—matching symbol" ([rules](https://cdn.svc.asmodee.net/production-asmodeeaccess/uploads/2026/10/DobbleClassic_EN_Rules.pdf)).

- A **deck** is a list of **cards**, and a card is a set of **symbols**. A deck has the **Spot It property** if every two of its cards share exactly one symbol.
- A **projective plane of order n** is a deck of n² + n + 1 cards with n + 1 symbols each, using n² + n + 1 symbols, in which every two symbols also appear together on exactly one card. For n = 7 that is 57 cards of 8 symbols on 57 symbols.
- The box has 55 cards. People who counted the symbols found 57 ([a list of the 57](https://www.markporthouse.net/spot-it-dobble-symbol-list); [Tangente](https://tangente-mag.com/en/articles/the-geometry-behind-dobble)). Asked about the two missing cards, the publisher answered on the Tric Trac forum that practical production reasons led them to print 55 cards, not 57, and that every box holds the same 55 ([forum, 2011](https://forum.trictrac.net/t/dobble-et-la-geometrie-finie/95005)).

Below, the 55-card deck is the plane of order 7 with two cards removed. The section "Does every such deck extend to the plane?" shows that no other deck is possible: any 55 cards of 8 symbols from 57 symbols with the Spot It property arise in this way.

## Results

Exact unless marked. The last column links the note in [`results/`](results/README.md) that holds the detail.

| Result | How it is known | Detail |
|---|---|---|
| Fields of 4, 8, 9 and 16 elements | Exact: every field axiom checked on all pairs and triples | [constructions](results/constructions.md) |
| Planes of orders 2 to 13 (prime powers) | Exact: every pair of cards and of symbols checked, two constructions | [constructions](results/constructions.md) |
| The slope construction mod n fails for composite n | Exact, by checking every pair | [constructions](results/constructions.md) |
| The missing cards and their uniqueness | Proof (Lemmas 2 and 3); checked on all 1,596 removals for order 7 by two methods | below; [proofs](results/proofs.md) |
| Every family of n² or more cards on n² + n + 1 symbols extends uniquely | Proof (Theorem 4), agreeing with Vanstone and Fowler; identities checked on random subfamilies; exhaustive for orders 2 and 3 | [proofs](results/proofs.md) |
| 55 cards of 8 symbols need at least 57 symbols | Proof (Lemma 2) | [proofs](results/proofs.md) |
| Maximal families of order 3 | Exhaustive search | [extension](results/extension.md) |
| Large maximal families of orders 4, 5 and 7 | Seeded random search; lower bounds only | [extension](results/extension.md) |
| Uniqueness of the planes of orders 2, 3 and 4 | Exhaustive count of completions against the automorphism counts | [extension](results/extension.md) |
| Orders 6, 10 and 12, uniqueness for 7 and 8 | Cited (Bruck–Ryser; Lam et al.; Hall; Hall, Swift and Walker) | [extension](results/extension.md) |
| Chances in the table | Exact, by counting; two of them also by listing pairs and triples | [chances](results/chances.md) |
| Nine cards always hold a triplet | Proof (Bose's parity argument), and exhaustive count | [chances](results/chances.md) |
| The sets of eight cards with no triplet are the conics | Exhaustive comparison with every quadratic form, as Segre's theorem predicts | [chances](results/chances.md) |
| Missing pictures in observed boxes | Published reconstructions agree apart from STOP versus hammer; a checked scan corrects one misread picture | [observations](results/observed.md) |
| Three substitutions can be corrected even after one card is lost | Hand proof from Theorem 4; repair tested with every choice of the lost card | [missing rows](results/observed.md#what-if-a-card-is-missing-too) |
| Spread of the strategy paper's fair-race model | Exact moments give SD 3.84 rounds; the reported 22.72 is impossible on its 28–55 range | [source checks](results/observed.md#does-the-strategy-paper-establish-an-advantage) |

## How the results are checked

- **Two constructions.** `plane.py` builds the coordinate plane PG(2, q) two ways for every prime power q up to 13, and checks each from the definition: every pair of cards shares one symbol and every pair of symbols lies on one card. The field axioms behind the slopes are checked on every pair and triple of elements (`field.py`).
- **Two methods for the missing cards.** Counting symbols and an exact-cover search that shares no code with it agree on every one of the 1,596 ways to remove two cards from the plane of order 7, and on every pair for the orders 2, 3, 4, 5, 8 and 9.
- **Proofs against counts.** The identities of Lemma 2 are checked on random subfamilies, and Theorem 4 exhaustively for orders 2 and 3. The planes of orders 2, 3 and 4 are counted by exhaustive search and agree with the counts that their automorphism groups predict.
- **Chances.** Two of the chances are also computed by listing pairs and triples, and the Triplet counts are checked against a count by hand and the number of conics.
- **The figures.** A test checks that the committed SVGs are what `figures.py` draws. The figure of the missing cards recovers them by counting and asserts that they are the cards removed.
- **The opening.** A test checks its deck size and removal count against a constructed plane. It also checks that an incorrect deck size fails, even when that number appears elsewhere.
- **Damaged and missing rows.** The repair tests remove each of the 55 cards in turn, then place three substitutions on one, two or three surviving rows. They also test the bounds for zero, one and two substitutions, and reject repairs outside the stated budget.

CI runs the tests in `tests/test_spot_it*.py`.

## Which decks have the Spot It property?

The projective planes of every prime-power order q up to 13, built in two ways. One uses coordinates over the field with q elements; the other is the slope construction that most deck generators use. For q = 4, 8 and 9 the arithmetic is that of a finite field built from polynomials (`field.py`). With plain arithmetic mod n, the slope construction works only for prime n. For n = 6, for instance, 180 of the pairs of its 43 cards share no symbol and 144 share two or more. The table for n = 4 to 12 is in [constructions.md](results/constructions.md).

## Which two cards are missing?

Count how many cards show each symbol. In a 55-card deck one symbol is on 6 cards, fourteen are on 7 and the other 42 are on 8. The symbol on 6 cards is on both missing cards. Each missing card holds it and seven of the fourteen symbols seen 7 times. Two of the fourteen belong to the same missing card exactly when no card in the deck shows both. So the rule "never together" sorts them into two groups of seven.

Counts alone do not reconstruct the pair. They leave C(14, 7) / 2 = 1,716 ways to divide the fourteen symbols between two unnamed cards. Every division repairs the symbol counts. Only one also repairs the pairwise matches. The "never together" rule supplies the information the counts lose; a test enumerates all 1,716 divisions for a sample removal.

The answer is unique: no other card of 8 symbols from the 57 shares exactly one symbol with each of the 55 cards. Lemmas 2 and 3 ([proofs.md](results/proofs.md)) prove both claims. `missing.py` checks them on every one of the C(57, 2) = 1,596 ways to remove two cards from the plane of order 7, and on every pair for the orders 2, 3, 4, 5, 8 and 9. A second method, an exact-cover search that shares no code with the counting, lists every set of n + 1 symbols that meets each remaining card once. In every case it returns the two removed cards and nothing else.

![A grid of the 57 symbols, each with the number of the 55 cards that show it: 42 symbols show 8, fourteen show 7 and one shows 6. The fourteen are shaded in two colors by the missing card they belong to, the one on 6 cards is outlined, and the two missing cards are drawn on the right.](figures/missing.svg)

*Two cards removed at random (seed 0) from the plane of order 7. Counts and co-occurrence give them back: the symbol on 6 cards is on both, and "never together on a card" splits the fourteen on 7 cards into two groups of seven.*

## Does every such deck extend to the plane?

Yes. Any 55 cards of 8 symbols, drawn from 57 symbols, with the Spot It property, complete to a projective plane of order 7 on the same 57 symbols in exactly one way (Theorem 4). No card list is needed: the symbol counts 6, 7 and 8 above are forced. More generally, on n² + n + 1 symbols every such family of at least n² cards completes, uniquely, and for odd n so does every family of n² − 1 cards: for order 7, any 48 or more cards. The bound n² is Vanstone's, in dual form, and Fowler proves n² − 1 for every n.

The matching rule alone does not force a plane. Put one shared star on every card and give each card seven symbols used nowhere else. All 55 cards match once, but use 1 + 55 × 7 = 386 symbols. You could keep adding such cards forever. The observed 57-symbol alphabet rules out this construction. This is why the completion claim specifies the alphabet size.

The count of Lemma 2 also shows that 55 cards of 8 symbols need at least 57 symbols. Unless all 55 share one symbol, exactly 57 are used. A maximal family other than a plane has at most n² − 1 cards, or n² − 2 when n is odd. For order 7 there is one of nine cards on 36 symbols, built from the complete graph on 9 vertices. Seeded random searches found maximal families of 13, 19 and 37 cards for orders 4, 5 and 7, lower bounds only. `extend.py` confirms by counting that the planes of orders 2, 3 and 4 are unique. Order 12, a deck of 157 cards, is the smallest order still open. Detail, with the cited results on which orders exist: [extension.md](results/extension.md).

## What does the real deck look like?

The snowman belongs on both missing cards. [Scott Harper](https://harper-scott.github.io/dobble.html) gives one of them a hammer where [Collin Park](https://collinpark.blogspot.com/2013/06/but-wait-spot-it-has-only-55-cards.html) gives it STOP. Both readings make sense. In [Mario Bergeron's dataset](https://www.kaggle.com/datasets/grouby/dobble-card-images), card 39 shows a hammer in the scan and STOP in the slide version. The other seven pictures agree.

Transcribing the 55 scanned cards produced one mistake. A tiny snowman looked like a lightbulb. Five pairs had no match. Seven had two. **Every broken pair involved card 50.** The five partners that lost a match all showed a snowman. The seven that gained a match all showed a lightbulb. The deck told us which picture to change.

The full-size scan confirmed the correction. All 1,485 pairs now match exactly once. Both recovery methods give [the published missing cards](results/observed.md#which-pictures-are-missing). With the rows and symbol names fixed, the box can [correct any three substitutions](results/observed.md#how-many-errors-can-the-deck-correct). Four can leave a tie.

Lose one card and those three substitutions can still be corrected among the 54 survivors. The [surviving rows determine their full plane](results/observed.md#what-if-a-card-is-missing-too). They cannot say which of its three absent cards was lost from the box and which two were never printed.

## What are the chances in the game?

Deal seven cards with no symbol on three of them. In the full deck you can always choose an eighth that keeps it that way. In the box, one such hand in 25 leaves you stuck. Draw the eighth at random and your chance is exactly 1/50 either way. [Why do the odds agree?](results/chances.md#can-you-tell-two-cards-are-missing)

The mini-game Triplet asks for three cards with a common picture. Every pair matches, but that does not guarantee a triplet. Try cards A, B, C and D below, drawn from a complete 13-card deck with four pictures per card. Their six pairwise matches all differ. Add E and two triplets appear. Can you find both?

![Five cards from a 13-card deck, each with four numbered pictures. Below them, dots A to E represent cards. Lines labeled 1 and 6 pass through E and join A to B and C to D respectively. The other four pairwise matches lie on separate lines.](figures/triplet.svg)

*E puts picture 1 on A, B and E, and picture 6 on C, D and E. Each dot represents a card. Each line joins cards that show its picture. A triplet is three dots on one line.*

In this small deck, every fifth card creates a triplet. In the ordinary box, nine cards guarantee one, so Triplet cannot stall while nine cards are out. The [pairing proof](results/chances.md#why-nine-cards-force-a-triplet) explains the bound. Geometry also describes the largest hands without a triplet and gives their exact count. The [counts and their derivation](results/chances.md) include the 6/55 chance for three random cards, unchanged when two cards are removed.

Hummert and Krause heard 66 repeats in ten games. Does allowing for the dependence between overlapping windows explain the excess? The corrected standard deviation changes only from 6.60 to 6.48. A bigger issue is that one game supplies 15 of the repeats. [The ten-game comparison](results/observed.md#does-correcting-the-dependence-explain-the-extra-repeats) shows what survives the correction and why the study cannot identify a psychological advantage.

| Question | 57 cards | 55 cards |
|---|---:|---:|
| Chance that three cards drawn show a common symbol | 6/55 = 0.1091 | 6/55 = 0.1091 |
| Chance that 8 cards drawn have no symbol on three of them | 16,758/1,652,411,475 ≈ 0.00001 | 98/9,663,225 ≈ 0.00001 |
| Chance that 9 cards drawn have no symbol on three of them | 0 | 0 |

## Data

| Source | What | License | Committed |
|---|---|---|---|
| [Dobble Card Images](https://www.kaggle.com/datasets/grouby/dobble-card-images) | deck 03 scans, deck 01 comparison, symbol names and 57-card mapping | listed as unknown | checksums only |
| [Hummert and Krause (2024)](https://www.gathering4gardner.org/g4g15gift/ExchangeArchive-SpottedIt-G15-013-1.pdf) | ten game lengths and counts from Tables II and III | unknown | numerical observations and calculations |
| [Rules of Dobble](https://cdn.svc.asmodee.net/production-asmodeeaccess/uploads/2026/10/DobbleClassic_EN_Rules.pdf) (Asmodee) | the Spot It property and the mini-games | publisher's copyright | no; quoted only |

The figures use generic symbols. Run `python -m spot_it.box DIR` with the two label files from the [scan check](results/observed.md#checking-the-scans) in `DIR`. The other checks build their decks from the planes.

## Sources

- R. C. Bose, Mathematical theory of the symmetrical factorial design, *Sankhyā* 8 (1947) 107–166: a set of points of the plane of odd order q with no three on a line has at most q + 1 points.
- R. H. Bruck and H. J. Ryser, The nonexistence of certain finite projective planes, *Canadian Journal of Mathematics* 1 (1949) 88–93.
- N. G. de Bruijn and P. Erdős, On a combinatorial problem, *Indagationes Mathematicae* 10 (1948) 421–423: on v points there are at most v sets every two of which share exactly one point. In card terms, a deck with the Spot It property has no more cards than symbols.
- K. N. Majumdar, On some theorems in combinatorics relating to incomplete block designs, *Annals of Mathematical Statistics* 24 (1953) 377–389, and J. R. Isbell, An inequality for incidence matrices, *Proceedings of the AMS* 10 (1959) 216–218: the same bound when every two sets share the same number of points, the nonuniform Fisher inequality.
- M. Deza, Solution d'un problème de Erdős–Lovász, *Journal of Combinatorial Theory B* 16 (1974) 166–167: more than k² − k + 1 sets of size k every two of which meet in exactly one point all share that point.
- M. Hall, Uniqueness of the projective plane with 57 points, *Proceedings of the AMS* 4 (1953) 912–916, and its correction, 5 (1954) 994–997; M. Hall, J. D. Swift and R. J. Walker, [Uniqueness of the projective plane of order eight](https://www.ams.org/journals/mcom/1956-10-056/S0025-5718-1956-0084142-0/S0025-5718-1956-0084142-0.pdf), *Mathematical Tables and Other Aids to Computation* 10 (1956) 186–194, which credits order 7 to the combined results of W. A. Pierce and of Hall.
- B. Segre, Ovals in a finite projective plane, *Canadian Journal of Mathematics* 7 (1955) 414–416: for odd q every set of q + 1 points with no three on a line is a conic.
- S. A. Vanstone, The extendability of (r, 1)-designs, *Proceedings of the Third Manitoba Conference on Numerical Mathematics* (1973) 409–418, as stated in P. Erdős, R. C. Mullin, V. T. Sós and D. R. Stinson, [Finite linear spaces and projective planes](https://renyi.hu/~p_erdos/1983-05.pdf), *Discrete Mathematics* 47 (1983) 49–62, Lemma 2.1: in dual form, a family of at least n² cards on at most n² + n + 1 symbols extends to a plane of order n.
- J. C. Fowler, [Topics in Linear Spaces and Projective Planes](https://doi.org/10.7907/d8gp-ka37), PhD thesis, Caltech (1984), Theorem 1.1: in dual form, n² − 1 cards suffice for every n; one case rests on results of Bose and Shrikhande and of de Witte. The thesis also summarizes later bounds, by D. M. McCarthy and S. A. Vanstone (Embedding (r, 1)-designs in finite projective planes, *Discrete Mathematics* 19 (1977) 67–76) and by S. Dow, that are lower for large n.
- C. W. H. Lam, L. Thiel and S. Swiercz, The non-existence of finite projective planes of order 10, *Canadian Journal of Mathematics* 41 (1989) 1117–1123.
- M. Bourrigan, [Dobble et la géométrie finie](https://images.math.cnrs.fr/freeze/Dobble-et-la-geometrie-finie.html), *Images des Mathématiques* (2011): the game as a plane of order 7 with two cards removed.
- C. Hummert and B. Krause, [Spotted It! Strategies to Win Dobble](https://www.gathering4gardner.org/g4g15gift/ExchangeArchive-SpottedIt-G15-013-1.pdf), Gathering 4 Gardner 15 (2024): 6/55 for the chance that the symbol called at one card is called again at the next, for a full deck; the box gives the same value.
- The [rules of Dobble](https://cdn.svc.asmodee.net/production-asmodeeaccess/uploads/2026/10/DobbleClassic_EN_Rules.pdf) (Asmodee), for the mini-games The Tower, The Well and Triplet.

## Open questions

- What is the largest maximal family of order 7 that is not a plane? Random searches found 37 cards, and Theorem 4 allows at most 47.
- Does a plane of order 12, a deck of 157 cards, exist? It is the smallest order still open.
- Does checking recently called symbols first improve play? The ten-game observation has no randomized strategy comparison, and the proposed null model needs to account for how the two players select the next card.

## Usage

The code uses only the standard library. Times are from one run on a shared machine.

```bash
uv run python -m spot_it.field     # field axioms for 2 to 16 elements (under a second)
uv run python -m spot_it.plane     # both constructions, orders 2 to 13 (under a second)
uv run python -m spot_it.missing   # the missing cards, every pair, orders 2 to 9 (about 6 s)
uv run python -m spot_it.extend    # identities, maximal families, uniqueness, searches (about 35 s)
uv run python -m spot_it.chance    # the chances and the Triplet counts (about 12 s)
uv run python -m spot_it.source_checks  # exact checks of the strategy paper's model
uv run pytest tests/test_spot_it.py
uv run python -m spot_it.figures   # the figures in figures/ (under a second)
```

## Files

| File | Contents |
|---|---|
| `field.py` | Finite fields from irreducible polynomials, and a check of the field axioms |
| `plane.py` | Projective planes in coordinates and by slopes, and checks of the Spot It property |
| `missing.py` | The two missing cards, by counting and by an exact-cover search |
| `box.py` | The scanned deck, repair of up to three misread symbols with missing rows, and the plane's absent cards |
| `extend.py` | Deficits, forced cards, maximal families, uniqueness counts and random searches |
| `chance.py` | Shared-symbol chances, symbol counts, and sets of cards with no symbol on three |
| `source_checks.py` | Exact race lengths and dependence between overlapping repeat windows |
| `figures.py`, `figures/` | This README's figures, as SVG; a test checks they are current |
| `results/` | Notes with the detail behind each section, and [an index](results/README.md) |
