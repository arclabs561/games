# What are the chances in the game?

Exact chances for draws from the 57-card and 55-card decks, and the Triplet counts. The [Spot It README](../README.md) gives the short answers. Lemmas 1 to 3 and Theorem 4 are in [proofs.md](proofs.md); the cited works are listed under Sources in the README.

The counts below use the plane of order 7 (`chance.py`).

| Question | 57 cards | 55 cards |
|---|---:|---:|
| Chance that two cards drawn share a given symbol on 8 cards | 1/57 = 0.0175 | 28/1,485 = 0.0189 |
| The same, for a symbol on 7 cards | | 7/495 = 0.0141 |
| The same, for the symbol on 6 cards | | 1/99 = 0.0101 |
| Chance that three cards drawn show a common symbol | 6/55 = 0.1091 | 6/55 = 0.1091 |
| Chance that 8 cards drawn have no symbol on three of them | 16,758/1,652,411,475 ≈ 0.00001 | 98/9,663,225 ≈ 0.00001 |
| Chance that 9 cards drawn have no symbol on three of them | 0 | 0 |
| Expected number of three-card sets with a common symbol among 9 cards | 504/55 = 9.16 | 504/55 = 9.16 |

- **A symbol's count.** If the two missing cards were chosen at random from the 57, a given symbol would be left on 8 cards with chance 14/19, on 7 with chance 14/57 and on 6 with chance 1/57. These are the shares 42, 14 and 1 out of 57.
- **Three cards.** Removing up to two cards leaves the three-card chance at exactly 6/55. In the full deck, given two cards, the third must show their common symbol, and 6 of the other 55 cards do. By inclusion and exclusion, the triples that avoid two removed cards number 3,192 − 2 · 168 + 6 = 2,862 out of 29,260 − 2 · 1,540 + 55 = 26,235. The ratios 3,192/29,260, 168/1,540 and 6/55 are all equal, so the result is 6/55 too. Removing three cards changes it slightly: 2,705/24,804 if the three share a symbol, 451/4,134 if not. Hummert and Krause (2024) give 6/55 for the chance that the symbol called at one card is called again at the next, computed for a full deck; the box gives the same value.
## From cards to points

In the [small example](../README.md#what-are-the-chances-in-the-game), A and B share picture 1. Draw them as two points on the line named 1. Card E also shows 1, so its point lies on the same line. Repeat for every picture. Three points on one line mean three cards sharing that picture.

This exchanges the two roles in the plane construction. A card becomes a point, and a picture becomes the line containing all cards that show it. This exchange is called **duality**. A set of points with no three on a line is an **arc**. Choosing a hand without a triplet is therefore exactly the problem of choosing an arc.

For a coordinate check, take the construction of order 3. Cards A, B, C and D have vectors (0, 0, 1), (1, 0, 0), (1, 1, 1) and (1, 2, 1). Each satisfies xz = y² modulo 3. These are all the points on that conic. Card E has vector (1, 0, 1), which fails the equation. Tests enumerate every set of four and five cards in this 13-card deck. The fours without a triplet are exactly the conics. No five avoid a triplet.

## Why nine cards force a triplet

In the ordinary mini-game, nine cards lie face up. Suppose none of their pictures appeared on three cards. Each card matches the other eight in eight different pictures, using all its pictures. Each used picture therefore appears exactly twice among the nine.

Take any tenth card from the box. It matches each of the nine once. Each picture on it accounts for either two matches or none. Those pairs would have to cover nine cards. Nine is odd, so the supposed hand cannot exist.

**Did we need the tenth card?** Make a deck of just nine cards. Give each pair its own picture, printed only on those two cards. That takes 36 pictures. Each card has eight, each pair matches once and there is no triplet. The rule that saves the game comes from a card we never turned over.

This is the dual of Bose's 1947 parity argument. It bounds an arc by eight points. Eight-card hands without a triplet do exist. Segre's theorem identifies all of them in this plane as **conics**, the zero sets of nondegenerate quadratic forms over the field with seven elements. The program separately enumerates the hands and the quadratic zero sets and checks that they agree. The count is 16,758.

The counts of k-card sets with no symbol on three cards, for k = 0 to 9, by exhaustive search:

| Cards drawn | Hands from 57 cards | Hands from 55 cards |
|---:|---:|---:|
| 0 | 1 | 1 |
| 1 | 57 | 55 |
| 2 | 1,596 | 1,485 |
| 3 | 26,068 | 23,373 |
| 4 | 234,612 | 202,566 |
| 5 | 938,448 | 779,688 |
| 6 | 1,094,856 | 874,650 |
| 7 | 134,064 | 102,900 |
| 8 | 16,758 | 12,348 |
| 9 | 0 | 0 |

For up to five cards the 57-card counts match a count by hand (57 · 56 · 49 · 36 · 20 / 5! for five). The 8-card count equals q⁵ − q², the number of conics of the plane of order q = 7. The 7-card count is eight times it: two conics share at most four points, so the seven-card subsets of the 16,758 sets of eight are all different, and the code confirms that they are all 134,064 sets of seven. The 55-card counts were computed for two different pairs of removed cards and agree. The symmetries of the plane take any pair of cards to any other, a standard fact, so every pair gives the same counts.

## Can you tell two cards are missing?

Deal seven cards with no symbol on three of them. Can you choose an eighth that keeps it that way?

- **Full deck.** Always, in exactly one way. Each of the 16,758 good eights contains eight sevens. Two eights cannot share a seven, by the conic argument above. That accounts for all 134,064 sevens.
- **Box with two cards missing.** Of 102,900 good sevens, only 8 × 12,348 = 98,784 still have their eighth card. The other 4,116 are stuck. That is exactly one hand in 25.

Now **draw** the eighth card instead of choosing it. In the full deck your one useful card is among 50. In the box, 24 times out of 25 it is among 48, and the other time it is gone. Multiply 24/25 by 1/48. The chance is **1/50 in both decks**. A player who can look through the remaining cards will notice a difference that a player drawing blind cannot see in the average.

### Why the coincidences keep happening

Erase the names of the pictures but keep track of which pictures match. Every pattern among a fixed number of randomly drawn cards, up to 55, has the same probability in both decks. This includes a triplet, the absence of any triplet, and the entire arrangement of matches within the draw.

First take out two cards *at random*, then draw your hand. Shuffle the full deck and set aside the first two cards face down. Taking the next seven is as good as taking the first seven. The argument works for any hand size that fits.

Why does it work for **any particular** pair missing from the box? In the [plane construction](constructions.md), read cards as points by duality. Two distinct points are represented by independent vectors of three coordinates modulo 7. Complete them to a basis. Do the same for the pair you want them to become. The invertible linear map carrying the first basis to the second carries lines to lines, so it renames the cards and symbols without disturbing a single match. Every pair of deletions therefore gives the same answer as the random pair.

Three deletions break the argument. No renaming can carry three cards with one common symbol to three with three different pairwise matches. The two different fractions for three deletions above are the first place to look. And asking about a **named** picture, or about what remains outside the hand, breaks the symmetry even earlier.
