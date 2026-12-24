# Proof notes for Erase

These notes back the [exact counts](README.md#results) for the version of Erase that allows
addition, subtraction and multiplication. For how to play, see
[Should I take the obvious pair?](classroom.md).

## Two kinds of hand that never make ten

The following impossibility arguments use addition, subtraction and
multiplication, with each card used at most once and no division.

**Multiples of three.** Adding, subtracting or multiplying multiples of
three gives another multiple of three. No expression from these cards
can equal ten, even if some cards are unused.

**Multiples of four and at most one odd card.** A branch of an expression
without the odd card is a multiple of four. Follow the branch containing
the odd card toward the final answer. Adding or subtracting a multiple
of four preserves oddness. Multiplying by one of them produces a multiple of
four, which stays a multiple of four thereafter. The answer is odd or
divisible by four, whereas ten is neither. Again, leaving cards unused
cannot help. These arguments allow cards valued zero as multiples of both
three and four.

## Why the extra seven prevents ten

The hand `1 6 6 7 7 7 7` is different: `1 + 7 + 7 + 7 - 6 - 6 = 10`
uses six of its cards. Suppose an expression using all seven made ten.
Replace every seven by zero and both sixes by minus one. The expression
keeps its remainder modulo seven. It now has three nonzero inputs,
each of magnitude one.

A branch with k nonzero inputs has magnitude at most k, for k at most
three. Sums and differences satisfy the triangle inequality. A product
with a and b nonzero inputs on its sides has magnitude at most ab,
which is less than a + b when 1 ≤ a + b ≤ 3. A strict deficit cannot
disappear farther up the tree. Since only +3 between -3 and +3 is
congruent to ten modulo seven, all three inputs must contribute +1
through sums and differences, with no multiplication above any of them.

Back in the original expression, their contribution is therefore
`1 - 6 - 6 = -11`. The four sevens must supply 21. If no multiplication
occurs, four signed sevens sum to an even multiple of seven, never 21.
Otherwise, every product contains only sevens and is divisible by 49.
At most two sevens remain outside products; their signed sum is one of
0, ±7 or ±14 modulo 49. None is 21. This contradiction proves the
whole-hand impossibility. It does not make the hand a dead deal: the
six-card subset above still makes ten.

## Eight cards need no new base case

Every larger hand can be reduced by one card at a time, so only the 10,855
seven-card cases need checking, including the exception. The certificate
archive also covers the eight-card hands, 32,939 cases in all, as a
separate check.

Reserve one card not divisible by three. Also reserve a 2, 6 or 10 if
possible, otherwise two odd cards. At most three cards are reserved,
and any hand retaining them stays outside both kinds of hand above.

From eight cards, at least five remain free. Since the deck has only four
of each value, two different values must be free. Choose the two smallest
distinct ones, a < b. Replace them by their difference b − a. The result
is a legal card value, and the reserved cards remain.

Could the difference create a fifth copy? Four existing copies would
include a free one. It cannot be below a or strictly between a and b.
Since b − a < b, it must equal a. Removing a before adding the difference
keeps its count at four. This is why choosing the two smallest distinct
values matters.

If the replacement gives the exceptional seven-card hand, instead pair
a free seven with a different free card. The original had at least three
sevens and a six, so at most one seven was reserved. Five free cards
ensure a different free value. The replacement difference is at most
six. At most three sevens remain, so the exception is gone. No other
value can gain a fifth copy. Any value occurring four times originally
would leave at least three copies after the first replacement. In the
exception only seven occurs at least three times.

Now use the seven-card result repeatedly. Whenever the smaller hand's
expression uses the new card, substitute the difference that made it.
Every original card occurs once. The proof works up to the full deck.
The seven-card constructions still need their case checks.

## A second construction for seven cards

[hand_constructions.py](hand_constructions.py) holds a
table-based construction separately from [make_certs.py](make_certs.py).
Its seven-card case splits build expressions from small identities and
equal subset sums; its eight-card step replaces two different cards by
their positive difference, then expands that difference back afterward.
Run `python3 erase/hand_constructions.py` to check its tables and every
eligible base hand with [verify_certs.py](verify_certs.py):

| Cards | Whole-hand witnesses | Never makes ten | Subset-only exception |
|---|---:|---:|---:|
| Seven | 10,854 | 35 | 1 |
| Eight | 22,084 | 26 | 0 |

Tests check both constructions with the same independent expression
checker, including exact card usage and coverage of both base sizes.
They also reproduce the exceptional hand's impossibility using the
separate pairwise-move enumerator. These are finite verification results.
The short impossibility proofs above are checked separately; passing the
construction checks does not certify every sentence of a
longer hand proof. The [paper](paper/erase.pdf) now uses the reduction above for its induction.
Its seven-card base remains computer-checked.

## Related puzzles use different rules

The [24 Game counter](twenty_four.py)
uses all four cards, permits negative intermediate values, and distinguishes
fractional division, exact integer division and no division. Its usual
fractional rule permits division by any nonzero value. The
[Countdown counter](countdown.py) permits unused numbers, but every
intermediate result must be a positive integer: no fractions, zero or
negative intermediate values. These counts cannot be compared as though
they measured the same game.
