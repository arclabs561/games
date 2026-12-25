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

## Seven cards, by hand

Outside those two kinds of hand and that exception, any seven nonzero
cards make ten together. The [paper](paper/erase.pdf) proves it in an
appendix. Two ideas do most of the work.

**Five cards always hide a zero.** Take any five cards from 1 to 10. Two
are equal, or two separate groups of them have the same sum. Suppose not.
Then the 32 ways to choose some of the cards have 32 different sums. Put a
plus or minus in front of each card instead. The 32 results are all odd or
all even, and all different, and each comes with its negative. So their
sizes are at least 1, 3, 5, up to 31, each twice, and their squares average
at least 341. But that average is the sum of the squares of the five cards,
at most 100 + 81 + 64 + 49 + 36 = 330.

**So a ten and five spare cards are enough.** If the hand holds a 10, or two
cards that make ten, five or six cards are left. Make their zero, multiply
it by whatever remains, and add it to the ten. Of the 10,854 hands, 9,804 go
this way.

In the other 1,050 no two cards make ten, so only a few mixtures of values
are possible. In all but ten hands, three or four of the cards make ten. The
cards left over usually contain two that are equal. The appendix lists the
recipes.
[hand_constructions.py](hand_constructions.py) follows the same cases on
every hand, and [verify_certs.py](verify_certs.py) checks each expression.

## Eight cards need no new base case

Every larger hand can be reduced by one card at a time, so only the seven-card
hands need a proof of their own.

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

## What the computer checks

Run `python3 erase/hand_constructions.py`. It follows the proof on every
eligible hand and checks each expression with a separate parser:

| Cards | Hands that make ten | Never makes ten | Subset-only exception |
|---|---:|---:|---:|
| Seven | 10,854 | 35 | 1 |
| Eight | 22,084 | 26 | 0 |

[make_certs.py](make_certs.py) searches for its own expressions for the same
hands, without using the proof. The two agree on which hands make ten. The
exception is confirmed by a third program that tries every way to combine
its cards. These checks cover the cases and recipes. The arguments between
them are for a reader to check.

## Related puzzles use different rules

The [24 Game counter](twenty_four.py)
uses all four cards, permits negative intermediate values, and distinguishes
fractional division, exact integer division and no division. Its usual
fractional rule permits division by any nonzero value. The
[Countdown counter](countdown.py) permits unused numbers, but every
intermediate result must be a positive integer: no fractions, zero or
negative intermediate values. These counts cannot be compared as though
they measured the same game.
