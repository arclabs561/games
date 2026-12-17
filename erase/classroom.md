# Should I take the obvious pair?

You hold **1, 2, 3, 4, 7, 8, 9**. The center shows **6, 7, 8, 9**.
Spend your 1 on the center 9 and your own 9 loses its only partner.
Instead, erase the three hand pairs 1 + 9, 2 + 8 and 3 + 7. Then use
the center 6 to erase your 4. Your score is zero.

Under the [printed rules](docs/rules.md), **take hand pairs first**.
The center stays available. Taking all its matches first in this example
leaves your 7, 8 and 9: a score of three.

## Why hand pairs first minimizes the score

Consider only the 4s and 6s. No other hand values can erase either one.
If neither value appears in the center, pair as many as possible and keep
the excess. If both appear there, every card can disappear. If the center
has only 6s, each hand 6 needs a hand 4; reserve those 4s for hand pairs,
then erase any remaining 4s with the reusable center 6. Reverse the roles
when the center has only 4s. This covers every possibility.

Apply the same argument separately to 0 and 10, 1 and 9, 2 and 8, and
3 and 7. For fives, two hand fives erase each other. An odd five stays
unless the center has a five; one center five erases any number of hand
fives. None of these groups competes for another group's cards. Their
minimum leftovers therefore add up to the minimum score for the hand.

## Does that win a match?

Deal two seven-card hands and one shared four-card center from four copies
of every value 0 through 10. Reshuffle the whole deck for each of five
rounds. Add each player's leftover counts; lower wins. The exact comparison
in [printed_match.json](printed_match.json) is:

| Player using hand pairs first faces | Wins | Ties | Loses |
|---|---:|---:|---:|
| Another player using hand pairs first | 45.46% | 9.08% | 45.46% |
| A player taking all center matches first | 69.44% | 7.43% | 23.14% |

Both policies continue until no legal pair remains. Center-first then takes
all available hand pairs. These are artificial opponents, not observations
of children. A better policy can still lose to a better deal. The table
does not establish that one classroom activity teaches more than another.

The exact counter allocates physical cards between both hands, the center
and the undealt deck. It combines the five complementary groups and the
fives, keeping the two scores together: players do not get independent
centers. It then combines five independent rounds. Integer weights sum to
`C(44,7) C(37,7) C(30,4)` per round for these deterministic policies.

Run `python3 erase/printed_match.py` to regenerate the result file.
`python3 erase/printed_check.py` checks it against 50,000 simulated matches
with seed 7321, accepting discrepancies within five binomial standard
errors. Tests also compare the optimal rule with exhaustive move search
on small hands and check that regenerated results match the saved file.

## Which matches does the rule change?

Keep both players’ cards and the center identical in each of five rounds.
Your opponent always takes hand pairs first. Play your own cards once with
center-first and once with hand-pairs-first. The exact outcome changes are

| Before | After | Share of matches |
|---|---|---:|
| Loss | Win | 15.29% |
| Loss | Tie | 8.68% |
| Tie | Win | 7.03% |
| Same result | Same result | 68.99% |

Taking hand pairs first never raises your leftover count on any deal. It
therefore cannot worsen the match result. The unchanged cases can still
save cards, just too few to change who wins. Holding the deals fixed shows
that the rule changes about three matches in ten. Drawing new hands for
each policy would obscure which particular matches it changes.

Run `python3 erase/report.py printed_policy_change` to regenerate the exact
integer weights in `results.json`. For each complementary pair of
values, count the allocations to both hands, center and undealt deck.
Retain both of your resulting score gaps against the same opponent.
Combine the six value classes subject to the hand and center
sizes, then convolve five fresh rounds. Tests recover both earlier match
marginals and enumerate every deal of a smaller physical deck separately.

## Now allow more arithmetic

Keep the same hand but replace the center with four fives. Under the printed
rules the three hand pairs leave the 4. Now allow larger groups using
addition, subtraction and multiplication:

```text
(1 + 9) + ((2 + 8) - (3 + 7)) × 4 = 10.
```

All seven hand cards disappear, with no center card used. The two sums of
ten make zero when subtracted. Multiplying that zero by a spare card leaves
zero; adding it to ten leaves ten. Several spare cards can go into that
product, each used once. This construction needs cards to make both the
zero and the ten; a spare card alone is not enough.

### Can the order of two pairs matter?

Keep the same seven cards. Put four tens in the center. Take 3 + 7.
You now hold **1, 2, 4, 8, 9**. Would you take 1 + 9 or 2 + 8?

Take 1 + 9 and the other three cards make 8 + 4 − 2 = 10. Take 2 + 8
and the 1, 4 and 9 cannot clear, even with the center 10. You may use
that 10 again in another group, but each group needs a hand card.

Surprisingly, the first move was safe whichever hand pair you took.
With two disjoint pairs available, taking one leaves five cards that
still contain a pair. Of the 1,550 possible such hands, only **1, 5,
8, 9, 9** needs help. Any one center value works. Try a center 1.
Can you use it with the other 1 and the 5? That leaves 9 + 9 − 8.
[The check](../tests/test_erase.py) tries all eleven center values.

The [exact counts](README.md#results) put this in perspective. Under
printed rules 96.02% of deals cannot clear. With the extra arithmetic
that falls to about one in 204,722. These figures concern scoring zero.
Who wins also depends on how the other players use their cards.

## Boundaries of the larger results

The following impossibility arguments use addition, subtraction and
multiplication, with each card used at most once and no division.

**Multiples of three.** Adding, subtracting or multiplying multiples of
three gives another multiple of three. No expression from these cards
can equal ten, even if some cards are unused.

**Multiples of four and at most one odd card.** A branch of an expression
without the odd card is a multiple of four. Follow the branch containing
the odd card toward the final answer. Adding or subtracting a multiple
of four preserves oddness. Multiplying by one produces a multiple of
four, which stays a multiple of four thereafter. The answer is odd or
divisible by four, whereas ten is neither. Again, leaving cards unused
cannot help. These arguments allow cards valued zero as multiples of both
three and four.

### Why the extra seven prevents ten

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

### Eight cards need no new base case

The earlier proof checked both seven and eight cards, then removed two
cards at a time. We can reduce the larger hand by one. This cuts the
finite premise from 32,939 cases to the 10,855 seven-card cases, including
the exception. The original certificate archive still checks both sizes.

Reserve one card not divisible by three. Also reserve a 2, 6 or 10 if
possible, otherwise two odd cards. At most three cards are reserved,
and any hand retaining them stays outside both modular families.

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

### What was checked in the proposed construction

[hand_constructions.py](hand_constructions.py) preserves the proposed
table-based construction separately from [make_certs.py](make_certs.py).
Its seven-card case splits build expressions from small identities and
equal subset sums; its eight-card step replaces two different cards by
their positive difference, then expands that difference back afterward.
Run `python3 erase/hand_constructions.py` to check its tables and every
eligible base hand with [verify_certs.py](verify_certs.py):

| Cards | Whole-hand witnesses | In either modular family | Subset-only exception |
|---|---:|---:|---:|
| Seven | 10,854 | 35 | 1 |
| Eight | 22,084 | 26 | 0 |

Tests check both constructions with the same independent expression
checker, including exact card usage and coverage of both base sizes.
They also reproduce the exceptional hand's impossibility using the
separate pairwise-move enumerator. These are finite verification results.
The short impossibility proofs above are checked separately; passing the
construction checks does not certify every sentence of the proposed
longer hand proof. The [paper](paper/erase.pdf) now uses the reduction above for its induction.
Its seven-card base remains computer-checked.

The related puzzles also use different rules. The [24 Game counter](twenty_four.py)
uses all four cards, permits negative intermediate values, and distinguishes
fractional division, exact integer division and no division. Its usual
fractional rule permits division by any nonzero value. The
[Countdown counter](countdown.py) permits unused numbers, but every
intermediate result must be a positive integer: no fractions, zero or
negative intermediate values. These counts cannot be compared as though
they measured the same game.
