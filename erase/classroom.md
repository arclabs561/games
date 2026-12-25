# Should I take the obvious pair?

Two cards that add to ten come out of your hand. A center card can make ten
with one of yours, but it stays in the center for anyone to use again. The
[full rules](docs/rules.md) fit on a card. Fewest cards left wins.

You hold **1, 2, 3, 4, 7, 8, 9**. The center shows **6, 7, 8, 9**.
Spend your 1 on the center 9 and your own 9 loses its only partner.
Instead, erase the three hand pairs 1 + 9, 2 + 8 and 3 + 7. Then use
the center 6 to erase your 4. Your score is zero.

**Take hand pairs first.** The center will still be there. Taking all its
matches first in this example leaves your 7, 8 and 9: a score of three.

The rule works at any table of two to four. Nobody else can take your cards
or use up the center, so nothing another player does changes your best move.

The center creates this decision. The original version of the game has no
center cards, and there every order of pairing leaves the same cards. With
three 4s and two 6s you finish with one 4 whichever cards you pair.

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

The rule also leaves the smallest sum, if your table scores the values of
the cards left. In each pair of values, only one value can have cards left
over, and it is the same one in every order of play. Fewer of them can
never add up to more.

On average a hand played this way keeps 2.71 cards. Picking legal pairs at
random keeps 2.94, and taking every center match first keeps 3.25. All
seven cards come out in only 3.98% of deals.

## Which hands need a second look?

Look for a ten in your own hand with one of its two numbers on the table.
You hold 1 and 9, and the center shows a 9 but no 1. Spend your 1 on the
center and your 9 may be stuck. The same goes for a center 1 and no 9.

If the center shows both numbers, both of yours will go. If it shows
neither, they can only go with each other. And 5 + 5 never matters: a
center 5 erases every 5 you have. In all those cases, any order leaves the
same number of cards.

So the sign is exact, and it turns up in 45.81% of hands. When it does,
between one and three cards are at stake, 1.18 on average.

## What does a missed pair cost?

The numbers so far are for players who find every ten. Now suppose a
player takes hand pairs first but never notices that 3 and 7 make ten,
in the hand or with the center.

| What goes wrong | Extra cards left per hand |
|---|---:|
| Never spots 3 + 7 | 0.79 |
| Takes every center match first | 0.54 |
| Never spots 5 + 5 | 0.35 |
| Picks any legal pair | 0.24 |

Missing one pair of different numbers costs more than the worst order of
play. Any of 0 + 10, 1 + 9, 2 + 8, 3 + 7 and 4 + 6 costs the same, since
the deck holds four of each number. Missing 5 + 5 costs less. Learning the missing pair improves 37.85% of
five-round matches against someone who misses nothing.

That suggests an order for teaching: first find the tens, then ask which
one to take. A player who misses the same pair every time is made up. A
child who misses a ten once may spot it on the next turn.

Run `python3 erase/printed_choices.py` for the exact counts.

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
The authors’ [teacher page](https://kcm.nku.edu/mathfactfluency/docs/Games/en/MathFactFluency-Game%209-Erase-teacher.pdf)
plays down scoring, leaves out time limits and asks students to say their
thinking aloud. “Why that 9?” is a good question to ask.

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
an old habit and once with hand pairs first. One habit takes all center
matches first. The other picks uniformly among the legal pairs on the table
each time, counting every physical card. The exact outcome changes are

| Before | After | From center first | From any legal pair |
|---|---|---:|---:|
| Loss | Win | 15.29% | 4.39% |
| Loss | Tie | 8.68% | 6.54% |
| Tie | Win | 7.03% | 6.15% |
| Same result | Same result | 68.99% | 82.91% |

Center-first is the worst habit available to a player who keeps going until
no pair remains. If only one value of a pair is in the center, it uses that
card on every partner in your hand and strands all the cards that needed
them. If neither or both are in the center, order does not matter. So 31.01%
is a ceiling. A player who picks pairs carelessly gains 17.09%.

Taking hand pairs first never raises your leftover count on any deal. It
therefore cannot worsen the match result. The unchanged cases can still
save cards, just too few to change who wins. Drawing new hands for
each policy would obscure which particular matches it changes.

Run `python3 erase/report.py printed_policy_change printed_random_change` to
regenerate the exact integer weights in `results.json`. For each complementary pair of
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
that falls to about one in 204,722. These figures concern clearing all seven.
Who wins also depends on how the other players use their cards.

The proofs that some deals can never clear, and what the computer checked, are in
[the proof notes](proof-notes.md).
