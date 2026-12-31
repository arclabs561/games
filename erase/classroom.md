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

So this sign marks every hand where the order can matter, and no others, and
it turns up in 45.81% of hands. When it does, between one and three cards are
at stake, 1.18 on average.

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
the deck holds four of each number. Learning the missing pair improves
37.85% of five-round matches against someone who misses nothing.

So first find the tens, then ask which one to take.

**Which tens does your child miss?** When a hand is over, look at the cards
left before you clear them away. Any two that make ten, or one that makes ten
with the center, is a ten nobody spotted. Write down which one. A child who
never spots 3 + 7 leaves one showing in 44.92% of hands, and at least once in
five rounds 94.93% of the time. The other pairs of different numbers show up
just as often, so if one keeps coming back, practice that one. Leave 5 + 5
out of the comparison: it shows up about half as often.

A real child may miss a ten once and spot it on the next turn. We have no
records of real games to say how common that is.

## Does that win a match?

One player takes hand pairs first. The other shares the same center. After
five rounds the lower total wins.

| Player using hand pairs first faces | Wins | Ties | Loses |
|---|---:|---:|---:|
| Another player using hand pairs first | 45.46% | 9.08% | 45.46% |
| A player taking all center matches first | 69.44% | 7.43% | 23.14% |

A better way of playing can still lose to a better deal. These opponents are
made up, and the table does not show which activity teaches more.
The authors' [teacher page](https://kcm.nku.edu/mathfactfluency/docs/Games/en/MathFactFluency-Game%209-Erase-teacher.pdf)
plays down scoring, leaves out time limits and asks students to say their
thinking aloud. "Why that 9?" is a good question to ask.

## Which matches does the rule change?

Play the same five deals twice against someone who always takes hand pairs
first. Play once with an old habit, then again with hand pairs first. One
habit takes every center match first. The other picks any legal pair at
random. The result changes this often:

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
save cards, just too few to change who wins.

These are exact counts over every deal. The [README](README.md#files) lists
the programs that make and check them.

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

The second pair decided it. The first could not have hurt you. When your
hand holds two separate pairs, take either one and the five cards left
still contain a pair. There are 1,550 such five-card hands, and all but one
can be cleared without the center. The exception is **1, 5, 8, 9, 9**, and
any center card rescues it. Try a center 1: can you use it with your own 1
and the 5? That leaves 9 + 9 − 8.

Under the printed rules 96.02% of deals cannot clear. With the extra
arithmetic that falls to about one in 204,722.
The proofs that some deals can never clear, and what the computer checked, are in
[the proof notes](proof-notes.md).
