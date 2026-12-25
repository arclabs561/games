You hold **1, 2, 3, 4, 7, 8, 9**. The center shows **6, 7, 8, 9**. Two cards in your hand that make ten both come out. A center card can make ten with one of yours, but only yours comes out. The center card stays for anyone to use again. The player with fewer cards left wins.

Play your 1. Both nines make ten with it. Should you use your own 9 or the one in the center?

Use your own. Then take 2 + 8 and 3 + 7, and let the center 6 erase your 4. Nothing is left. Use the center 9 instead and your own 9 is stranded, because it needed your only 1. Take every center match first and you finish holding 7, 8 and 9.

**Take pairs from your hand before using the center.** No other order of play leaves fewer cards, whatever the deal ([why](classroom.md#why-hand-pairs-first-minimizes-the-score)). The center cards are what make this a choice. Without them, as in the original version of the game, every order of pairing leaves you the same cards.

**When does it matter?** Look for a ten in your own hand whose twin is on the table: you hold 1 and 9, and the center shows a 9 but no 1, or a 1 but no 9. That happens in {{printed_choices.matters_rate:.2%}} of hands. In all the others, any order leaves the same number of cards.

How much is the rule worth? Play the same five deals twice against someone who takes hand pairs first and misses nothing. Play once in the way shown, then again as well as they do.

| How you play | Cards left per hand | Matches that go better the second time |
|---|---:|---:|
| Hand pairs first | {{printed_cards_left.optimal:.2f}} | — |
| Any legal pair, at random | {{printed_cards_left.random:.2f}} | {{printed_random_change.improved:.2%}} |
| Every center match first | {{printed_cards_left.center:.2f}} | {{printed_policy_change.improved:.2%}} |
| Hand pairs first, but never spotting 3 + 7, even with the center | {{printed_choices.forgotten_pair_left:.2f}} | {{printed_choices.forgotten_pair_match.improved:.2%}} |

**Missing one pair of different numbers costs more than the worst order of play.** Any of 0 + 10, 1 + 9, 2 + 8, 3 + 7 and 4 + 6 costs the same. So learn to spot the tens first, and then which one to take.

The first three players keep going until no pair is left. No order of play leaves more cards than taking center matches first, so {{printed_policy_change.improved:.2%}} is the most the rule can gain for anyone who finds every pair. These are [exact counts](classroom.md#which-matches-does-the-rule-change) for made-up players. We have no records of children playing.

Erase is Game 9 in *Math Fact Fluency* by Jennifer Bay-Williams and Gina Kling, written for classrooms. We analyze the companion instructions, which add the four center cards and score the number of cards left. The original teacher page uses seven dice or cards and scores the sum left.

Clearing every card is a different question. Even with perfect play, {{pairs.zero.percent:.2f}}% of deals under the printed rules leave cards behind. Let any number of hand cards add to 10, with at most one center card at a time, and that share drops to {{addition.zero.percent:.2f}}%. With no limit on center cards it is {{addition_any_center.zero.percent:.2f}}%. A lower rate alone cannot tell us which version makes a better classroom game.

Now allow subtraction and multiplication too. A zero can take any spare cards with it: multiply them by zero and add the result to your 10. Counting every deal under these rules leaves only {{deals.stuck}} stuck deals out of {{deals.total}}, about one in {{deals.one_in}}. Every other deal can be cleared in one group.
