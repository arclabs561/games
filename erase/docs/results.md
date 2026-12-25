| Result | Value | How it is known |
|---|---|---|
| Deals stuck under the printed rules (pairs that sum to 10) | {{pairs.zero.percent:.2f}}% | proved by hand, then counted over every deal (`count.py --pairs`) |
| Hands where the order of pairing can change your score, under the printed rules | {{printed_choices.matters_rate:.2%}} | exact count (`printed_choices.py`) |
| Deals stuck with addition only | {{addition.zero.percent:.2f}}% | exact count (`count.py --addition`) |
| The same, with any number of center cards in a group | {{addition_any_center.zero.percent:.2f}}% | exact count (`exact_variants.py`) |
| **Deals stuck with +, − and ×** | **{{deals.stuck}} of {{deals.total}}, about 1 in {{deals.one_in}}** | brute-force count (`count.py`); the classification is proved using the theorem on big hands |
| Groups needed to clear a deal | one: the whole hand plus at most one center card | proved using the theorem on big hands, which is proved by hand and checked on all {{certificates.by_size.7}} seven-card hands |
| Stuck hands without a 0 | caught by a remainder argument, mod 3 or mod 4 | proved using the theorem on big hands |
| Cards 1 to 10 only (40 cards) | {{no_zero.stuck}} of {{no_zero.total}} deals stuck, about 1 in {{no_zero.one_in:million}} | brute-force count (`count.py --no-zero`), and proved using the theorem on big hands |
| With the four kings as wild cards | {{wild.stuck}} of {{wild.total}} deals stuck, about 1 in {{wild.one_in}} | proved by hand: a deal with a wild card clears in one group |
| Deals stuck with addition and subtraction | {{exact_play.zero.plus_minus}} of {{exact_play.zero.total}} | exact over all hand partitions and centers |
| Solvable deals lost by taking pairs first, with +, − and ×, out of {{exact_play.zero.solvable}} | {{exact_play.zero.first_pair_stranded}} after the best hand pair; {{exact_play.zero.hand_pairs_stranded}} after all hand pairs; {{exact_play.zero.greedy_stranded}} after all hand pairs and then all center matches | exact counts, with the best possible play afterward; each count includes the one before it |
| Solvable deals that need brackets | {{exact_play.zero.brackets_only}} with zeros, {{exact_play.no_zero.brackets_only}} without | full arithmetic compared with running totals on every deal |
| Targets 1 to 30: the hand size from which every hand that cannot make t is blocked by a remainder | {{targets.thresholds:or}}; 8 for {{targets.threshold_counts.8}} of the targets | verified through {{whole_deck.max_cards}} cards, with independent base counts and expression certificates through {{targets.max_cards}} |
