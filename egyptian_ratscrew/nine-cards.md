# Can a perfect slap record win this deal?

Deal yourself `J 2 4 6 7` and the other player `2 3 5 J`, top card first. Lead with your jack. In this version of Egyptian Ratscrew, slap every pair and sandwich. Even a player who wins **every** slap will play forever. Give that player every other slap instead and you can change the pace of the game.

A jack gives the other player one try to answer with another jack. If the answer fails, the challenger takes the pile. The winner of a challenge or a slap tucks the pile under their hand in the order played and leads. A slap takes precedence. A player with no cards can still slap back in. Stop when only one player holds cards and no challenge is open.

## Pause with your hands over the pile

The first 15 plays are `J 2 | 2 3 4 5 6 J 7 | 2 J 3 | 2 4 2`. The bars mark collections. The last 2 makes a sandwich. Freeze **after** laying it but **before** anyone takes it.

| Player | Hand, top first |
|---|---|
| Short hand | J 3 |
| Long hand | 5 6 J 7 |

The pile is `2 4 2`. Does it matter who laid the last 2? Whoever wins the slap will lead, so that detail has already ceased to matter. This reduces two possible positions just before the play to **one** at the decision.

Replace 3, 5, 6 and 7 by a, b, c and d. Now follow the two possibilities. Each row counts from the first card after the slap through the next slappable card, inclusive.

| First slap goes to | Cards to next slap | Old short hand then holds | Old long hand then holds | New pile |
|---|---:|---|---|---|
| Short hand | 35 | b c J d | J a | 2 4 2 |
| Long hand | 57 | a b J c | J d | 2 4 2 |

Both rows put us back at the same decision. Switch seats. In the second row also give d, a, b, c the new names a, b, c, d. Those four ranks occur once apiece, so the renaming preserves all pairs, sandwiches and challenges. Neither row passes a finish or an intervening slap. That proves the claim by induction, including for a player who chooses the winner at every turn.

Here are the plays to check by hand, grouped in fives for counting. The first `2 4 2` has already been collected.

```text
Short wins   J5362 J4723 J6527 J2435 J2674 J3256 J7242
Long wins    5J63J 57J26 472J3 2J654 27J26 J5346 2J75J 32456 J23J2 7435J 62J72 42
```

## Does a faster player speed up the game?

The hands exchange roles **every time**, whichever player wins. Suppose you have the short hand at the first sandwich. Who wins the next two races to slap, starting with this one?

| First slap | Second slap | Cards until the third slap |
|---|---|---:|
| You | You | 35 + 57 = 92 |
| You | Opponent | 35 + 35 = 70 |
| Opponent | You | 57 + 57 = 114 |
| Opponent | Opponent | 57 + 35 = 92 |

Win every slap and the gaps alternate 35, 57, 35, 57. The third sandwich comes exactly 92 cards after the first. With independent fair slaps, half the time it comes 22 cards early or late.

If your chance of winning each slap is the same p, the chances of a short gap add to p + (1 − p) = 1. Two gaps average 92 cards even when the winners are dependent. With independent winners the two extremes each have probability p(1 − p). So evenly matched players get the most variation, with exactly the same mean as a player who always wins.

The assumption matters. Award every slap to the short hand and each gap is 35. Award it to the long hand and each gap is 57. Both schedules give each player half the slaps.

## Change one house rule

Allow slaps on four consecutive ranks up or down. The first opportunity moves up to card 6, on `2 3 4 5`. If the original leader wins that slap and the pair of jacks, the play is

```text
J 2 | 2 3 4 5 | 6 J 7 | 6 J J | 2 7
```

The opponent runs out on card 14 with no challenge open. The pile still holds 2 and 7. If your table insists on collecting all nine cards, the next 2 makes a sandwich. In this variant the order of the numbers matters, so the earlier renaming argument no longer applies.

Run `uv run pytest tests/test_egyptian_ratscrew_nine.py` to replay the printed lines and check both leaders. The [full search](README.md#every-small-deck) independently reports 745 reachable positions under the original rules. The example leaves the 52-card question open. A proposed trap would have to survive every possible slap winner.
