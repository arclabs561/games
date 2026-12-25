# Yu-Gi-Oh! opening hands

Your 40-card deck has 12 starters and 9 extenders. A starter begins your main play by itself. An extender helps continue it. Should you turn one extender into a thirteenth starter?

[Paper](https://github.com/arclabs561/games/releases/latest/download/yugioh.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/yugioh-phone.pdf)

| Opening five | Before | After |
|---|---:|---:|
| At least one starter | 85.06% | 87.73% |
| A starter and an extender | 61.01% | 58.89% |
| A starter plus either role | 78.00% | 80.07% |

Draw a starter, the card you changed and three blanks. You used to have both roles. **Can the second starter do the extender’s job?**

These exact chances assume separate cards for the two roles and five cards drawn without replacement. Johnny Li's [deckbuilding guide](https://www.tcgplayer.com/content/article/Starters-and-Extenders-How-to-Build-Winning-Yu-Gi-Oh-Decks/25e1ccfc-23ad-40a4-a414-dbdd90020406/), under “Consistency Through Ratios,” describes the tradeoff between starting reliably and making a strong play. The calculations here count access to those plays. They do not measure how much the plays achieve against an opponent.

![Six hands of five cards dealt from a 40-card deck of 12 starters, 9 extenders, 3 bricks and 16 other cards, each card drawn as a blank rectangle with its role's initial, and for each hand whether it has a starter, a starter and an extender, and no brick](figures/hands.svg)

*Six hands dealt with seed 1 from the example deck used throughout: 12 starters (S), 9 extenders (E), 3 bricks (B) and 16 other cards (O). The last hand holds two copies of one starter.*

## Rules as modeled

- **The deck.** A main deck has 40 to 60 cards and at most 3 copies of a card, fewer for cards on the Forbidden and Limited list ([Official Rulebook, version 10](https://img.yugioh-card.com/en/downloads/rulebook/SD_RuleBook_EN_10.pdf), "Getting Started" and "Forbidden & Limited Cards").
- **The hand.** Each player draws 5 cards, and the player who goes first does not draw on the first turn (same rulebook, "Let the Duel Begin!" and "Draw Phase"). So the first turn is played with 5 cards going first and 6 going second, before any card effect.
- **Roles.** Which card is a starter depends on the deck. A **starter** begins the deck's main play by itself. Count a searcher as one only when its target remains available and its conditions can be met. An **extender** adds to a play after a starter but cannot begin one. A **brick** is dead in the opening hand. **Other** is everything else, such as cards used on the opponent's turn. Shared roles, the Normal Summon and [lost search targets](#a-searcher-can-lose-its-target) can change which hands are playable.
- **"A starter and an extender"** is read in two ways. Strictly, the hand needs at least one of each. More loosely, a second starter can take the extender's place ("a starter and another engine card"). Two cards that both need your one Normal Summon are a reason to doubt the looser reading.
- The hand-trap calculation asks whether you drew an answer in time. The opponent’s plays and the effect of stopping them are outside the model.

## Results

Exact unless marked. Percentages are rounded; the exact fractions are in [`results/tables.md`](results/tables.md).

| Question | Answer | How it is known |
|---|---|---|
| Fewest starters in 40 cards for at least one in hand 80 / 90 / 95% of the time | 11 / 14 / 18 going first, 9 / 12 / 15 going second | exact |
| Chance at 14 starters, going first | 90.003%, which is 11,389/12,654 | exact; above 90% by about 21 hands in 658,008 |
| Fewest starters for 90% at 41, 45, 50, 60 cards, going first | 15, 16, 18, 22 | exact |
| 12 starters in 40, 41, 45, 60 cards, going first | 85.06%, 84.15%, 80.57%, 68.65% | exact |
| Example deck (12 S, 9 E, 3 B), going first: a starter; a starter and an extender; no brick | 85.06%; 61.01%; 66.24% | exact; simulated, 1,000,000 hands, seed 1, each within its 95% interval |
| Same deck going second | 90.18%; 71.71%; 60.57% | exact |
| 12 starters as 4 names × 3 copies or 12 × 1: two different starters, going first | 41.52% or 47.72% | exact |
| 3 draw-2 cards in place of other cards, example deck, going first | a starter 89.01%, worth 1.56 starters | exact under the model below; simulated, 200,000 decks, seed 1 |
| 3 look-at-6 cards in place of other cards | a starter 91.50%, worth 2.78 starters | as above |
| Pot of Prosperity, the one copy allowed, revealing 6 / 3, example deck, going first | a starter 87.57% / 87.01%, worth 0.94 / 0.73 starters | exact; checked against every order of small decks |
| Pot of Prosperity with 3 draw-2 cards, against the generic model that plays both | a starter 90.90% against 91.15%; a starter and an extender 73.18% against 73.98% | exact; simulated, 200,000 decks, seed 1, each within its 95% interval |
| c draw-1 cards added to a deck of N | the same hands as the N cards without them | proved below, and checked exactly |
| Public calculators | three agree with every value in their tables; one disagrees in 10 of 13 | exact values against values read on 2026-11-19 |
| Fewest hand traps in 40 for at least one in the opening five, 80 / 90 / 95% of the time; for at least two | 11 / 14 / 18; 20 / 23 / 26 | exact |
| 12 starters and 12 hand traps, going second: a starter and a hand trap; the example deck with 12 hand traps: a starter, an extender and a hand trap | 75.69%; 58.52% | exact; simulated, 200,000 hands, seed 1, each within its 95% interval |
| Example deck with 3 of its starters also extenders, going first: a starter and an extender | 70.13%; 71.90% if one card may count for both | exact; checked by brute force on small decks |
| Example deck with 8 starters and 3 extenders that need the Normal Summon, going first: a starter and an extender, one Normal Summon | 53.86%, against 61.01% with none | exact; simulated as above |

## How the results are checked

- **Closed forms.** `p_hand` sums the multivariate hypergeometric law over every hand by role. The tests compare it with closed forms for deck sizes 40 to 60 and many role counts, going first and second:
  - 1 − C(N − k, n)/C(N, n) for "at least one" of k cards;
  - C(N − b, n)/C(N, n) for "no brick";
  - inclusion and exclusion for "a starter and an extender".
- **Brute force.** `p_brute` lists every set of physical cards in small decks of 12 to 15 cards, with names at 1, 2 and 3 copies. Its results equal those of `p_hand` and of `p_named`, a dynamic program over names that also counts different names. On 40-card decks, `p_named` and `p_hand` give equal results for every role need at 1, 2 and 3 copies.
- **Simulation, once.** 1,000,000 seeded hands from the example deck put all five needs inside their 95% Wilson intervals ([`results/simulation.md`](results/simulation.md)). For the draw cards, 200,000 shuffled decks per row are dealt by code separate from the exact recursion; all 16 rows contain the exact value.
- **By hand.** The tests include small cases worked in comments: 667/1,976 for three copies, and draw cards in decks of three to five cards.
- **CI** runs all of the above except the full simulation. It reruns smaller seeded ones and checks that the committed tables, figures and README transcripts are what the scripts write.

## How many starters

![Line chart of the chance of at least one starter against the number of starters from 0 to 20: going first in 40 cards, going second in 40 cards, and going first in 60 cards; the 40-card going-first line crosses 90% at 14 starters](figures/starters.svg)

*Going second is worth about two starters near 90%. Going to 60 cards costs about eight.*

| Starters in 40 | Going first | Going second |
|---:|---:|---:|
| 6 | 57.71% | 64.96% |
| 9 | 74.18% | 80.82% |
| 12 | 85.06% | 90.18% |
| 15 | 91.93% | 95.39% |
| 18 | 96.00% | 98.06% |

The thresholds are close calls in two places. 14 starters give 90.003% going first, and 13 give 87.731%. 18 give 95.998%, and 17 give 94.886%. A rough check: drawing with replacement would give 1 − (28/40)^5 = 83.19% for 12 starters, below the exact 85.06%, as it should be. Drawing without replacement makes each miss more likely to be followed by a starter.

## The cost of more than 40 cards

![Step chart of the fewest starters needed for a 90% chance of at least one, against deck sizes 40 to 60, going first and going second; going first rises from 14 to 22, going second from 12 to 19](figures/deck_size.svg)

With 12 starters, the 41st card costs 0.91 points going first and 0.75 going second, and each card up to 45 costs about as much. Going to 60 cards costs 16.42 points going first. Keeping the 40-card chance takes 13 starters at 41 to 43 cards, 14 at 44 and 45, 16 at 50 and 19 at 60. The chance depends mostly on the share of starters in the deck.

## A starter and an extender, and bricks

Going first in 40 cards, the strict reading needs both kinds:

| Starters \ Extenders | 3 | 6 | 9 | 12 |
|---|---:|---:|---:|---:|
| 9 | 22.9% | 40.0% | 52.4% | 61.0% |
| 12 | 26.9% | 46.8% | 61.0% | 70.8% |
| 15 | 29.7% | 51.4% | 66.8% | 77.2% |

Swapping the labels “starter” and “extender” leaves the chance of drawing both unchanged. Going second adds 7 to 11 points across these rows ([tables](results/tables.md)). The opening swap from 12 starters and 9 extenders to 13 and 8 changes the exact joint chance from 44,605/73,112 to 14,905/25,308. Inclusion and exclusion gives both, and `p_hand` checks them by summing over hands.

Keep the same shuffle and turn one extender into a starter. A hand containing that card and another extender, but no starter, gains the pair. A hand containing that card and a starter, but no other extender, loses it. Across all hands, **2.078% improve and 4.193% worsen**. About twice as many hands lose their only extender as gain their first starter. [Count the other four cards](results/tables.md#which-hands-change-when-an-extender-becomes-a-starter) to recover the drop from 61.01% to 58.89%.

Now let two starters count. Every hand that lost its only extender still has two starters. You keep all 13,674 gains and lose no hands. That’s why the chance rises from 78.00% to 80.07%.

Each brick lowers the chance of a clean hand. With 3 bricks in 40 cards, the hand has none 66.24% of the time going first and 60.57% going second. Going second is worse here, because the extra card can be a brick.

## Going second: hand traps, two roles and the Normal Summon

You go second. Your hand trap needs to be in your first five cards to interrupt your opponent. Your starter can arrive on draw six. With 12 of each in 40 cards and no overlap, the chance of having both on time is 75.69%. Counting all six for both roles gives 80.58%, including hands where the trap arrives too late. Add 9 extenders in separate slots and the chance of finding all three roles on time is 58.52%. [Exact counts](results/second.md).

When a hand trap also has an engine role, you must choose how to use it before drawing. `p_going_second` finds an assignment after seeing all six cards. That gives a hindsight upper bound if choosing which trap to spend depends on draw six. For example, open a starter/trap and an extender/trap, with either a pure starter or a pure extender equally likely next. Every completed hand has an assignment. But you must spend one trap before drawing, and either choice leaves only a 1/2 chance of completing both engine roles. The percentages above use separate cards for each role, so this choice does not arise. They remain exact for their stated event.

How much does seeing the draw help? Use a four-card deck containing one of each card above. Draw two, spend one trap and draw one more. Both traps appear together in one of the six possible openings. Only then do you have a choice. Hindsight turns a half chance into a certainty on that opening, so it adds 1/6 × 1/2 = 1/12 overall. The apparent 2/3 success rate falls to **7/12**.

For each possible choice of traps to spend, `p_going_second_policy` averages success over the remaining physical cards. It then picks the choice with the highest average. Tests enumerate the physical hands and decisions independently. The model spends a fixed number of traps together, with one draw left. It rejects mixed slots such as “starter or trap” and traps requiring a Normal Summon. It leaves out opponent responses, later interruptions and effects that change the next draw.

A **hand trap** is a card played from the hand during the opponent's turn. Here a card may carry several roles, and a need is a list of slots that different cards of the hand must fill. A card that is both a starter and an extender fills one slot, not two. A card that needs the **Normal Summon** competes with every other such card, since a turn has one Normal Summon.

| Going second in 40 cards | 9 hand traps | 12 | 15 |
|---|---:|---:|---:|
| 9 starters: a starter and a hand trap | 57.97% | 67.19% | 73.24% |
| 12 starters | 65.52% | 75.69% | 82.24% |
| 15 starters | 69.94% | 80.56% | 87.33% |

For a 90% chance to open one trap, use 14. For two, use 23. With 28 slots to split between starters and traps, 13 starters and 15 traps give the best chance of finding both on time, 84.29%.

In the example deck going first, making 3 of the 12 starters also extenders raises "a starter and an extender" from 61.01% to 70.13%. Counting each of those cards once for each role gives 71.90%, which is 1.77 points too high. With all 12 starters also extenders the error is 7.07 points. The correct value then equals "a starter and another engine card" for the plain deck, 78.00%, since a second starter can now be the extender.

If 8 of the 12 starters and 3 of the 9 extenders need the Normal Summon, a starter and an extender that can both be played come up 53.86% of the time, against 61.01% when none needs it. "At least one starter" does not change, since one card uses the Normal Summon at most once.

The exact sum is checked against a listing of every hand of two small decks with two-role cards and Normal Summon cards, for eight needs. Four rows are also checked by 200,000 seeded hands each (seed 1), decided by trying every assignment of slots to cards; each exact value lies inside its 95% interval ([`results/second_simulation.md`](results/second_simulation.md)).

## Copies

For needs that count roles, such as "at least one starter", copies do not matter: only the number of starters does. They matter when two copies of one card cannot both be used, as with a card whose effect works once per turn. Twelve starters as four cards at 3 copies give two different starters 41.52% of the time going first. Spread over twelve different cards, they give 47.72%.

## Draw and search cards, modeled simply

Three generic kinds of card are modeled, each played at once and at no cost:

- a **draw-1** card is replaced by the top card of the deck, and any number can be played;
- a **draw-2** card is replaced by the top two, and only one can be played per turn;
- a **look-at-6** card is played after all draws, and takes the most useful of the top six cards.

Real cards of these kinds have costs and limits that are left out, so these numbers are upper bounds. In the example deck, going first, with these cards in place of other cards:

| Cards added | A starter | A starter and an extender | Worth in starters |
|---|---:|---:|---:|
| none | 85.06% | 61.01% | 0 |
| 1 draw-2 | 86.60% | 64.04% | 0.57 |
| 3 draw-2 | 89.01% | 68.96% | 1.56 |
| 3 look-at-6 | 91.50% | 74.80% | 2.78 |
| 3 draw-2 and 3 look-at-6 | 94.37% | 81.79% | 4.61 |

"Worth in starters" is the number of starters, in place of other cards, that gives the same chance of a starter; it is interpolated between whole numbers. Copies of a draw-2 are worth less each, since only one can be played.

**Draw-1 cards cancel exactly.** Add c draw-1 cards to a deck of N. Play every one as soon as it is drawn. Then the final hand is the first n cards in the shuffled deck that are not draw-1 cards. In a uniformly shuffled deck, those N cards are in uniformly random order. So the hand is a uniform draw of n from the N, the same as from the deck without the draw-1 cards. The tests check this exactly for several decks. Draw-2 cards added to the deck do better than that: three of them as cards 41 to 43 raise the example deck from 85.06% to 86.35%.

### A searcher can lose its target

Condition on a known five-card hand from 40 cards. If exactly one search target
remains among the 35 cards in the deck, uniformly banishing ten leaves it
available with probability 25/35, or 5/7. With two targets still in the deck,
failure requires removing both: (10/35)(9/34). Survival is then 110/119.
If neither remains, a deck-only search fails before any banish happens.

These are conditional probabilities, not deck success rates. Drawing a target
may make the search unnecessary, or may spoil a play that needs to summon from
the deck. This depends on the card's effect. A role counter that treats every searcher
as a starter can therefore count false successes; simply rejecting every hand
that draws the target can also reject playable hands.

[`targets.py`](targets.py) computes this availability exactly. Its tests list
every banished subset for decks through eight cards and check all target and
banish counts. It does not model the additional draws of a real banishing card,
the order of effects, or whether a target in hand can be played.

### When can drawing two cards hurt?

You hold Pot of Desires, Rescue Rabbit, one Gene-Warped Warwolf and two unrelated spells. Can you put two face-up Level 4 monsters on the table this turn? Yes. Normal Summon Rabbit, banish it and take the other two Warwolves from the deck.

Try drawing first. Suppose Pot banishes ten unrelated cards and draws another Warwolf and an unrelated spell. **Nothing you needed was banished. You drew the very card you wanted, and now the play fails.** Rabbit needs two copies still in the deck. Your two Warwolves in hand compete for one Normal Summon.

Use a 40-card example with one each of [Pot of Desires](https://www.db.yugioh-card.com/yugiohdb/card_search.action?keyword=Pot+of+Desires&ope=1&request_locale=en&rp=10&sess=1) and [Rescue Rabbit](https://www.db.yugioh-card.com/yugiohdb/card_search.action?keyword=Rescue+Rabbit&ope=1&request_locale=en&rp=10&sess=1), two [Goblindbergh](https://www.db.yugioh-card.com/yugiohdb/card_search.action?keyword=Goblindbergh&ope=1&request_locale=en&rp=10&sess=1), three [Gene-Warped Warwolf](https://www.db.yugioh-card.com/yugiohdb/card_search.action?keyword=Gene-Warped+Warwolf&ope=1&request_locale=en&rp=10&sess=1) and 33 inert spells or traps of different names. Start with an empty field, no interference and one Normal Summon. Stop as soon as you have the two monsters, before Rabbit's summons expire in the End Phase. This is a test of the effects in isolation, with no tournament format assumed.

There are only two ways to reach the goal. Rabbit can fetch two Warwolves from the deck. A Normal Summoned Goblindbergh can bring out a second Level 4 from the hand, including Rabbit or another Goblindbergh. The second Goblindbergh was Special Summoned, so its effect cannot repeat. A Warwolf alone cannot bring out anything.

Condition on Pot being in the opening five. In [the exact count](results/rabbit.md), the other four cards already work **14.996%** of the time. Always playing Pot first, banishing ten face down and drawing two, succeeds **21.734%** of the time. It rescues **9.308%** of all openings and spoils **2.570%**. If the opening works, make the pair immediately. Otherwise play Pot. That rule reaches **24.304%** without knowing the order of a single unseen card. Once you spend your Normal Summon, Pot cannot add another and the summon effects cannot be saved for later.

Now predict success after Pot using just two slots. Require a Rabbit or Goblindbergh and a distinct second Level 4 monster in hand. This counts **18.477%** as successes. Of *all* deals, **2.478%** pass but fail in play, as in the opening example. Another **5.734%** fail the count but work, because Rabbit can make the pair with no other monster in hand.

Run `uv run python -m yugioh.rabbit` to count physical hands, banished sets and draws by multiplicity. [The test](../tests/test_yugioh_targets.py) separately checks all 3,780 outcomes of a nine-card version with two in hand, two removed and one drawn.

### Can Pot bait an interruption?

Give the opponent one known [Ash Blossom & Joyous Spring](https://www.db.yugioh-card.com/yugiohdb/card_search.action?keyword=Ash+Blossom+%26+Joyous+Spring&ope=1&request_locale=en&rp=10&sess=1). It can stop Pot's draw or Rabbit's summon from the deck. It cannot stop Goblindbergh summoning from the hand. Pot's ten cards are banished **before** the opponent responds, even if no draw follows. This follows Konami's [activation rules](https://www.yugioh-card.com/en/play/psct/psct-3/) and the card texts, checked December 15, 2026.

Both players know the deck and the available Ash. Your hand and banished cards stay hidden from the opponent. Take a Goblindbergh pair immediately if you have one. Otherwise play Pot. Summoning first would spend your only Normal Summon, and Ash could stop Rabbit.

On this deck the opponent's best reply is always to stop Pot. The chance of making the pair falls from 24.304% without interference to **12.779%**. Giving the opponent your opening hand lowers it further to **7.400%**. Some hands want Ash spent on Pot, others need Pot to resolve. Choosing the worst reply separately for each hidden hand gives the opponent information the game withholds. The [worked example and exact table](results/rabbit-ash.md) show both hands and the optimality argument. `uv run python -m yugioh.rabbit` rebuilds the table, checked against every physical outcome of a small deck.

## Pot of Prosperity

Pot of Prosperity raises the chance of opening with a starter from 85.06% to **87.57%** going first. Would you use it going second if you already had enough damage to win?

Under [Konami’s rules](https://www.db.yugioh-card.com/yugiohdb/card_search.action?keyword=Pot+of+Prosperity&ope=1&request_locale=en&rp=10&sess=1), once Pot resolves, your opponent takes half damage for the rest of that turn. An attack that would deal 8,000 now deals 4,000. The table counts hands that find the cards you need. It gives no credit for winning before your opponent gets another turn.

The card is Limited to one copy in this example. Banish three or six cards of your choice from the Extra Deck face down. Look at that many cards from the top of your deck, take one, then put the others on the bottom in any order. You can activate Pot only once per turn.

Revealing six leaves the starter chance 3.93 percentage points below the three generic search cards. Revealing three instead of six costs another 0.56 points. In the deck with three draw-2 cards, the rule against drawing by card effect costs 0.25 points. See the [exact counts](results/prosperity.md) and [simulation](results/prosperity_simulation.md).

- Revealing 6 costs 6 of the 15 Extra Deck cards for the rest of the duel, so both 3 and 6 are computed. Which is better depends on how much the deck needs its Extra Deck, which the model does not see.
- A hand with the card and a draw-2 card must choose one before seeing the deck. Playing the draw-2 first makes the card unusable, and playing the card first stops the draw. The player takes the choice with the higher chance; the table also gives each fixed choice.
- The draw-2 card stays generic (draw 2, one per turn, no cost), so that only this card's own rules differ from the model above.

| Example deck, plus | A starter, first | A starter and an extender, first | A starter, second | Worth in starters |
|---|---:|---:|---:|---:|
| nothing | 85.06% | 61.01% | 90.18% | 0 |
| Pot of Prosperity, revealing 6 | 87.57% | 66.25% | 92.17% | 0.94 |
| Pot of Prosperity, revealing 3 | 87.01% | 64.85% | 91.75% | 0.73 |
| Pot of Prosperity (6) and 3 draw-2, best choice | 90.90% | 73.18% | 94.65% | 2.47 |
| the same, always the draw-2 first | 90.52% | 72.39% | 94.29% | 2.27 |
| one generic look-at-6 and 3 draw-2 (model above) | 91.15% | 73.98% | 94.83% | 2.60 |

Alone, the card gives exactly what one generic looker gives, since nothing in the opening hand conflicts with it. Always playing it before a draw-2 is as good as the best choice for a starter, and 0.05 points short of it for a starter and an extender. The exact sum is checked against a listing of every order of decks of six to eight cards. A seeded simulation of 200,000 decks for each fixed choice (seed 1) puts both exact values inside their 95% intervals: 90.87% to 91.12% around 90.90%, and 90.47% to 90.73% around 90.52%.

## Public calculators

The values that four public calculators print were read on 2026-11-19 and compared with the exact values ([table](results/tables.md#public-calculators-read-on-2026-11-19)).

- [ygo-decklab.com](https://ygo-decklab.com/en/guide/deck-probabilities) prints "at least 1" for 1 to 15 copies in 40 cards; all 15 values match to the digit shown. The same page's text says that 9 starters give "around 79%"; its own table and the exact value give 74.2%.
- [codingace.net](https://codingace.net/general/yugioh_hand.html) prints four decimals for 3, 6 and 9 copies; all agree.
- [cardgamecalculator.com](https://cardgamecalculator.com/yugioh/) agrees for 3 copies.
- [lumdera.com](https://lumdera.com/yugioh-probability-calculator/) disagrees in 10 of the 13 values in its reference table and text. It prints 77.8% for 9 copies going first, where the exact value is 74.18%, and 88.7% for 12 copies, where it is 85.06%. Its page also says that it estimates joint needs by 15,000 simulated hands; the tables here are exact.
- [deckprobability.org](https://deckprobability.org/yugioh) says that 3 copies give about 33% going first and 39% going second; the exact values are 33.76% and 39.43%. [ygeometric](https://github.com/nedhmn/ygeometric) prints no values to compare.

## Deck lists

Typical ratios from public deck lists were not collected. The [YGOPRODeck API guide](https://ygoprodeck.com/api-guide/) documents only card information, with a rate limit of 20 requests a second and rules for images. It states no license for its data and offers no endpoint for deck lists. No terms of use covering the deck pages were found on the site. The terms do not clearly allow collecting deck lists, so none were collected.

## Data

| Source | What | License | Committed |
|---|---|---|---|
| Official Rulebook, version 10 (Konami) | deck size, copies, draws | copyrighted; cited only | no |
| [Konami card database](#when-can-drawing-two-cards-hurt) | levels, monster types and summon and draw conditions linked above | copyrighted | no card text or images |
| Public calculators above | printed percentages | not stated; quoted as numbers with their source | numbers only |
| [Yugipedia, Pot of Prosperity](https://yugipedia.com/wiki/Pot_of_Prosperity) | the card's text, from Konami's card database | card text is Konami's copyright | no; paraphrased in `prosperity.py` |

No card images are used, and the figures draw blank cards labeled by role. Card effects are paraphrased. The example deck is hypothetical.

## Open questions

- On the [Rabbit example](#can-pot-bait-an-interruption), the policy against one known Ash Blossom is solved. What changes when the player only assigns a probability to the opponent holding it? A deck with several ways to summon may also permit real baiting before Pot.
- "Worth in starters" is measured on one need. For "a starter and an extender" a looker could be worth more, since it can take whichever card is missing.
- Ratios in real tournament decks, if a source with clear terms is found.

## Usage

```bash
uv run python -m yugioh.calc --starters 12 --extenders 9 --bricks 3   # about 0.1 seconds
uv run python -m yugioh.tables               # results/tables.md, about 1 second
uv run python -m yugioh.tables --simulate    # also results/simulation.md, 1 to 2 minutes
uv run python -m yugioh.prosperity --write   # results/prosperity.md and the simulation, about 5 seconds
uv run python -m yugioh.second --simulate    # results/second.md and its simulation, about a minute
uv run python -m yugioh.figures              # figures/*.svg
uv run pytest tests/test_yugioh.py           # about 10 seconds
```

The calculator prints the exact chances for one deck, going first and going second:

```console
$ uv run python -m yugioh.calc --starters 12 --extenders 9 --bricks 3
Deck of 40: 12 starters, 9 extenders, 3 bricks, 16 other.

Exact chance that the hand has        going first  going second
at least one starter                       85.06%        90.18%
a starter and an extender                  61.01%        71.71%
a starter and another engine card          78.00%        86.55%
no brick                                   66.24%        60.57%
a starter and no brick                     58.17%        55.95%

Fewest starters for at least one in hand, in 40 cards:
                 80%   90%   95%
going first       11    14    18
going second       9    12    15
```

With draw cards (`--cantrips`, `--draw2`, `--lookers`, `--look`) it uses the model above; `--exact` adds the fractions:

```console
$ uv run python -m yugioh.calc --deck 43 --starters 12 --extenders 9 --bricks 3 --draw2 3
Deck of 43: 12 starters, 9 extenders, 3 bricks, 3 draw-2, 16 other.
Draw cards are played at once and at no cost (see yugioh/draws.py).

Exact chance that the hand has        going first  going second
at least one starter                       86.35%        91.16%
a starter and an extender                  63.70%        74.01%
a starter and another engine card          80.14%        88.06%
no brick                                   64.81%        59.05%
a starter and no brick                     57.61%        55.01%
```

## Files

| File | What it does |
|---|---|
| `odds.py` | Decks, roles and needs; the exact sum over hands, the dynamic program over names, brute force and simulation |
| `draws.py` | Draw-1, draw-2 and look-at-6 cards: exact recursion and separate seeded dealing |
| `prosperity.py` | Pot of Prosperity with its costs: exact sum, brute force, seeded dealing; writes `results/prosperity.md` |
| `roles.py` | Cards with several roles, needs as slots, the Normal Summon: exact sum, brute force, seeded dealing |
| `second.py` | Writes `results/second.md` and, with `--simulate`, `results/second_simulation.md` |
| `calc.py` | The calculator |
| `tables.py` | Writes `results/tables.md` and, with `--simulate`, `results/simulation.md` |
| `figures.py` | Writes the three SVG figures, without a plotting library |
