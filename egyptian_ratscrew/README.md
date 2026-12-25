# Egyptian Ratscrew

Can a game of Egyptian Ratscrew go on forever even if someone keeps slapping the pile? Give yourself `J 2 4 6 7` and your opponent `2 3 5 J`, top card first. You lead. Slap every pair or sandwich, and put a captured pile under your hand in the order its cards were played. The first sandwich is `2 4 2`. Either of you can take it. Neither of you can ever win the game under the rules below. [Pause at that sandwich](nine-cards.md) and check the two choices. Whether a full deck can get stuck this way is open.

Who wins the slaps still matters. Give every slap to the player with fewer cards in hand and the next one comes 35 cards later. Give it to the player with more and the gap is 57. The players exchange roles each time, so **each wins half the slaps either way**. Their win shares alone cannot tell you the pace of this game.

[Paper](https://github.com/arclabs561/games/releases/latest/download/egyptian_ratscrew.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/egyptian_ratscrew-phone.pdf)

![Three piles of cards, bottom card on the left: 5 K 7 7 (a pair, slappable), 9 7 K 7 (a sandwich, slappable) and 9 7 K 8 (not slappable).](figures/slaps.svg)

*Piles that can and cannot be slapped, drawn by `figures.py`. Royals are shaded; the matching cards of a pair or sandwich are outlined.*

## How the number of players and their share of slaps affect play

- With no slaps, a challenge is answered 29% of the time after a jack and 76% after an ace. Following the whole exchange, the player who laid a jack keeps the pile 81% of the time, and the player who laid an ace half the time. Exact, by recursion on the unseen cards.
- Two players with equal independent chances of winning each slap take a median of 289 cards per game, and four take 1,051. Look at the two-player games still going after 300, 600, 900 or 1,200 cards. At each of those four marks, 27% to 28% ended within the next 100 cards. Simulated, 10,000 games each.
- Winning 55% of the slaps wins 64% of the games, and winning 70% wins 90%. On the logit scale the win chance is close to a straight line, 5.50 times the difference in shares. Simulated, 20,000 games at each of nine shares.
- Laying the first card is a small disadvantage. With equal shares the first of two players wins 49.77% of games (95% interval 49.67% to 49.86%, 1,000,000 games). With four players no seat effect is detected (200,000 games). With slaps off, the game is Beggar-my-neighbour, and on random deals the first player wins 49.87% (49.77% to 49.97%, 1,000,000 deals). That is the direction [Andorno et al. (2026)](https://arxiv.org/abs/2602.23406) report for smaller decks. The same deals match [Truman Collins's](http://tkcs-collins.com/truman/byn/byn.shtml) figures from 369.4 billion deals: 2.695% end after 11 tricks against his 2.70150%, and 51.95% after 6 to 28 tricks against his "just over 50%".
- Misslaps, with a one-card penalty as in the [Bicycle rules](https://bicyclecards.com/how-to-play/egyptian-rat-screw), shift the win curve to the right; its slope on the logit scale falls only from 5.5 to 5.0. A fast player who misslaps after 1% of the cards that cannot be slapped needs 51.2% of the slaps to win half the games against a careful one; at 5% they need 56.1%, and at 10%, 61.7%. If penalties empty every hand while nobody has a claim on the pile, we count a draw separately from a game cut off at the card limit. Simulated, 20,000 games per point; the break-even shares are read off fitted lines.
- For three and four players, give each player the strength exp(2.75 n s), where s is their slap share and n the number of players, and a player's chance of winning is their share of the total strength. The constant comes from the two-player games alone. It predicts win chances on 120 random share vectors with a root mean square error of 0.017 (three players) and 0.022 (four), against 0.005 from sampling alone. A power law refitted for each number of players does better (0.010 and 0.009). The entropy and the sum of squares of the shares rank the favorite's chances poorly. Simulated, 4,000 games per vector.

### How far off can one prediction be?

Suppose you win 32.6% of the slaps, a friend wins 62.6%, and the other two players split the remaining 4.8% into 3% and 1.8%. The formula gives you a **3.54%** chance to win the game. You won 451 of 4,000 simulated games (11.28%). That was the largest miss among the 240 four-player predictions in [the saved runs](runs.json).

Choosing the worst case can also pick out a run of good luck. Would the gap hold up? In 20,000 fresh games you won 2,158 (10.79%). Now play just your friend, keeping the same ratio of slap chances. The two-player formula predicts 15.01% and you won 14.92%. The model made the extra players much more costly to you than they were in the simulation.

Run [`study.prediction_check()`](study.py) to repeat both batches with seats rotating. The seeds and win counts are under `prediction_check` in [runs.json](runs.json).

## Results

| Result | How it is known |
|---|---|
| The challenger keeps the pile with chance 0.811 after a jack, 0.674 after a queen, 0.574 after a king and 0.503 after an ace. | Exact, by recursion on counts of unseen cards; checked by brute force on small decks and by simulation (20,000 exchanges per royal, seed 1) |
| Counting only the first answer, as simple arithmetic does, gives 0.706 to 0.236: 13% below the exact answer for a jack and under half of it for an ace. | Exact |
| Two players with equal shares take a median of 289 cards, four take 1,051. Long two-player games averaged 0.0031 endings per card (0.0030 to 0.0032 after 300 cards). | Simulated, 10,000 games each, seeds 2 and 4 |
| Six cards, 2 2 3 3 J J, can loop forever with no slappable pile: 16 of the 720 orders deal into such a trap. | Exact, every position |
| At nine cards the same 31 deck types can trap two or three players. At ten cards the counts split to 18 and 71. The 53 extra types have no trapped starting deal. | [Every deck type and every starting pattern](#when-does-a-third-player-change-the-answer), following all possible slap winners |
| The nine-card deal J 2 4 6 7 against 2 3 5 J never ends, whoever wins its slaps: a trap with slaps in it. | Exact: all 745 reachable positions listed by the rules alone, and the chain's closed classes; 1,000 games of the rules engine (seed 3) run 20,000 cards without ending |
| Without a reachable trap the tail has a geometric upper bound. On 2 2 3 3 J Q survival halves every six cards from card 19 onward and the mean is 7.78 cards; 20,000 simulated games give 7.69 to 7.80. | Proved by hand; exact for small decks; simulated check, seed 5 |
| Whether some deal of the full deck reaches a trap. | Not known |
| Winning 55% of the slaps wins 64% of the games, 70% wins 90%; the scaled logistic strength predicts three- and four-player win chances with root mean square errors of 0.017 and 0.022. | Simulated, with seeds and intervals in `runs.json` |
| The first of two players wins 49.77% (49.67% to 49.86%); with slaps off, 49.87%, in line with Andorno et al. (2026) and Collins. | Simulated, 1,000,000 games each |

The notebook works through these in the order of Peter Norvig's [War notebook](https://github.com/norvig/pytudes/blob/main/ipynb/war.ipynb): simple arithmetic, brute force, simulation, and an exact method on an abstract deck, and it ends with a comparison of the two games. In War the arithmetic estimate of a sweep is within 1.7% of the exact answer; in Ratscrew the arithmetic misses the counter-challenges, which matter most after an ace. A game of War, in Norvig's simulation, has a median of 224 plays of at least two cards each, longer than a two-player game of Ratscrew.

`game.py` holds the rules and the exact recursion, `termination.py` the game as a Markov chain on positions, `traps.py` the census of small decks (written to `traps.json`; a test recomputes the rows for four to six cards), and `egyptian_ratscrew.ipynb` works through the questions. `study.py` plays the large runs in seeded chunks and records them in `runs.json`; the notebook reads that record, and the tests replay parts of it. Reaction times are not modeled: each slap goes to a player with a fixed chance. With slapping turned off the game is Beggar-my-neighbour, so the tests check the rules against record deals from [Richard Mann's list](https://richardpmann.com/beggar-my-neighbour-records.html), which end after exactly the published 8,344 and 7,225 cards, and against the first deal known never to end ([Casella et al., 2024](https://arxiv.org/abs/2403.13855)). For two older records the tricks and cards counted here, 712 and 6,913, agree with the BeggarMyPython checker that Mann's list links to, and differ by one from the list itself.

```bash
uv run python -m egyptian_ratscrew.game
uv run python -m egyptian_ratscrew.paper  # exact numbers in the illustrated note
uv run --group egyptian_ratscrew python -m egyptian_ratscrew.figures  # the SVGs in figures/
uv run --group egyptian_ratscrew --with jupyter jupyter lab egyptian_ratscrew/egyptian_ratscrew.ipynb
uv run python -m egyptian_ratscrew.study  # plays any run missing from runs.json; under an hour on two cores
uv run python -m egyptian_ratscrew.termination  # small decks, loops and tail rates; about five minutes
uv run python -m egyptian_ratscrew.termination --template  # adds the template search; ten more minutes
uv run python -m egyptian_ratscrew.traps 2 3 4 5 6 7  # every deck type of 2 to 7 cards, two and three players; about two minutes
uv run python -m egyptian_ratscrew.traps 9 --players 2 --slice 0 --slices 16 --out DIR  # one slice of the nine-card census
```

## Does every game end?

A steady rate over four samples leaves open what happens in longer games. Slaps bring chance into play only when the pile can be slapped. Some deals can loop forever. If every reachable position has a way to finish, the game ends with probability 1 and the chance of still playing has a geometric upper bound.

### The game as a Markov chain

A **position** is what `play_game` keeps track of before each card: the hands in order, the pile, whose turn it is, which player (if any) laid the royal now being answered, and how many cards are still owed. The positions considered are those reachable from some deal. Time is counted in cards laid. When a card makes the pile slappable, player i takes it with chance s_i, where every share s_i is positive and the shares add up to 1. Every other step is fixed by the rules. So the game is a Markov chain on a finite set of positions, and the only chance in it is who wins each slap. The game **ends** at a position where no challenge is open and one player holds every card not on the pile.

A position **can finish** if some run of slap winners leads from it to the end. A position that cannot finish is **trapped**. Being trapped depends only on which slap outcomes are possible, never on the shares, since every share is positive.

**Theorem 1.** Consider any deck, any number of players and slap shares s_1, ..., s_n that are all positive, and let s be the smallest. Let x be a position, and let R be the set of positions reachable from x.

1. If R contains a trapped position, the game from x goes on forever with positive probability.
2. If R contains no trapped position, write L for the largest, over positions y in R, of the fewest cards from y to the end. Write δ for the smallest, over y in R, of the chance that the game from y ends within L cards. Then δ ≥ s^L. For every t ≥ 0, the chance that the game from x lasts more than t cards is at most (1 − δ)^⌊t/L⌋, where ⌊t/L⌋ is t/L rounded down. If δ < 1, that bound is at most ρ\*^t / (1 − δ), where ρ\* = (1 − δ)^(1/L) < 1.

*Proof.* For the first part, the trapped position is reached with positive probability, and from it no run of slap winners reaches the end. For the second, take y in R. A shortest way from y to the end lays at most L cards. Each card on it is either forced or a slap won by a named player, which has chance at least s, so the game follows that way with chance at least s^L. This gives δ ≥ s^L. Wherever the game stands after mL cards, it is at a position of R. From there it ends within L more cards with chance at least δ, whatever happened before, because the chain forgets its past (the Markov property). So the chance of lasting more than (m + 1)L cards is at most 1 − δ times the chance of lasting more than mL cards, and induction on m gives (1 − δ)^m. For any t, take m = ⌊t/L⌋, which is at least t/L − 1. ∎

The second part is the standard fact that a finite absorbing Markov chain is absorbed with probability 1 (Kemeny and Snell, *Finite Markov Chains*, 1960, chapter 3), with the constants written out. The bound ρ\* is crude. The geometric survival rate is ρ, the largest eigenvalue of the matrix Q of one-card chances among unfinished positions. The largest row sum of Q^t is the largest chance, over starting positions, of still playing after t cards, and its t-th root tends to ρ (Gelfand's formula for the spectral radius). By the Perron–Frobenius theory of nonnegative matrices (Seneta, *Non-negative Matrices and Markov Chains*, 1981, chapter 1), ρ is itself an eigenvalue, real and nonnegative. Other eigenvalues can have the same absolute value, making ordinary power iteration oscillate. The code iterates on (I + Q)/2, then converts its leading eigenvalue λ back to ρ = 2λ − 1.

**Proposition 2.** Suppose that play from a position never makes the pile slappable and returns to a position it has been in. Then the position is trapped, whatever the shares.

*Proof.* Without a slappable pile there is no chance, so play is fixed, and a fixed play that returns to a position repeats forever. ∎

A trap needs at least six cards: no deck of five or fewer cards has a trapped position, for two or three players. Among decks of six cards, exactly those made of two jacks and four number cards, with no rank three or four times, have one. Both are computed for every deck type by `traps.py`, and agree with the older search `decks_with_traps`, which covers decks with at most four different number ranks. One example is the deck 2 2 3 3 J J, dealt as J 2 3 to player 0 and 2 J 3 to player 1, with player 0 laying first. Player 0 lays the J, player 1 pays the 2, and player 0 takes the trick J 2. The hands are now 2 3 J 2 and J 3. Player 0 leads the 2, player 1 answers with the J, player 0 pays the 3, and player 1 takes 2 J 3. Player 1 leads the 3, player 0 answers with the J, player 1 pays the 2, and player 0 takes 3 J 2. The hands are 2 3 J 2 and J 3 again, with player 0 to lead. No trick ever holds a pair or a sandwich. In the usual notation this is the deal J - - against - J -, the looping game of Beggar-my-neighbour with which [Casella et al. (2024)](https://arxiv.org/abs/2403.13855) begin their construction. With a 2 in place of the second 3, the trick 2 J 2 would be a sandwich and offer a slap.

![The deal J 2 3 against 2 J 3: the hands after each trick, and the trick picked up. After the third trick the hands are those after the first, so play loops with no pair or sandwich.](figures/trap.svg)

*The six-card trap. Each row shows both hands, top card on the left, and the trick just picked up; the second and fourth rows are the same position.*

### Small decks, every position

For small decks the whole chain can be built: start from every order of the deck, deal it round the table, and follow every slap outcome. Then a backward search from the ended positions finds every position that can finish. The table gives, for two players with equal shares, the number of positions, the orders of the deck (cards of equal rank told apart) that deal into a trap, the constants L and δ of Theorem 1, the bound ρ\*, the geometric survival rate ρ, and the exact mean length of a game.

| deck | positions | trapped orders | L | δ | ρ\* | ρ | mean cards |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 2 3 3 J J | 804 | 16 of 720 | | | | | |
| 2 2 3 3 J Q | 1,528 | 0 of 720 | 12 | 1/4 | 0.9763 | 0.8909 | 7.78 |
| 2 2 3 3 4 4 J J | 27,222 | 0 of 40,320 | 25 | 1/8 | 0.9947 | 0.9168 | 16.24 |
| 2 2 3 3 4 4 J Q | 53,154 | 0 of 40,320 | 30 | 1/4 | 0.9905 | 0.8963 | 12.57 |
| 2 2 2 3 3 3 J J | 6,958 | 0 of 40,320 | 23 | 1/16 | 0.9972 | 0.9174 | 17.98 |
| 2 2 3 3 J J Q Q | 28,284 | 0 of 40,320 | 22 | 1/8 | 0.9939 | 0.8884 | 14.75 |
| 2 2 3 3 J J A A | 27,988 | 0 of 40,320 | 18 | 1/8 | 0.9926 | 0.8847 | 14.43 |
| 2 2 3 3 J Q K A | 99,348 | 0 of 40,320 | 18 | 1/2 | 0.9622 | 0.8706 | 9.33 |

With three players, 2 2 3 3 J J again has 16 trapped orders of 720 (84 trapped positions of 2,246). With three players there is no trapped position in the other three decks checked: 2 2 3 3 J Q, 2 2 3 3 4 4 J J and 2 2 3 3 4 4 J Q. The rates ρ for those three are 0.8327, 0.9327 and 0.8882.

The computations for the decks tabulated above also show the following. These findings are not proofs for decks in general.

- The trapped positions are exactly those of Proposition 2: positions whose play never offers a slap and loops. This holds for every deck of up to eight cards, and fails for one deck of nine (see [Every small deck](#every-small-deck)).
- From every position that can finish, some single player winning every slap finishes the game. A run of slaps won by one player is enough, and no mixing of winners is needed.
- The crude bound ρ\* lies well above the exact ρ, because δ is the chance of the single worst position.

The exact rates were checked in several ways. On the deck 2 2 3 3 J Q, power iteration agrees with a dense eigenvalue computation to 10^−9 for two share vectors, and the exact mean length agrees with the solution of the linear system for expected times. For t up to 6, a listing of every deal and every run of slap winners gives the same chances of lasting more than t cards. On the deck 2 2 3 3 4 4 J J, 100,000 simulated games (seed 1) give an ending chance per card, among games still going after 30 cards, of 0.0879 (95% interval 0.0861 to 0.0896). The exact value of the same quantity is 0.0871. The one-card ending chances after 100, 200 and 400 cards are 0.0880, 0.0830 and 0.0833. These are close to 1 − ρ = 0.0832. Three readings cannot establish convergence.

### Can the hundredth card end the game?

On 2 2 3 3 J Q with a fair deal and fair slaps, it cannot. If you are still playing after 99 cards, you get through the next card for free. Card 101 has a one-in-five chance of ending the game.

| Next card | 20 | 21 | 22 | 23 | 24 | 25 |
|---|---:|---:|---:|---:|---:|---:|
| Chance it ends the game, given you reach it | 4/19 | 0 | 0 | 1/5 | 1/8 | 2/21 |

Repeat this row forever. After 19 cards the game is still going with probability 19/1,440. After 25 the probability is 19/2,880. Two totals alone would prove very little. The decisive check is that **every unfinished position has exactly half its earlier probability**, including the positions that had zero. Only 12 of the 1,528 positions have positive mass at card 19. Each move splits or transfers that mass, so starting with half gives half at every later step. Condition on still playing and the halves cancel.

The geometric survival rate is the sixth root of one half, about 0.891. The chance on the next card never settles. There is a third quantity if you count endings per card played past 20. Write S(t) for the chance of playing more than t cards. Endings count S(20) per deal. Cards played count S(20) + S(21) + …, twice the first six terms because each block halves. The ratio is **15/154**, about 0.0974. The [notebook](egyptian_ratscrew.ipynb) compares that value with simulation. Run `uv run pytest tests/test_egyptian_ratscrew_termination.py -k six_card_cycle` for the exact fractions and an independent numerical check.

### The full deck

Theorem 1 applies to the full deck, but its condition cannot be checked by building the chain: the deals alone number 52!/(4!)^13, about 9.2 × 10^49 orders of the ranks. A trap would need one of two things: a loop of Beggar-my-neighbour in which no trick ever holds a pair or a sandwich, or a set of positions that every slap outcome stays inside without reaching the end. Decks of up to eight cards have only the first kind; a nine-card deck has the second (see [Every small deck](#every-small-deck)). What is known about the first kind is this.

- [Casella et al. (2024)](https://arxiv.org/abs/2403.13855) give a deal that reaches a loop of 62 tricks. They also give two other full-deck positions that loop; for the second, three cards are removed from a 55-card version, as they describe. The loops lay 440, 624 and 628 cards, and 7 of the 62, 24 of the 72 and 15 of the 82 tricks hold a royal pair or a royal sandwich (Q - Q, for instance). Such a pile can be slapped whatever ranks the other cards have, so every pass round these loops offers slaps. Computed by `beggar_loop_tricks`.
- Their construction places "pieces" between jacks: player 0 holds piece J piece J piece J -, and player 1 holds J -. Taking every choice of three pieces from their list of 26 (Appendix C), in every order, and every way of making each royal of a piece a Q, K or A, gives 2,598,750 full decks. Of these, 103,992 loop, and every one of those loops lays a royal pair or sandwich. Computed by `template_search`, about ten minutes.
- With slaps, the looping deal leaves its loop. Giving its 36 other cards the ranks 2 to 10 at random and playing with equal shares, 10,000 of 10,000 games end, the longest after 3,551 cards. Simulated, seed 2.
- [Christopher D. Long's six-trick loop](https://github.com/long-mathematics/beggar-my-neighbour-period/blob/ef6ef971219ccb06add5d70992cf99bbdf788a96/README.md#exact-witness) avoids every royal pair and sandwich. Its ordinary cards must still offer a slap. The [eleven-card obstruction](#eleven-cards-that-force-a-slap) below excludes every assignment of four copies of each rank from 2 to 10.

No checked loop yields slap-free play with the full deck. That leaves other loops and traps with slaps open. If every full-deck deal ends with probability 1, Theorem 1 gives a geometric upper bound. In simulation, among two-player games still going after 300 cards, the pooled rate is 0.00318 endings per card (95% interval 0.00315 to 0.00321; 100,000 games, seed 2026), and after 600 cards it is 0.00316 (0.00311 to 0.00320). A constant rate would predict that 27.2% of the remaining games end within each further 100 cards (27.0% to 27.5%), in line with the 27% to 28% above. The small decks end far faster, with ρ near 0.9 per card, so their rates say nothing about the size of the full deck's rate. What they test is the method: on a deck where both can be computed, the simulated tail rate matches the exact one.

#### Eleven cards that force a slap

Long's queues repeat after six tricks of lengths 4, 6, 4, 15, 5 and 4. A `C` means any ordinary card. Read left to right, let the first hand lead, append captured cards in their played order and let the winner lead again.

```text
KCACCCCCQCCCQCACCCQKCACCCCCQCC
CJCKCJCCAKCCCCCJCCCCJC
```

Could we replace the 36 Cs with four copies of each rank 2 through 10 and never slap? Number the physical cards from zero across the two queues. They return to their places after 2,376 tricks and 15,048 plays. During that return, 339 pairs of ordinary cards appear one or two places apart within a pile. Each such pair needs different ranks.

![Eleven labeled cards form a ring. Each has lines to its two nearest neighbors in both directions. Three outside cards labeled 3, 22 and 40 are the only possible extra copies of a rank used on the ring.](figures/full-deck.svg)

The finite check finds the ring drawn above. Four copies of a rank would need four gaps of at least three places around it, requiring twelve places. Only eleven are available, so each rank occurs at most three times. The ring therefore uses at least four ranks. Each needs another copy outside the ring. Every ring card conflicts with every outside ordinary card except possibly cards 3, 22 and 40. Those three cards cannot supply the four different ranks required. A pair or sandwich is unavoidable.

The argument uses the [checked conflicts](full_deck.py), including the zero-based labels in [the record](full_deck.json). Tests replay the entire return through the game's separate rules engine and enumerate every possible set of four ordinary cards. The conclusion excludes this loop as a slap-free trap. A slap could lead into another loop or a trap with continuing slaps, so full-deck termination remains open.

Run `uv run python -m egyptian_ratscrew.full_deck` to rebuild the record and diagram. The queues are mathematical witness data transcribed from Long's pinned README. Its license has not been established. No source code is imported.

### Every small deck

`traps.py` builds the chain for one deck of every type and finds its trapped positions. Slaps look only at which cards are equal, so the number cards of a deck matter only through how many copies each rank has. The royals differ, since each asks for a different number of cards. A **deck type** is a multiset of royals, at least one, and a partition of the other cards into ranks of at most four copies. A **closed class** is a set of trapped positions that play can enter and never leave, and in which each position can reach every other.

| Cards | Deck types | With a trap, two players | With a trap, three players | Closed classes with a slap |
|---:|---:|---:|---:|---:|
| 2 to 5 | 316 | 0 | 0 | 0 |
| 6 | 324 | 3: 2 2 3 3 J J, 2 2 3 4 J J, 2 3 4 5 J J | the same 3 | 0 |
| 7 | 553 | 0 | 0 | 0 |
| 8 | 886 | 3: 2 3 4 5 6 J J with a Q, K or A | the same 3 | 0 |
| 9 | 1,349 | 31 | the same 31 | 30, all in 2 2 3 4 5 6 7 J J with two players |
| 10 | 1,967 | 18 | 71 | 0 |

Every trap of up to eight cards is of the kind in Proposition 2: play from a trapped position never offers a slap and loops. That is not true at nine cards. In the deck 2 2 3 4 5 6 7 J J with two players, 480 of the 61,920 trapped positions offer a slap, and 30 of its 150 closed classes hold one. In those classes a sandwich 2 - 2 comes round, someone slaps it, and whoever wins, play stays in the class.

On the fifteenth card of the opening deal, the pile shows 2 4 and you play a 2. If you win the slap, your hand is now `J 3 2 4 2` and theirs is `5 6 J 7`. If they win, you keep `J 3` and they take the pile behind their 7. The winner plays next. From either position the game stays inside the same set of 736 positions, none of which ends the game.

- **The rules alone.** The 745 positions it can reach under every run of slap winners are listed by `moves`, none of them ended, and 16 of them offer a slap. This shares no code with the chain or the backward search, and a test runs it.
- **The rules engine.** 1,000 games of `game.play_game` from this deal (seed 3, equal shares) all run 20,000 cards without ending. Following `moves` with random slap winners for 20,000 cards (seed 4) meets 445 slaps.
- **The chain.** Its trapped start position reaches one closed class of 736 positions, 16 of them with a slap.

So random slaps can fail in two ways: a loop that never offers a slap (Proposition 2), and a loop whose slaps lead back into it whoever wins them. Theorem 1 covers both, since it asks only whether a trapped position can be reached.

The original [per-card census](traps.json) includes both player counts through eight cards and two players at nine. The [second census](census.json) covers both player counts at nine and ten cards. It counts starting patterns and tests reachability between collections. It reproduces the earlier list of 31 deck types at nine cards.

### A three-player deal with an infinite mean

Deal player 1 **2 2 J**, player 2 **J 6 4**, and player 3 **5 3 7**, top card first. Player 1 leads. The first slap arrives at card 24. If player 3 takes it, the full position repeats every 54 cards after card 28, with no further slap. If player 2 instead takes that slap and the next, at card 29, player 2 wins at card 31.

In fact, if player 2 takes the first slap, **whoever takes the second slap wins the game**. Player 2 wins on card 31 if they take it. If player 1 or 3 takes it, there is a third slap. That slap can change the length of the game but never the winner. All seven continuations finish by card 49.

Choose each slap winner independently and uniformly. Given that player 1, 2 or 3 wins the first slap, the chances of playing forever are **31,217/1,583,095, zero and one**, respectively. Their average is 33.99%. The unconditional mean duration is infinite. Dropping unfinished games would answer a different question.

Was that a freak deal? Shuffle those nine cards. Choose two places for the jacks and two of the remaining places for the twos. The five other ranks are all different, so permuting them cannot affect a slap or a challenge. Of the 756 equally likely patterns, 12 force a loop before any slap, 462 end with probability one and 282 allow both outcomes. The exact chance of playing forever is **54,219,031/2,154,275,676**, about **2.52%**. Every reachable pattern can get to a finish or a slap-free loop. The census rules out a trap with continuing slaps for three players through ten cards. The full deck remains open.

The [paper](https://github.com/arclabs561/games/releases/latest/download/egyptian_ratscrew.pdf) explains the proof. `python -m egyptian_ratscrew.bystander` regenerates the [traces and exact probabilities](bystander.json). Tests group all 90,720 rank orders, check the repeated full state and replay the seven finishes in the separate rules engine. The same files show why adding an empty third player to the original two-player trap permits an escape in 26 cards. That player may slap back in, adding a choice the two-player proof never covered.

### When does a third player change the answer?

Deal **2 J 6 7** to the leader, **2 4 J** to the next player and **3 5 J** to the third. The first two cards make a pair. The third player has yet to lay a card. If they slap in first, the position after card 11 returns at card 131. There are no more slaps. If either of the others takes that pair, the game ends with probability one under fair slaps.

Shuffle the same ten cards. Ignoring the names of the five singletons leaves 2,520 equally likely patterns. Exactly one can loop, the one above. The third player wins the opening slap with probability 1/3, so the chance of playing forever is **1/7,560**. Deal five cards each to two players instead and all 2,520 patterns finish with probability one.

What would you miss by looking only for deals doomed from the outset? At ten cards the same 18 deck types have trapped deals with either player count. Another 53 types let three players reach a trap, even though every starting deal has a way out. The distinction is between a deal where **every** choice keeps you in a trap and one where **some** choice takes you into one.

There is also a loop you can check without a computer. Deal **J 4 5**, **2 J 6**, **3 J 7**. After the opening J and 2, the hands read `4 5 J 2 / J 6 / 3 J 7`. Lay three tricks, `4 J 3 / 6 J 5 / 7 J 4`. Each player takes one pile. The first player leads again with `2 7 J 4 / J 3 / 6 J 5`. The only changes are the exchanges 2 ↔ 4, 3 ↔ 6 and 5 ↔ 7. The next three tricks undo them. Everyone still has cards.

**Do the six ordinary cards need different ranks?** Keep the jacks in place and write the deal as `J a b / c J d / e J f`. After the opening `J c`, the six piles are `a J e`, `d J b`, `f J a`, `c J d`, `e J f` and `b J c`. Then the position repeats. These piles compare every pair in each of two sets, {a, e, f} and {b, c, d}. No slap occurs exactly when each set has three different ranks. Ranks may repeat across the sets. For example, `J 4 4 / 2 J 6 / 2 J 6` loops without a slap, even though each ordinary rank appears twice. With three available ordinary ranks, each set can be filled in six orders, giving 36 such deals. With only two ranks it is impossible. The [replay tests](../tests/test_egyptian_ratscrew_paper.py) check every assignment in both cases.

**What if winning requires collecting the table too?** [Bicycle](https://bicyclecards.com/how-to-play/egyptian-rat-screw) says the winner obtains all the cards and permits empty-handed players to slap back in. Keep only pairs and sandwiches and change just the stopping rule. Let the last player keep laying cards until the pile is collected. On the earlier nine-card deck with two jacks and two twos, five more patterns can now loop. The chance of infinite play rises from 2.51681% to 2.51709%. Both round to 2.52%. The rules disagree on real deals even when that headline stays the same.

**How to check it.** Run `python -m egyptian_ratscrew.census` with a C++17 compiler. The program deals in rotation, starting with the leader. It visits 8,783,064 nine-card patterns and 63,551,960 ten-card patterns for each player count. Each row of [the record](census.json) gives counts of almost-sure finishes, unavoidable loops and mixed starts, then a flag for a closed class with continuing slaps. Omitted deck types finish almost surely from every deal. The patterns have equal weights *within* a deck type.

Work backward from finishes to mark every position that can finish. All unmarked positions are traps. Work backward from those traps to find the starts that can reach them. If the only positions reachable from a start have some route to a finish, Theorem 1 gives almost-sure termination. A separate check works backward from positions with no route to another slap. Any positions left over force slaps forever. The [Python check](check_census.py) instead plays one card at a time up to each slap and looks for closed groups of positions. The [tests](../tests/test_egyptian_ratscrew_check_census.py) compare both approaches and replay the two deals.

### What the slap randomness buys

Beggar-my-neighbour has no chance, so each deal either ends or loops. Whether some deal loops was asked by Conway and was open for decades. [Paulhus (1999)](https://doi.org/10.2307/2589054) built looping games for reduced decks. [Casella et al. (2024)](https://arxiv.org/abs/2403.13855) settled the question for the full deck with a deal that loops, and they list as still open how many loops can be reached from a deal and how many deals with equal hands loop. [Andorno et al. (2026)](https://arxiv.org/abs/2602.23406) find further loops with an automated search in standard and generalized settings. So termination for every deal is no longer an open problem; it is false.

Two papers add chance to games of this kind and prove that the expected length is finite. [Lakshtanov and Roshchina (2012)](https://arxiv.org/abs/1007.1371) show that War can loop under a fixed rule for the order in which a winner returns the two cards. If each player sometimes uses the other order, every position can reach the end, so the expected length is finite. [Aleksenko and Lakshtanov (2013)](https://arxiv.org/abs/1109.1460) prove the same for games of the Beggar-my-neighbour kind in which the player who leads each trick is chosen at random and each trick is shuffled before it goes under a hand. In both models chance acts at every trick. In Egyptian Ratscrew as modeled here, it acts only when a pile can be slapped. That is why the six-card trap exists here, while their theorems rule out traps in their models.

Precisely, random slaps buy three things and cannot buy a fourth.

1. The question becomes one of reachability: the game ends with probability 1 from every deal exactly when no trapped position can be reached from a deal (Theorem 1).
2. When that holds, the tail has an explicit geometric upper bound, and the exact rate is the largest eigenvalue of the chain (Theorem 1 and the remark after it).
3. On small decks, a run of slaps won by one player finishes every game that can finish (computed).
4. Random slaps cannot rescue a position whose play never offers a slap (Proposition 2), nor, as nine cards show, every position whose slaps all lead back into the same loop. A full-deck loop with no slaps would have to avoid pairs and sandwiches of every rank. Long's loop avoids royal slaps, but the eleven-card obstruction forces an ordinary slap. Whether another loop can avoid both remains open. And offering a slap does not by itself ensure an ending, as the nine-card trap shows.

### How each claim is known

| claim | how it is known |
|---|---|
| Theorem 1 and Proposition 2 | proved by hand above |
| the six-card trap and its loop of six cards | hand trace above, and by `slap_free_cycle` |
| no trap with five or fewer cards; which decks of six to nine cards have one | exact: every deck type, by `traps.py`; six cards also by `decks_with_traps` |
| the nine-card deal that never ends though slaps happen | exact: every reachable position by `moves` alone (`never_ends`, tested in CI); the chain's closed classes; 1,000 seeded games of `play_game` |
| the table of small decks, the three-player figures, the three findings under the table | exact: every position built by `chain`, trapped ones found by backward search (`can_end`), constants by `uniform_bound`, rates by power iteration (`decay_rate`) |
| exact rates and lengths | checked against a dense eigenvalue solver, a linear solve and full enumeration on the deck 2 2 3 3 J Q (tests) |
| `moves` follows the rules of `play_game` | the same seeded games played both ways, for two to four players (tests) |
| royal slaps in the known loops, the template search | computed from the decks in Casella et al.; a fast loop finder checked against `beggar_loop_tricks` on a sample |
| an ordinary slap in every rank assignment to Long's loop | eleven-card argument above, with its finite conflicts checked by two replays and by enumeration of compatible sets of four cards |
| tail rates for 2 2 3 3 4 4 J J and the full deck, games from the looping deal | simulated, with seeds and intervals as given |
| termination for the full deck | not known |

## Open questions

- Can a deal of the full deck reach a trapped position? A trap with slaps in it, as in the nine-card deck, would not show up as a slap-free loop of Beggar-my-neighbour, so searching those loops is not enough.
- At ten cards the 18 deck types with trapped starting deals agree across two and three players. Is there a reason that agreement should persist at larger sizes? The lists of reachable traps already differ.
- What is the smallest deck with a closed class where slaps continue forever for three players? It needs at least eleven cards. For two players nine suffice.
- Is the seat effect with four players zero, or too small to see in 200,000 games?
