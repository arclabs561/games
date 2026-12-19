# One turn too late to ask

The standard two-player game can reach 120 positions that look identical
to the player whose turn it is. They contain every ordering of the five
remaining hidden cards. Each position has score 24 and exactly one turn
left. Every slot could hold the only card that completes the blue pile.

The player's five cards in the first position are G2, Y1, R1, W1, B5,
oldest first. In the second, B5 and W1 exchange places. Every pile except
blue is complete. Blue is at four. The other player holds B2, W2, G1, Y3
in both positions. There are eight hint tokens and three lives.

Only the blue five can raise the score. The player must play slot 5 in
the first position and slot 4 in the second. Each other play loses one
life, leaving score 24. Each of the seven legal hints leaves score 24.
Discarding is forbidden with all tokens available. All twelve moves end
the game. There is no later decision for a solver to optimize.

## Why the histories really match

1. Start with the standard deck shuffled by `seeded_deck(Rules(), 5)`.
   The [witness](forced-choice.json) saves all fifty card values and the
   59 actions before the final decision. The values use the encoding in
   `hanabi/rules.py`. The tests compare the saved deck with the seeded one.
2. Construct all 120 decks by permuting the cards at positions
   36, 38, 42, 44, 49, counting from zero. These are the green two,
   yellow one, red one, white one and blue five. Each permutation keeps
   the standard multiplicities. Replay the same actions in every game.
   Every action is legal.
3. Track the physical deck positions. All five permuted cards are drawn
   by player 1 and remain in that hand. Player 1 never sees any of them.
   Every revealed card, hint and visible partner hand is the same across
   all 120 games.
4. Compare the existing observation formatter at each of player 1's
   thirty decision points. Include the entire public history and the
   candidate lists from card counting. The texts agree. All five final
   cards still have unrestricted hint masks. These facts establish that
   all 120 final positions fit the same complete record of that player's
   observations.
5. Apply all twelve legal final moves with the rules engine. There is
   exactly one move reaching 25 in each position. Each slot wins in 24
   of the 120 orderings. Every other move ends on 24. Thus every position
   permits perfection, while no choice from the common view guarantees it.

A policy using only the common information plays slot i with probability
p_i in every world. Those five probabilities sum to at most one, so at
least one is at most 1/5. Choose a world with the blue five in that slot.
The policy wins there with probability at most 1/5. Choosing each slot
with probability 1/5 attains that bound in every world. Hence the best
guaranteed chance over this family is exactly 1/5. Because one of the
five plays wins in every world, uniform play would always guarantee 1/5.
The family therefore realizes the greatest possible uncertainty for a
final choice between five slots with exactly one winning card.

Suppose instead an outside experiment chooses the 120 histories equally.
Each slot contains the blue five in 24 histories. A policy succeeds with
probability (p_1 + p_2 + p_3 + p_4 + p_5)/5, at most 1/5. The best expected
score for this experiment is 24.2, compared with 25 if the player sees
their own hand. Any policy that always plays a card attains that average,
though a fixed slot has no guarantee in the worst world.

The fixed prefix is part of the experiment. We have not shown that a
particular team strategy would produce it, or that these histories have
equal probability under ordinary play.

## A clue before the last draw

After the first 57 actions, the score is 23. Seven of the eight hint
tokens are available, so either a discard or a clue is legal. At eight
tokens the team couldn't discard. White and blue each need
their five, and one card remains in the deck. Player 0 holds the white
five. In 96 of the 120 worlds, player 1 already holds the blue five.
In the other 24, it is the last card in the deck.

Player 1 can give a rank-five clue instead of the recorded discard.
It marks player 0's white five without drawing the last card. Player 0
then looks at the partner's hand.

- If it contains the blue five, player 0 gives a five clue back. Player 1
  plays the marked five and draws the final card. Player 0 plays the
  marked white five on the next turn.
- Otherwise, player 0 plays the marked white five and draws the final
  card. Player 1 now sees the blue five and marks it with a five clue.
  Player 0 plays it on the last turn.

Both lines finish on turn 61 with 25 points. Neither requires a player
to inspect their own hand or the draw pile. The checker uses visible
partner cards to choose the branch and the current player's candidate
lists to identify a safely playable five. It also checks that identical
observations never produce different choices across the 120 worlds.

The timing matters. After the recorded discard draws the last card, there
are two points left and two turns left. A clue consumes one of those turns
without scoring. Every continuation after that clue ends on at most 24.

[H-Group's endgame guide](https://hanabi.github.io/level-8#burning-end-game-stalling)
advises spending a clue to delay a draw when drawing would end the game
too soon. Here the first clue also identifies a card worth playing.
The recorded discard costs the team the chance to win all 120 deals.

## What the checker establishes

Run `uv run python -m hanabi.forced_choice` from the repository root. It
reads the saved deck and actions, checks card multiplicities and replays all
120 histories. It compares observations and evaluates every final move,
then prints the winning counts and the scores for the illustrative pair.
The witness has no solver labels for the checker to trust. Validation
uses explicit exceptions and still rejects a damaged witness under
`python -O`.

The tests also replay the actions with a separate decoder and track the
physical card positions. The unbounded brute-force solver agrees on every
final branch. This check is small because all branches end immediately.
No external data, training or simulation is needed.

The earlier [discard example](hidden-fork.json) answers a weaker question.
Giving a red hint back preserves some perfect continuation in both of
those deals. It proves that a discard's consequence can be hidden. The
present family proves that the current player can lack any universally safe
move after a reachable history, even when card counting identifies the
remaining multiset exactly.
