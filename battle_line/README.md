# Battle Line

You hold the blue 10. Can you claim the flag?

You have a red 7–8–9. Your opponent has a blue 8–9. No Tactics cards
are in play. Under the standard rules, what you play elsewhere matters.

- **Keep the blue 10 in hand.** You can't claim yet. Only face-up cards
  count as proof, so you can't rule out a blue 8–9–10.
- **Play the blue 10 at another flag.** Now you can claim before you draw.
  The only other blue Wedge is 7–8–9. That ties yours, and you finished
  first. Every other formation ranks below a Wedge.

Unplayed Tactics cards don't enter the proof.

[Full English rules (PDF)](https://content.cmpl.org/bg/BattleLine.pdf)
by Reiner Knizia, © 2007 GMT Games. See pages 2–3 for formations and
claims, and pages 3–4 for Tactics and the advanced rule. Clinton-Macomb
Public Library hosts the scan. Redistribution terms are unknown.

## Run a match

From the repository root, watch the greedy player face a random opponent.

```sh
uv run python -m battle_line.sim --seed 7 --trace
uv run python -m battle_line.sim --games 100 --first random --second greedy
uv run python -m battle_line.sim --games 100 --second greedy --advanced
uv run pytest tests/test_battle_line.py
```

P0 starts. Flags run from 0 to 8. A dot in the final line marks an open
flag. Each game adds one to the seed. Use `--no-tactics` to play with
Troops alone. The trace shows both players' actions, including private
Scout returns. Keep it away from agents during play.

[Rules and edge cases](docs/rules.md) · [Simulator](game.py) · [Policies](agent.py)

## Write a player

A player receives a frozen view and legal moves. It returns one move.
The view includes your hand, the public layout, placement times and deck
sizes. Your opponent's hand and the deck order stay hidden.

```python
from battle_line.agent import greedy
from battle_line.sim import play


def first_legal(view, moves):
    return moves[0]


game = play(first_legal, greedy, seed=7)
print(game.winner, game.stalled)
```

For individual decisions, call `game.view()`, `game.legal()` and
`game.step(move)` on a fresh `Game` from `battle_line.game`.
The game rejects illegal moves before changing state.

The greedy player favors formations it can finish from hand. It gives
extra weight to flags that would win the game for either side. It can
miss a better move. For example, it scores the flag where it plays
a Troop and can miss a claim that the play unlocks elsewhere. The random player
takes available claims and avoids passing when it can play.
