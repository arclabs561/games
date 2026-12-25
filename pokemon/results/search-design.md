# Should teams evolve by playing knockouts against each other?

In simulation, yes, with two changes. Play one small knockout per generation
rather than averaging several, and never trust the last champion. Hold a
separate playoff before naming a team.

No real battle is behind this page. It uses made-up Pokémon to choose a design
before [P110](../../experiments/plans/P110.md) spends real ones.

## What is a knockout as fitness?

Thirty-two teams enter a bracket. A team's fitness is the number of rounds it
wins, from 0 to 5. The top two stay, and winners of three-way contests mate and
sometimes change a member. The children enter the next bracket.

The score is the **field win rate**: a team's chance of winning one battle
against a strong team drawn at random. At 50% it is an average strong team.

## What does each battle buy?

Cells show the field win rate of the team named after a 320-battle playoff,
averaged over 80 simulated searches. The standard error is 1.2 to 1.7 points.

| Search battles | One knockout | Four averaged | Member scores | Mixed | Random teams |
|---:|---:|---:|---:|---:|---:|
| 160 | 47.6 | 38.5 | 48.5 | 51.7 | 42.7 |
| 320 | 55.9 | 47.1 | 62.5 | 58.8 | 48.1 |
| 640 | 62.5 | 54.5 | 66.7 | 66.6 | 54.3 |
| 1,280 | 69.0 | 61.4 | 69.7 | 71.1 | 58.4 |
| 2,560 | 74.0 | 66.5 | 72.3 | 73.8 | 63.8 |
| 5,120 | 75.0 | 70.1 | 74.7 | 74.9 | 66.1 |

- **More generations beat steadier scores.** Averaging four brackets makes each
  score less noisy but leaves a quarter of the generations. It trailed at every
  budget.
- **Gains shrink.** Doubling the budget bought one knockout 5 to 7 points
  around 1,000 battles and 1 point by 5,000.
- **Member scores learn fastest.** They pool every battle a Pokémon has played.
  Knockouts catch up once they have enough battles.
- **Mixed is the safe choice.** It breeds from the knockout and fills 12 of 32
  places from member scores. It led or came within 4 points of the lead in
  every row.
- **The last champion is a poor pick.** After 2,560 battles it won 56.5%,
  against 74.0% for the playoff's choice. Five wins can be luck.

One search is a gamble. At the same budget, the final win rate varied between
searches with a standard deviation of 11 to 15 points.

## Would that hold for real teams?

It depends on how often A beats B, B beats C and C beats A. We sized that effect
from the [P48](p48.md) tables, where fifteen teams per generation all met. Its
spread there was 1.0 to 2.1 in log odds, and we used 1.8. At twice that, the
knockout's lead over random teams at 1,280 battles fell from 10.6 points to 2.7,
and mixed led.

P48's teams were already selected, each side used a simple player, and our
members and pairs simply add up. Real teams may not. P110 tests the order with
real battles.

Run `python -m pokemon.search_design` to repeat the
[results](search-design.json).
