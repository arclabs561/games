# Games research and editorial plan

See [open questions](../OPEN.md) for the full list. Before running a new experiment, record the comparison and stopping rule in [the study plan](../experiments/METHOD.md).

## What changes when people play?

- [ ] **Tenzi.** Can players save [24 milliseconds a game](../tenzi/README.md)? That prediction assumes one second per roll and a tenth of a second per check. Time each player three ways. Never check the misses, check only at two or three matches, then check at four as well. Randomize the order. Measure scanning separately from moving dice.

- [ ] **Boggle.** Randomize which words people learn. Record guesses independently on matched boards and cross out duplicates. Compare unique points per minute with no study.

- [ ] **Codenames with new players.** All 68 [C4](../codenames/results/c4.md) test games share a training player. [C15](../codenames/results/archived-followups.md) changed distractors on training turns and helped the language model more than its control. Neither tests unfamiliar people. In the human study (Part B), vary clue order and report first exposures separately.

- [ ] **Codenames with unfamiliar partners.** The [C13 replay](../codenames/results/archived-followups.md#c13-who-is-guessing) puts population training behind self-play and ahead of asking for one word with GPT and Llama. Compare whole games with the same boards, partners and clue restrictions. Fix the value of a turn, then report paired wins, turns, illegal clues and intervals.

## What could the records settle?

- [ ] **Chess ratings.** Of 18,285 apparent newcomers, 963 had 30 consecutive games. The median of 11 belongs to the 960 who crossed the inferred threshold. [Changing opponent uncertainty](../chess_ratings/README.md) can reverse a verdict. Recover the original rows and vary the record length. In a separate sample of 323, why were only 70% within 100 points of their game-61 rating at game 20, against 84% in simulation? Neither comparison measures true strength.

- [ ] **Chess predictions.** Interval coverage rose from 88.9% to 96.7% as median width rose from 728 to 1,033 rating points. [Prior widths](../chess_ratings/results/sensitivity.json) and the paired evaluator are ready. Recover the rows and measure error by clock and rating. Small rating changes alone do not establish low uncertainty. Separately, settle [R1’s threshold](../chess_ratings/README.md#does-a-puzzle-have-a-single-difficulty) before scoring puzzles. The curve crosses half repeatedly in 1,291 validation puzzles.

- [ ] **Pokémon.** The 77.6% challenger won 75.2% and 70.6% on [archived battles](../pokemon/results/p2.md) without and with voluntary switching. The interval for the change in payoff includes zero. The five flagged damage checks cannot affect either comparison directly. Investigate their cause and use fresh paired seeds for a prospective test with the same teams and mechanics.

- [ ] **Yahtzee.** With only Chance open, keeping four ones when the bonus is live adds [0.114 per game](../yahtzee/results/chance-replay.json) for the exception rule. At eight rules a larger upper multiplier lost 2.006 and chasing straights sooner lost 10.249. [Three readings of Glenn](../yahtzee/results/card-search.md) miss his 218.18. Compare individual decisions with an original implementation if one surfaces.

## Keep or cut?

- [ ] **Codenames case files.** [Board 015](../codenames/results/diagnostics/cases/c10-015.md) supplies the playable example. Keep it and boards 209 and 230, where the disagreements go in opposite directions. First reproduce all ten cases from a clean checkout with `uv run python -m codenames.diagnose case C10 <board>`. Before proposing removal of the other seven, update [the table](../codenames/results/diagnostics/disagree.md) and the generator. Test the commands and the three retained cases.

- [ ] **Magic: The Gathering** lives on `github/decks/embeddings` at `e78793b`. Keep it separate from the 18 main studies. If resumed, use its D1 plan and untouched drafts. Compare recovery of color pairs with predicting wins. Include a same-color baseline and avoid using a player's future games to estimate prior skill.
