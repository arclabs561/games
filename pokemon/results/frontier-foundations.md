# What does “best team” mean?

Give a trainer Kingdra, Latios and Gardevoir. Give the same trainer
Kangaskhan, Latios and Solrock instead. In one P56 run the original
program scored 90 and 80 points respectively. After corrections it
scored 90 and 100. Each trio faced the same 32 opposing trios four
times. Only the code driving our side changed. We chose this example
after inspecting the results.

Across all 64 runs we removed 23 duplicate entries within runs and
compared 322 pairs. With the opponent program held fixed, 20 pairs
swapped order and 12 entered or left a tie. Only five of the 20
reversals held in each half of the repeats. Those halves still share
opponents. The comparisons share teams too. See the [full recount](p56-ranks.json).

## A tree of questions

1. **What can I enter?** Choose the game, facility, level and rules.
   Which catches, moves and resources can coexist on one save? How
   much breeding, training, resetting or trading is acceptable?
2. **Who plays the team?** Give everyone the same pilot to compare
   trios. Give every pilot the same trios to compare pilots. Then swap
   both independently. Does a team rely on a particular kind of play?
3. **Whom will I face?** An Emerald trainer drawn at win 42, an unknown
   human, and a player building a counter demand different tests.
   For the Tower use the trainer distribution at each stage. For
   actual players, estimate frequencies from representative games.
   Without those data, publish results separately under several
   opponent policies. Equal weighting is a design decision.
4. **What counts as success?** Single-game points, probability of
   reaching 70 before losing, expected wins and performance against
   difficult opponents reward different choices. Compute streaks
   along actual schedules. Raising an overall win fraction to the
   70th power assumes a constant conditional probability.
5. **What survives small changes?** Vary one specimen, move, position
   or player at a time. Repeat across opponents, acquisition attempts
   and training seeds. Keep every reranking separate from the test
   used to select a winner. Look for cycles as well as a leaderboard.

Write the expected score as V(team, pilot, opposing team, opposing
pilot, rules). Average over battle randomness first. Now specify a
distribution over those inputs or a set of plausible distributions.
A conservative team can maximize its lowest average across those
distributions. P57 asks a narrower question about each trio's own
bottom quarter of sampled matchups. A team can have a good bottom
quarter and still lose every time to one rare counter.

## How big is the problem?

A build records species, level, nature, ability, item, four moves,
IVs, EVs and other relevant attributes such as friendship. The game
determines which fields matter. A team gives builds positions and
shares an acquisition budget. The policy maps an observation history
and legal choices to a distribution over commands. The experiment
also fixes the opponent generator, seeds, search budget and metric.

Even one 48-build collection has 48 × 47 × 46 = 103,776 ordered
trios of distinct indices before checking species and items. Ignoring
order gives 17,296 sets. At level 50 in Generation III, 16 and 17 IVs
in a stat with zero EVs can give the same displayed stat because
the level multiplier rounds down. IV parity can still change Hidden
Power. Reserve order can also change a forced replacement. Merge
builds for an exact calculation only when every relevant transition
and policy observation agrees. Similar performance on observed games
is a separate empirical claim.

## Which kind of search?

Team evolution asks which lineup to try next. Battle search asks
which command to issue now. Neural training changes the function
that scores commands. Those processes can improve independently.

The [P19 probe](p19.json) knew hidden sets. It evaluated simultaneous
opening commands and replies with two chance samples for each pair
at each layer. The fixed player won 10 of 15 examples, pure maximin
8 and a randomized opening strategy 9. Only the opening changed.
This tiny diagnostic cannot rank complete players.

The [adaptive prototype](../adaptive_oracle.js) completes as many
request layers as its transition budget permits, up to a configured
depth. It returns the last complete choice or a legal fallback. Each
candidate action is scored by its worst reply, averaging sampled
battle randomness. Both sides' sets are visible. The live random
stream stays private. Forced replacements consume depth. A leaf
estimate based on HP and survivors can miss a decisive setup move.

With six commands per side there can be 36 joint commands per turn.
Two independent chance branches per joint command yield 72 children.
Three full layers at that branching factor take 378,504 transitions
including intermediate layers. Real branching varies. Sampling twice
still misses rare outcomes. Even exact pure maximin can fail in a
simultaneous game that requires randomization. In rock-paper-scissors
every fixed move has a losing reply, while a uniform mix breaks even.
A realistic policy must choose the same distribution at histories it
cannot distinguish. Solving each hidden world separately violates that
condition. An oracle is a sensitivity test. A finite search with
extra information is no certified upper bound.

## How the research branches

- [AlphaGo Zero](https://deepmind.google/blog/alphago-zero-starting-from-scratch/)
  learned Go from self-play. [AlphaZero](https://deepmind.google/blog/alphazero-shedding-new-light-on-chess-shogi-and-go/)
  generalized the recipe to chess, shogi and Go. A policy proposes
  promising actions, a value estimate scores positions, and a tree
  search using known rules improves the training targets.
- [MuZero](https://deepmind.google/blog/muzero-mastering-go-chess-shogi-and-atari-without-rules/)
  learned internal transitions, reward and value for planning.
  Showdown already provides a simulator. A learned transition model
  would have to justify both its speed and its errors.
- [Stochastic MuZero](https://openreview.net/forum?id=X6D9bAHhBQ1)
  addresses chance. [Gumbel planning](https://openreview.net/forum?id=bERaNdoegnO)
  addresses limited simulation budgets. [ReBeL](https://arxiv.org/abs/2007.13544)
  tackles hidden information through beliefs over possible states.
  Its theoretical guarantees do not transfer automatically to our code.
- [RiskZero](https://proceedings.mlr.press/v306/yassin26a.html) is a
  recent 2026 branch that models risk over trajectories. Our bottom
  quarter is across opponents, a different source of risk. See also
  [Pokémon agents and language models](player-research.md).

The shared player in P58 samples legal actions while learning and
uses the highest score at test time. It has no tree or value head.
A next comparison would use a matched simulator budget for a fixed
policy, a value-guided player with public history, and a separately
labeled full-information player. Test on held-out teams before using
any of them to select a new roster.
