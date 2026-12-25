# Can a model improve the battle player?

A stronger trio and a stronger player are different experimental outcomes.
To measure player improvement, keep the teams fixed and change only the
program choosing moves and switches. To measure team improvement, keep that
program fixed. Test their interaction separately by having each player use
each set of teams.

## What the research supports

| Approach | What changes | Evidence and scope |
|---|---|---|
| LLM-guided evolution | A description of a heuristic and its executable implementation | [Liu et al., *Evolution of Heuristics*](https://proceedings.mlr.press/v235/liu24bs.html) evolve both natural-language ideas and executable heuristics for optimization. This motivates proposing player-program changes; it does not establish their value in Pokémon. |
| LLM-assisted battle search | Action proposals, an opponent model and a position evaluation | [Karten et al., *PokéChamp*](https://proceedings.mlr.press/v267/karten25a.html) combine these components with minimax search in Generation IX OU. This is evidence for an LLM-assisted player architecture, not evidence that our Generation III player already has those capabilities. |
| Learning from battle trajectories | Parameters of a learned policy | [Grigsby et al., *Metamon*](https://arxiv.org/abs/2504.04395) use reconstructed trajectories, imitation learning, offline reinforcement learning and self-play fine-tuning for the first four generations. This is the closest of these sources to learning a reusable player from battle experience. |

These are different uses of a model. A model that writes a rule between
generations does not necessarily run during a battle. A policy trained on
trajectories does run during a battle. Neither description alone tells us how
strong the resulting player is; that requires evaluation under the intended
rules and information limits.

## Recommendation: test constrained program mutation alongside RL

The following is an untested proposal, not a reported result.

Start with a fixed collection of legal trios and a frozen opponent collection.
Let a local model propose player offspring between generations. Each proposal
must use a small, typed instruction language: observable conditions, bounded
expressions and scores for legal moves or switches. Do not execute arbitrary
generated JavaScript. Validate each proposal before evaluating it, and retain
the proposal, parent, model version, input and evaluation record.

The instruction language determines what the player can express. A language
limited to immediate damage and fixed bonuses cannot express an arbitrary
multi-turn strategy. Any claim about discovering strategy must name those
limits. Model-authored rules remain rules; selecting them by battle score is
program evolution, not evidence that a neural battle policy learned them.

Compare three players: the existing frozen player, a player evolved with
random mutations in that same instruction language, and one evolved with
model-proposed mutations. Separately evaluate a trajectory-trained policy
using the Metamon approach where its assumptions and implementation fit.
Keep simulator battles equal for the mutation comparison, and report model
inference time, training time and total local compute separately. An equal
battle count alone does not make the compute budgets equal.

Freeze the resulting players before testing on unseen trios and fresh battle
seeds. Give every player the same observations and legal actions. Compare
players on the same test teams, opponents and seeds, including starting-side
swaps. Report uncertainty across independent training runs and results against
several fixed opponent players. A single changing opponent population cannot
establish general improvement.

Prefer trajectory learning as the main route to a broadly learned player;
use constrained program evolution as a smaller, inspectable comparison. This
recommendation would change if model-proposed rules repeatedly improved
held-out performance at a competitive total compute cost. None of the three
sources establishes that outcome for this project.

## What newer work changes

Read on 24 December 2026. None of these results was reproduced here.

**Search did more than training in one doubles agent.**
[Yu's PokaiTrainer](https://arxiv.org/abs/2608.29197) solves each turn as a
matrix game, because both sides choose at once and a fixed reply can be
exploited. Its trained policy, played without search, lost to a shallow search
with a simple score. With search it beat that baseline. It won 89 of 150
best-of-three sets on Showdown's ladder and settled near 1350 to 1400 Elo,
which is not superhuman. It played with open team sheets, so opponents' moves
and items were known. Ours are hidden.

Our `search` player differs in two ways worth fixing. It assumes one reply rule
per simulated battle, where a matrix over both sides' commands would weigh every
reply. It also samples luck through Showdown. The paper's engine enumerates
outcomes and runs one line of play 26 times faster than Showdown.

**A ready opponent exists.** [Foul Play](https://github.com/pmariglia/foul-play)
searches singles battles in every generation. Its author says Generations 1 and
2 have been checked least.

**Practicing with more teams trades peak play for breadth.** In
[VGC-Bench](https://arxiv.org/abs/2506.10326v1), an agent trained on one team
beat an agent trained on 30 in 92 of 100 games when both used that one team. On
teams neither had practiced, the 30-team agent won 67 of 100. The 10-team agent
did about as well there. A second agent trained to beat each of the four
strongest reached about 100% wins, and three players beat one another in a
circle, so one rating can hide a bad matchup. These are doubles results.

**A fixed judge invites overfitting.**
[ASRO](https://arxiv.org/abs/2601.22896) has a language model write both solvers
and harder problems, each answering a mixture of the other's best so far. It beat
the same program search with a fixed test set on packing and routing problems.
It did not test games between players. The matching step here is to keep a pool
of players and a pool of teams, find the mixture of players that hurts the
current teams most, and search for a team against that mixture.

**Language models as mutation operators.** A
[survey by Wu et al.](https://arxiv.org/abs/2401.10034) finds evidence mainly on
small problems, notes trouble with constraints and says it is unclear whether
gains come from reasoning or chance. That supports the equal-budget comparison
with random mutation above. We read its sections on search operators, algorithm
generation and open problems, not all of its applications.

**A theory of endless evolution.**
[Eberbach](https://arxiv.org/abs/2411.15008) studies what evolving machines could
compute given unlimited generations. Keeping the best candidate and being able to
reach every candidate guarantees the optimum only in the limit. The paper says it
is not a practical guide, and it gives no rate for a finite search or a noisy
score like ours. We read through its section on convergence.

## Can evolution improve the look-ahead player?

Our tests so far evolved small settings of a simple player and gained little:
[P61](p61.md) found 1.48 points, [P65](p65.md) could not confirm it, and evolving
[player rules with the team](p74.md) or [mutation rates](p77.md) showed no gain.
Nobody here has yet evolved `search`, its settings or its code.

**Settings first.** The
[N-Tuple Bandit Evolutionary Algorithm](https://arxiv.org/abs/1802.05991) tunes
game players when each trial is slow and noisy. It learns which settings, and pairs
of settings, tend to win, then tests promising combinations. A
[later study](https://arxiv.org/abs/2003.10378) advises several separate runs, with
part of the budget kept to choose among their answers. We read only the abstracts.

**Then code, starting from real mistakes.**
[Chen et al.](https://arxiv.org/abs/2612.36782) replay lost games and swap in other
moves to find the costliest decision. A language model turns it into a rule, and
the rule must beat a rewrite made without it, on the same seeds. The check is needed.
In two games 45% and 30% of the rules helped, and 38% and 30% did harm. The
evolved program ranked seventh of more than 50 on a public Guandan ladder. Most of
that came from evolving programs at all. Adding tested rules gave a small gain in
Liar's Dice, none in Goofspiel, and one in Guandan with p only below 0.10. We read
the method and results, not the appendix. It is a new preprint.

**Teams and players together, last.**
[Policy-space response oracles](https://arxiv.org/abs/2403.02227) keep a pool of
strategies and add one that beats the current mixture. Keeping old players in the
pool guards against a new one that beats only the latest. We read the abstract.

The order follows cost. Settings need no new code. A rule from a costly mistake
needs many replays to be sure it was a mistake. Changing teams and players together
hides which of the two improved.

## A critic of our own

We trained a small network to judge unfinished Emerald battles and gave it to
the look-ahead player. It forecast winners better than counting HP, but
[the player won no more battles](p96.md).

## A published neural player

[Metamon's Kakuna](https://github.com/UT-Austin-RPL/metamon) has 142.8 million
stored numbers and plays Generations 1 to 4 and 9. Its authors estimate that it
would beat a random Showdown ladder player 82% of the time in Generation 1, 70%
in 2, 63% in 3 and 64% in 4. Those figures are for six Pokémon and the ladder's
rules. Our climbs use three at level 50 with other sets.

It now plays in our tournaments as `kakuna`. A first look at six Emerald climbs,
the same six for every player:

| Mean wins | `kakuna` | `plan` | `estimate` |
|---|---:|---:|---:|
| `iridescence` | 24.5 | 17.0 | 9.8 |
| `core` | 26.2 | 24.7 | 20.8 |

Six climbs are too few to rank players, and the lead with `core` is small.
Kakuna had never trained on teams of three. We give it the true count of
opponents left, because Metamon always counts from six. It draws each command
from its own probabilities, as its authors run it.

To run it, set `KAKUNA_HOME` to a folder holding `metamon-kakuna/` (checkpoint
34 at revision `ac8e88e7`) and `metamon-env/`, a Python 3.11 environment with
Metamon `0a00a759`, AMAGO `0974781a` and Metamon's poke-env `e1268d27`. A
decision takes about 0.2 seconds on an Apple processor.

```sh
KAKUNA_HOME="$models" uv run --locked --group pokemon python -m pokemon.tournament_run \
  emerald-climb --team emerald-core --player kakuna --runs 6 --workers 3 --deps "$deps"
```
