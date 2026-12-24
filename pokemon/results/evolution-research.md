# When should we mate two Tower teams?

A parent can look excellent because it happened to meet opponents it
beats. A child can have two parents in the log and still inherit every
distinguishing trait from one. The useful test is whether crossing
parents helps after the teams leave the opponent lists that chose them.

In [P72](p72.md), 4,742 of 9,450 children retained distinguishing
traits from both parents. The 111 selected edits gained 5.32 wins
over their originals on the first two lists and 0.42 on twelve fresh
lists. In [P74](p74.md), changing species and order helped more than
adding a few player rules. Neither study isolated mating.

## What P76 actually tests

[P76](../../experiments/plans/P76.md) compares mating plus mutation
with mutation alone. The control draws the same two contests and
supplies the first parent twice to the crossover code. This preserves
the editing rules. Rejected proposals can differ, so compare how
many proposals were needed as well as accepted team budgets. Compare
finalists on common fresh opponents. Keep the battle player fixed.

The strongest evidence for useful mating would be a gain on those
fresh lists together with frequent transmission of different parental
traits. Transmission alone says nothing about whether the traits help.
One parent can supply a whole species. When both have the same species
we can instead trace the specimen, moves, held item and training.
The audit follows the original slots even when the child changes leads.

## Which changes deserve another experiment?

### 1. Spend extra battles where a decision is close

[Branke and Schmidt](https://www.cs.york.ac.uk/rts/docs/GECCO_2003/papers/2723/27230766.pdf)
study the tradeoff between resampling noisy fitness and trying more
individuals. [Jamieson and Talwalkar](https://arxiv.org/abs/1502.07943)
analyze successive halving. Their guarantees depend on the evaluation
model. A Tower list is a sequence of correlated fights and its cost
depends on how long a team survives.

Try a second common list for candidates near the survival cutoff.
Reserve some evaluations for randomly chosen rejects so we can estimate
how often early elimination discarded a later winner. Compare against
a fixed number of lists at equal actual battles. Report the probability
of reaching 35 and the average streak separately. They reward different
parts of the outcome distribution.

### 2. Preserve useful combinations

[Sudholt](https://doi.org/10.1162/EVCO_a_00171) shows how crossover
can combine neutral changes on specific benchmark functions. The
proof does not transfer to Pokémon. [Dushatskiy and colleagues](https://arxiv.org/abs/2109.05259)
describe GOMEA, which learns groups of dependent variables and mixes
them together. A concrete risk here is separating a weather setter
from the teammate that benefits, or a move from training that lets
it secure a knockout.

Compare the current block masks with whole-member transfers and
paired transfers chosen using training data only. Charge trial swaps
to the same battle budget. Record child minus parent on identical
unseen lists. Holding the order fixed during a two-member transfer
isolates the effect of moving that pair. A frequent pair alone may
simply reflect shared ancestry.

### 3. Choose mates by complementary failures

[Fernandes, Merelo and Rosa](https://arxiv.org/abs/0904.3063) study
mating dissimilar individuals on changing benchmark functions.
[La Cava, Spector and Danai](https://doi.org/10.1145/2908812.2908898)
develop epsilon-lexicase selection for regression. This filters
candidates by individual cases with a tolerance for near ties.

A Tower adaptation could draw the first parent by average performance,
then choose the second from opponents where the first parent struggled.
Use an additional fixed bank of standalone matchups for that choice.
An opponent a team never reached is missing data. Coding it as a loss
would systematically favor teams with longer early streaks. Compare
failure-based pairing against random, similar and dissimilar species
pairing. Match the number of candidates and extra diagnostic fights.

### 4. Keep several kinds of strong team

[Mouret and Clune](https://arxiv.org/abs/1504.04909) introduced
MAP-Elites, which keeps high performers in different parts of a
descriptor space. [Flageat and Cully](https://doi.org/10.1109/TEVC.2023.3273560)
study uncertainty in quality-diversity archives. [Deep grids](https://arxiv.org/abs/2006.14253)
keep several candidates per cell. [Multi-emitter MAP-Elites](https://arxiv.org/abs/2007.05352)
uses a bandit to allocate effort among proposal mechanisms.

Start with cells for lead species and a coarse preparation budget.
Keep several candidates per cell and re-evaluate them with fresh lists
before publication. Report both the fraction of cells represented
and how many retain a team within one win of the best confirmed mean.
An archive can gain coverage while losing strength. Treat one win
as an explicit practical tolerance and show sensitivity to that choice.

### 5. Separate adaptation to rivals from success in Emerald

[Reis and colleagues](https://doi.org/10.1109/TG.2023.3273157)
investigate adversarial team building in the VGC AI competition
framework. Their setting motivates a separate challenger league.
A champion can lose to new counters without losing its value against
the fixed Tower distribution. Keep a historical cross-play matrix
with side swaps and held-out challenge seeds. Report exploitability
on that matrix alongside the official-style streak objective.

## Reading limits

These are design leads from selected primary papers and abstracts.
Their experiments cover different tasks and noise models. We have
implemented the mating ablation. The proposed racing, learned blocks,
complementary mating and archive experiments above require their own
preregistered comparisons. A result on a restricted preset screen
cannot settle them.

## Can one gene be more likely to change than another?

Yes. The frequency of an edit and its size are separate parameters.
A species substitution changes the legal moves and often the role
of a team member. Moving eight EVs between stats may leave the actual
level-50 stats unchanged. Equal probabilities would not imply equal
effects on battles.

[Beyer and Schwefel](https://doi.org/10.1023/A:1015059928466) describe
self-adaptation in evolution strategies. [Li and colleagues](https://doi.org/10.1162/evco_a_00059)
extend evolution strategies to mixtures of numerical and categorical
variables. [Dang and Lehre](https://arxiv.org/abs/1606.05551) analyze
self-adaptation of discrete mutation rates under specific population
assumptions. None establishes that our Tower objective benefits.

The opt-in [adaptive operator](../adaptive_edits.py) stores six positive
proposal weights per team. The starting proportions match P74's
species, lead, move, item, training and specimen probabilities. A child
combines each parental parameter by geometric mean and multiplies by
independent log-normal noise with log standard deviation 0.2. It bounds
each weight between 0.5 and 100 before normalizing the choices. Legal
and duplicate checks can change the observed frequencies.

Two additional inherited parameters govern size. A training edit
moves a multiple of four EVs between stats, with a starting target
of 16, clipped to available EVs and capacity. Reject a transfer if
battle stats stay unchanged. A species change draws from the nearest
eligible alternatives by squared distance across six base stats,
starting with 16 neighbors. Similar stats do not imply similar moves,
abilities or defensive matchups. These are trial defaults.

The strategy affects proposals only. Equal battle configurations
still count as duplicates. A change to strategy alone earns no new
evaluation. We tested inheritance and legality in two-generation
fixtures with the pinned engine. P75 and P76 did not use this
operator. To test it fairly, compare against the same local transfers
and species neighborhoods with inheritance noise disabled. Keep
parent choice, opponents, budget and final evaluation fixed.
