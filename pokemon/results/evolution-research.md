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

## What can a descendant learn after it inherits a team?

The evolutionary optimization handoff suggests separating a mutable
recipe from the team that ultimately fights. [Hinton and Nowlan](https://www.complex-systems.com/abstracts/v01_i03_a06/)
showed how lifetime learning could guide selection in a deliberately
sparse toy problem. In the supplied example, if no bit is fixed wrong
and k bits are plastic, one uniform guess succeeds with probability
2⁻ᵏ. With T independent guesses the chance of at least one success is
1 − (1 − 2⁻ᵏ)ᵀ. A fixed wrong bit makes success impossible. This
explains why partial progress can affect fitness before every bit is
fixed. Tower teams have many viable solutions and noisy observations.
We should not assume the same effect.

We can test one prerequisite using the [P75 edit curve](../edit_budget.py).
Let S be a subset of the 12 edits offered to one trio. Always include
the original. Choose the highest mean on the first eight lists, breaking
ties by earlier build number. Measure its change from the original on
the final 24 lists. Average that change over every subset of a given
size and then over the 27 finalists. This isolates the choice budget
within the recorded alternatives. It uses no new battles.

| Edits offered | Selection gain | Final gain | Paired 95% interval on final gain |
|---:|---:|---:|---:|
| 1 | +0.33 | −0.06 | −0.14 to +0.03 |
| 3 | +0.79 | −0.09 | −0.25 to +0.09 |
| 6 | +1.25 | −0.06 | −0.31 to +0.20 |
| 12 | +1.85 | −0.03 | −0.41 to +0.33 |

All 110,592 subset decisions reuse just 24 common final lists. Those
lists are the units we resample. The choices are dependent. This
retrospective check measures adaptation within a fixed menu. It cannot
demonstrate genetic assimilation or predict the benefit of a new menu.

A direct inheritance test would give every parent the same allowance
for local edits. In a Baldwinian arm the adapted team earns the score,
while descendants receive the unedited recipe. In a Lamarckian arm the
edits also pass to descendants. See [Liu and Iba](https://doi.org/10.20965/jaciii.2011.p1300).
Evaluate descendants twice on fresh lists, before and after their own
adaptation. Give both arms identical total training effort. An advantage
only after adaptation suggests that the inherited recipe benefits
from coaching. A gain before adaptation is a different finding.

A third possibility comes from [Reynolds and Sverdlik](https://doi.org/10.1109/ICEC.1994.349983).
Keep an archive of transferable lessons outside any one lineage.
For example, a team can offer a move replacement to unrelated teams
with the same species. Credit it only after recipients improve against
matched opponents. Compare copying successful edits with copying the
most frequent edit and with a randomly chosen valid edit. Keep the
recipient test separate from donor selection. That distinguishes useful
transfer from the popularity of a trait carried by many winning teams.

## What learns when the player is a JavaScript file?

In P75 and P76, [our JavaScript player](../emerald_player.js) chooses
moves and switches using fixed rules. [The worker](../emerald_worker.js)
asks each side to choose and gives both commands to Pokémon Showdown.
Python changes the teams and scores the resulting streaks.

In [P58](p58.md), the network also acted in JavaScript. The function
`logits` in [universal_worker.js](../universal_worker.js) joins a state
to each available action’s features. It scores that vector with
`v · tanh(Wx + b)`. The three arrays came from Python. During training
the player samples an action using softmax. During testing it picks
the highest score. In three-on-three singles it can consider up to
four moves and two switches. The [encoder](../universal_obs.js)
omits voluntary switches under uncertain trapping. This can exclude
a switch that would have succeeded. Each decision sends one command.

[The Python trainer](../universal_net.py) runs REINFORCE with Adam.
It multiplies the gradient of each chosen action’s log probability
by the game reward minus an exponential moving average. It adds these
terms within a game and averages over games. Each of five networks
played 64 batches of 64 games, half against a script and half against
a frozen snapshot refreshed every eight batches. In this generated
level-100 benchmark, the learned policy still trailed the script.

[P60](p60.md) used [scikit-learn](../p60.py) for a different job.
Five MLPRegressor fits used 6,234 chosen decisions from the same
512 battles to predict final return. The predictions adjusted a
frozen policy’s action scores. We have no observed return for the
other choices at those same turns. This limits causal interpretation.

## Did a successful parent actually pass on a species?

The [P76 transmission table](p76-transmission.json) reconstructs all
209 species, both methods and all five updates from recorded masks.
The arithmetic separates the popularity of a parent from which parts
were copied, a distinction also useful in cultural evolution.

For a species, give each team an indicator x equal to one when present.
A is the sum in the old population. For each accepted descendant,
credit a retained team or sole parent its x. For a two-parent child
credit (x₁ + x₂)/2. P is the sum of these credits. M counts actual
teams carrying the species after aligned crossover and before editing.
B counts those after editing. Survivors enter all three new sums.

```text
B − A = (P − A) + (M − P) + (B − M)
        selection   mixing    editing
```

In the last mating update for Latios the four values were 333, 486.5,
493 and 449. The increase of 116 teams equals 153.5 + 6.5 − 44.
Divide by 28 × 64 for a frequency change. A half is parent credit,
never a fractional Pokémon. Each contribution sums to zero across
species because every population keeps exactly three species per team.

This retrospective decomposition includes feasibility filtering.
It does not treat copies as independent observations or estimate
Latios’s causal contribution to winning. A useful member can carry
a neutral teammate along with it. In particular, the conformity rule
in the accompanying interactive example is a binary illustration.
The optimizer does not copy a team in proportion to how often it occurs.

```sh
python -m pokemon.transmission run76 --out recount-transmission.json
```

## What would DEAP or PyGAD change?

For a follow-up on specialist selection, use [DEAP’s operators](https://deap.readthedocs.io/en/master/api/tools.html)
inside an explicit evaluation loop. An automatic epsilon-lexicase
selector could consume a vector of scores on multiple matched lists.
The order in which cases are considered would vary across draws.
Two cases per generation give little resolution. First compare at a
larger common case budget and charge every extra battle to both
methods. Keep an independent final evaluation and the existing
per-slot inheritance records. A genealogy by itself cannot say
which traits survived the last edit.

DEAP’s [tournament implementation](https://deap.readthedocs.io/en/master/_modules/deap/tools/selection.html)
uses repeated random choice. Three draws from 64 contain a repeat
with probability 1 − (63/64)(62/64), about 4.64%. Our contests
sample without replacement and exclude the first parent from the
second contest. Swapping the selector silently changes the experiment.
The usual [invalid-fitness pattern](https://deap.readthedocs.io/en/master/examples/ga_onemax.html)
also needs explicit invalidation of unchanged survivors whenever
the opponent lists change.

[PyGAD](https://pygad.readthedocs.io/en/latest/pygad.html) offers
batched evaluation, gene constraints and custom variation. It is
a plausible fit for a vector of mutation weights. Its
[fitness reuse rules](https://pygad.readthedocs.io/en/latest/fitness_calculation.html)
can retain scores for elites or parents from a previous generation.
Disabling automatic retention also changes survival. A matched test
must preserve the intended survivors while recomputing scores on
new lists. A per-gene constraint cannot by itself certify the joint
use of scarce teaching resources across three Pokémon.

We did not add either dependency to the recorded trials. Before
adopting one, require exact agreement on stored setup identity, legal
moves, parent eligibility, accepted births and fresh scores for a
small fixed fixture. Then test the new selector as the only change.

[P79](p79.md) now tests that selector on four lists per generation.
DEAP reproduced the filtering decisions given our draws and tie rule.
A PyGAD fixture exposed stale elite scores under changing objectives.
We kept both frameworks in an isolated verification script. The
measured gain did not meet the rule for changing parent selection.
