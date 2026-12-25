# When should we mate two Tower teams?

Mate teams when you change species. To find good trios, scoring each member
across all its teams did better still.

## What have our own tests shown?

Gains are extra wins per attempt against opponents that are new to the search,
unless a unit is given. Brackets hold 95% intervals.

| Idea | Compared with | Gain | Verdict |
|---|---|---:|---|
| Change species and lead, not only builds ([P74](p74.md)) | builds only | +3.68 [2.26, 5.15] | Helps |
| Copy members on their own merit ([P93](p93.md)) | mating winning teams | +3.42 [0.77, 5.95] | Helps |
| Mate two parents, then mutate ([P78](p78.md)) | mutating one parent | +2.72 [1.48, 4.04] | Helps, and held on fresh lists |
| Evolve builds of a fixed trio ([P71](p71.md)) | independent edits | +0.12 [−0.05, 0.26] | No clear gain |
| Evolve random builds of a fixed trio ([P69](p69.md)) | more random builds | +0.03 [−0.14, 0.21] | No clear gain |
| Mate from a larger pool ([P72](p72.md)) | independent edits | +0.03 [−0.13, 0.20] | No clear gain |
| 16 teams per generation ([P73](p73.md)) | 4 teams, more generations | −0.05 [−0.15, 0.04] | No clear gain |
| Inherit mutation rates ([P77](p77.md)) | fixed rates | +0.26 [−0.78, 1.40] | No clear gain |
| Let specialists be parents ([P79](p79.md)) | highest average | +0.42 [−0.91, 1.90] | No clear gain |
| Vary how teams combine and change ([P98](p98.md)) | combine then edit | +0.04 [−1.95, +1.99] | No clear gain |
| Evolve player rules with the team ([P74](p74.md)) | the usual player | −1.22 [−2.92, 0.49] | No clear gain |
| Pass on a tried change, Lamarck ([P93](p93.md)) | judge by it only, Baldwin | −0.13 [−2.21, 1.83] | No clear gain |
| Copy a winning team whole ([P93](p93.md)) | mating | −3.08 [−5.91, −0.28] | Unclear after correction |
| Copy members common among winners ([P93](p93.md)) | mating | −2.15 [−4.18, −0.40] | Unclear after correction |
| Let a model propose player rules ([P65](p65.md)) | random changes | +0.82 points [−0.16, 1.86] | No clear gain |

The pattern is that who is on the team matters more than how the search is
tuned. One lucky streak can crown a team, while a species appears in many teams
and its luck averages out. Member scores fitted to one attempt per trio also
chose a [better shortlist](p90.md) than retesting whole trios did, by 6.41 wins
[4.51, 8.34].

P78 retested the finalists of [P76](p76.md), so the two are one set of 28
searches. The P74 gain was a secondary comparison and also includes mating.

Most of these tests use one simple player, level-50 Emerald singles and preset
builds. P65 used level-100 singles. A [stronger player](p94.md) can rank teams
differently, so the table does not say which search works best when that player
judges.

### Which ideas are still untested?

Islands, and a bonus for rare members, ran only in P93's simulated Tower and did
not beat mating there. We have not tried learned gene groups (GOMEA), choosing
mates by complementary failures, an archive of different kinds of strong team
(MAP-Elites), or indirect encodings that grow a team from a smaller recipe.

[P98](p98.md) tried more movesets but fewer ordered lineups at the same budget.
[P99](../../experiments/plans/P99.md) asks whether member scores also
help when the stronger player judges.

## When does a parent only look good?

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
tested mating. The learned blocks, complementary mating and archive
experiments above still require their own preregistered comparisons. A result on a restricted preset screen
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
operator. [P77](p77.md) compared it with the same local transfers and
species neighborhoods at fixed settings and found no clear gain.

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
[P93](p93.md) tried both arms with one changed member per newborn and
could not tell them apart.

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
