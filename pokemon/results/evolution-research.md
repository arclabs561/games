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
not beat mating there. [P104](p104.md) included mate choice by extra wins
on two lists. That rule cannot detect complementarity on individual battles
hidden behind a streak ending. Learned gene groups (GOMEA), a diverse
archive (MAP-Elites) and indirect encodings remain possible directions.

[P98](p98.md) tried more movesets but fewer ordered lineups at the same budget.
[P110](../../experiments/plans/P110.md) replaces the unrun P99 proposal.
It asks about knockout selection and individual member scores in a field
of improved teams. Its objective differs from beating successive Tower trainers.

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

## Which traits belong together?

Suppose an early lead with a Water attack wins by moving first. A second
team has a harder Water attack but misses that Speed threshold. Inheriting
the attack and losing the Speed can make the new team worse. Scoring each
trait on its own misses this possibility.

Three questions about the same edit have different denominators.

1. **Conditional effect.** Keep this team, opponent and player fixed. Compare
   the win probabilities of two values of one stat over fresh battle luck.
2. **Marginal effect.** Average that difference over a stated distribution
   of teammates, opponents and the other stats. [P102](p102.md) includes
   recorded builds, independently drawn IVs and constant backgrounds. Weight
   by practice slots when the question is what the optimizer encountered.
   Weighting each species equally would answer a different question.
3. **Interaction.** Repeat the first comparison with a second stat high
   and low. Subtract the changes. A positive answer means raising the
   first stat helped more when the second was high, on the win-probability
   scale. It need not imply a direct interaction in the damage formula.
   A tie for move order, a switch, or a knockout threshold can suffice.

[Hill, Goddard and Visscher](https://doi.org/10.1371/journal.pgen.1000008)
explain why much of the observed variance can be additive even when the
underlying mechanisms interact. [Poelwijk and colleagues](https://doi.org/10.1371/journal.pcbi.1004771)
distinguish a change at a chosen background from an effect averaged over
backgrounds. [Weinreich and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC5986866/)
give the Walsh transform for complete two-level designs. [P106](p106.md)
uses it on a game simulator. It tests 64 IV vectors for one party member.
It says nothing about effects unique to intermediate values.

For a fixed matchup, let c be a coefficient of the expected win probability
and write the observed coefficient on roll r as c + eᵣ. If errors are
independent across rolls and have zero mean, the expected square of one
observation is c² + Var(eᵣ). The expected product from two different rolls
is c². This is why we multiply across rolls before averaging over matchups.
Averaging signed effects first and squaring afterward would let opposite
effects on different teams cancel. The corrected estimate can be negative
in a small sample. Its uncertainty matters more than its rank.

## What should the optimizer inherit?

Keep a specimen's IVs attached to its nature, ability and gender. The
single-IV experiments ask about mechanics. Actual evolution samples a
new specimen as a block. Training, moves and held item are separate.
Preserve move order for battle identity when a player breaks ties by
slot. A shuffled move list can retain membership without retaining order.
The [P101 ancestry records](p101-provenance.json) retain the original masks,
member alignment and accepted edits. Rejected paths cannot be recovered.

A preference for a mate changes the distribution of children. It never
enters Showdown. A popular preference might simply have belonged to the
winning team. [Todd and Miller](http://www.unm.edu/~gfmiller/new_papers2/todd%201997%20biodiversity.pdf)
study evolving preferences. [Otto and Barton](https://pmc.ncbi.nlm.nih.gov/articles/PMC1208206/)
consider selection on modifiers of recombination. [P104](p104.md) asks
whether maintaining the association helps. Its shuffled group transmits
the reassigned labels. It tests persistent association, including changes
in descendants. It does not isolate an immediate preference effect.
To isolate that effect, permute only the active choice rule while retaining
the original rule for transmission. Measure matched siblings before survival.
Do not infer its value from frequency alone.

[Potter and De Jong](https://direct.mit.edu/evco/article-abstract/8/1/1/859/Cooperative-Coevolution-An-Architecture-for)
study coadapted components. [Bijma](https://www.nature.com/articles/hdy201315)
discusses effects on other individuals. For a future component search, score
a Pokémon on several common pairs of teammates. Subtract the result of
another legal member in that same slot. Report how often the sign reverses
across pairs. A good partner for one lead can look poor under random pairing.
That is why retaining whole trios alongside a library of individual builds
is worth testing before replacing team-level selection.

[Research on mixed variables](https://homepages.cwi.nl/~bosman/publications/2016_learningandexploiting.pdf)
motivates keeping related traits together. [P105](p105.md) enumerates
feasible whole-member transfers. [P107](p107.md) tests a single choice
with [one entry per distinct team in a tie check](p107-unique.md).
[P108](p108.md) tests this operation across generations. None of these
studies learned a general dependency graph. Until an operation improves
performance on fresh opponents, keep it optional. If we later
[adapt operation frequencies](https://doi.org/10.1145/1389095.1389272),
count the rejected proposals and time as well as accepted children.
Reward performance on new practice lists and keep final evaluation separate.

## What can the next simulation buy?

If we can score four new teams, why spend one attempt on each? It
depends on what we can change before the fifth battle. The comparisons
in mating.html#methods use different populations and outcomes. Compare
the two procedures within a row. The sizes of their effects cannot rank
all six ideas against one another.

### Refine one parent or sample a new spread?

A [memetic algorithm](https://carloscotta.com/papers/neri11memetic.pdf)
spends part of the budget improving individuals. [P111](p111.md) tries
an adjacent lead order or a reachable training threshold. Replacing an
offspring slot with a local test has a cost. The parent and candidate
have to face the same trainers, and the comparison needs an ordinary
offspring in the other arm. Otherwise extra practice alone could explain
an improvement.

[CMA-ES](https://arxiv.org/abs/1604.00772) adapts the center, scale and
shape of a distribution of candidate solutions.
[Natural evolution strategies](https://jmlr.org/papers/v15/wierstra14a.html)
adjust the distribution using a natural gradient. In [P112](p112.md) the
separable version has one scale per coordinate. The full covariance model
can move allocations together. Both search over six real coordinates
that decode to 127 groups of four EVs, at most 63 groups per stat. That
decoder is many-to-one. Continuous movement can leave every stat
unchanged. Three generations give very little time to learn correlations.

### Which candidates deserve a real battle?

[P113](p113.md) uses a [Gaussian process](https://arxiv.org/abs/0912.3995)
to predict how a new IV combination might do. Adding uncertainty to the
predicted score makes an untried part of the field attractive. We can
replay that choice because we recorded every combination in P106. Only
the practice rolls enter the acquisition step. The held-out rolls are
against the same trainer, so the result cannot establish transfer to new
opponents.

[P114](p114.md) builds a menu of legal edits first. The model estimates
the usefulness of each option from species, item and move indicators in
each slot. [Gumbel-Softmax](https://arxiv.org/abs/1611.01144) makes a
weighted choice smooth enough to differentiate. With fixed noise, let
y be the soft choice probabilities, u the predicted utilities and T the
temperature. For option i the gradient of the weighted utility with
respect to its logit is yᵢ(uᵢ − y·u)/T. We check it by finite differences.
A battle still uses a single concrete team. There is no gradient through
Pokémon Showdown.

The maximum of y·u over all probability vectors occurs at an option
of maximum predicted utility. Every weighted average is bounded by
the largest term. A gradient cannot improve that upper bound. Its possible
benefit is to spread trials over alternatives when predictions are wrong.
That argument motivates the direct-ranking control in [P117](p117.md).
The follow-up uses fresh trainers but the same edit pools as P114.

### Improve the player or keep a choice of teams?

In [genetic programming](https://digitalcommons.morris.umn.edu/cs_facpubs/1/)
the changing thing is a program. [P115](p115.md) splices and edits bounded
lists of condition/action pairs. The empty list plays the original
policy. To find out how often a new rule mattered, compare the first
differing action before the two game states diverge. Later differences
can simply follow from the first one.

[MAP-Elites](https://arxiv.org/abs/1504.04909) keeps a strong representative
for each kind of solution. In [P116](p116.md) the bins depend on whether
a trio carries recovery and boosting moves. Their presence cannot tell
us how often a player uses them. For each run the four-category score is
the fraction of bins filled times mean held-out streak among filled bins.
That product may rise even as the quality of the represented teams falls.
If the player needs one roster, evaluate the practice-selected finalist
separately. Choosing the best test result afterward would favor methods
with more entries.

## Should the next edit borrow evidence from other teams?

Suppose a higher Speed IV won a battle that the slower version lost.
That is evidence for a Speed edit in that matchup. A different opponent
might outspeed even the faster version. Sharing evidence helps only if
the first matchup tells us something useful about the second.

[Meta-Thompson sampling](https://proceedings.mlr.press/v139/kveton21a.html)
learns a prior across tasks. [Hierarchical Bayesian bandits](https://proceedings.mlr.press/v151/hong22c.html)
model task similarities. [P118](p118.md) tests a simpler idea. Give each
stat the same starting evidence across new teams. Then add each new
comparison to that team's own counts. Sample the chance of helping and
the chance of hurting together, so that a stat can be uncertain even
when its estimated average effect is small.

The important distinction is between changing the chosen edit and
changing the battle. We record both. For the next test, a better unit
of sharing might be whether an edit changes which Pokémon moves first,
using only information the player could observe. A new test would need
fresh trainers and an equal allowance for collecting the shared history.
