# Which teammates should breed?

Suppose two teams win 12 of the same 15 games. If they lose to the same
three opponents, they are close neighbors. If their losses never overlap,
one might supply the other with a missing counter. Similarity and coverage
therefore ask different questions even when fitness is identical.

## Three levels of inheritance

1. A Pokémon passes on a complete build. Its specimen, held item, moves
   and EV goals travel together. Reject a duplicate species or nonempty item.
2. The ordered team carries its player and two search traits. One chooses
   a mate. The other controls how often an ordinary mating child gets another
   mutation. The player is a script, not the mating preference. A child starts
   at age zero without inherited battle wins.
3. A rolling archive holds the top four survivors from the last 12 generations.
   A retired team can still contribute a single complete build. This is a
   software adaptation of horizontal transfer. It uses no biological samples.

The first parent is selected either uniformly or by lexicase. Shuffle the
previous 15 common opponents and filter to winners on each case when possible.
A strong specialist can survive this filter. The mate rules use a random
donor, a near or far neighbor by disagreements on those 15 games, a donor
covering the parent's losses, or the highest Ridge prediction for the actual
substitution. A donor team can win for reasons unrelated to the donated member.

Four pairs per generation test that last concern. Hold the first parent,
player and slot fixed and compare its preferred substitution with a random
other eligible substitution. The first 15 opponents are shared. Compare both
children before elimination. The random preference is a negative control.
The sample is conditional on novel legal children, and siblings share ancestry.
The first generation has no previous behavioral profile. Exclude it from the
paired summaries.

The [P10 protocol](../../experiments/plans/P10.md) reserves room for immigrants
and transfers. Mutation, mating and transfer proposal rates adapt to observed
survival. Up to four of the oldest nonchampions retire after eight rounds of
survival. Performance is tested against the same race with the simpler
mutation and screening strategy. This evaluates a package. An improvement
would not establish that any individual operator caused it.

## Research behind the choices

- [Guntly and Tauritz, 2011](https://doi.org/10.1145/2001576.2001721)
  study individual and population mating preferences. P10 inherits a discrete
  rule instead of reproducing their learner.
- [De, Pal and Ghosh, 1998](https://doi.org/10.1016/S0020-0255(97)10035-4)
  distinguish genetic and behavioral similarity. Our distance is on outcomes,
  not on species labels.
- [Ishibuchi, Akedo and Nojima](https://ci-labo-omu.github.io/assets/paper/pdf_file/multiobjective/EMO_2013_MOEA_D_Final.pdf)
  distinguish mating neighborhoods from replacement neighborhoods.
  P10 uses local mating and global survival.
- [La Cava, Helmuth, Spector and Moore](https://pmc.ncbi.nlm.nih.gov/articles/PMC9453780/)
  analyze lexicase selection. Each opponent supplies a binary case here.
- [Model-Based Genetic Algorithms for Algorithm Configuration](https://ijcai.org/proceedings/2015/109.md)
  uses surrogate guidance in crossover. We use predicted scores for screening
  and measured wins for survival.
- [Real and colleagues, 2019](https://ojs.aaai.org/index.php/AAAI/article/view/4405)
  test aging evolution. Our age rule protects the champion and limits turnover.
- [Kubota, Shimojima and Fukuda](https://doi.org/10.1109/ICEC.1996.542357)
  describe horizontal transfer in an evolutionary algorithm. Our archive
  transfers one complete set instead of replacing an arbitrary substring.

## Player comparison

[Foul Play](https://github.com/pmariglia/foul-play) documents all-generation
singles and [Metamon](https://github.com/UT-Austin-RPL/metamon/blob/main/metamon/rl/evaluate/README.md)
documents pretrained evaluations by generation and tier. Neither source
establishes compatibility with this exact local three-member protocol.
A fair comparison would hold the team, opponents, side and seeds fixed,
mask unrevealed sets and compare legal choices, win rates and wall time.
P10 keeps its own interpretable scripts and retests with the damage player.
No external checkpoint or online account is involved.
