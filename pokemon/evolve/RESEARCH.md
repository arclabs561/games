# What do papers say about evolving programs with a language model?

Read on 25 December 2026, after [P121](../results/p121.md). The first column says how much
was read. The question was which parts matter: how a program is represented, how
parents mix, how changes are made, and how variety is kept.

| Paper | Read | What it found |
|---|---|---|
| [AlphaEvolve](https://arxiv.org/abs/2506.13131) | method, ablations | The model writes edits to a parent after seeing other good programs. A database inspired by MAP-Elites and islands keeps variety. Repeatedly editing the first program did worse than evolving. The ablations do not test the islands or mixing parents alone. |
| [ShinkaEvolve](https://arxiv.org/abs/2509.19349) | method, ablations | On circle packing, choosing parents by score and by how few children they have beat always using the best one, which rose fast and then stalled. Rejecting near-copies helped a lot. |
| [CodeEvolve](https://arxiv.org/abs/2510.14150) | method, ablation text | Showing two or three other programs while editing helped, its form of mating. Showing ancestors as well did best. |
| [Simple baselines](https://arxiv.org/abs/2602.16805) | method, first results, discussion | With equal budgets, asking afresh matched or beat ShinkaEvolve on 4 of 9 problems, and showing random earlier programs did on 6 of 9. What could be changed, and what the prompt knew, mattered more than the search method. |
| [Mutation without variation](https://arxiv.org/abs/2606.05408) | abstract, discussion | Without selection, a model's edits kept returning to the same few program shapes. Classic random mutation did not. The effect depended strongly on the model and prompt. One small language was tested. |
| [Dictionaries, not Darwin](https://arxiv.org/abs/2607.04108) | introduction, limits | In equation discovery, asking a model to combine two parents did worse than starting afresh. Collecting parts from many proposals and choosing the best *set* did far better. The authors do not claim this for free-form programs, where mixing helped on some hard cases. |
| [GRAFT](https://arxiv.org/abs/2611.23509) | abstract, ablation, limits | Showing the parents' successes and failures while mixing them helped by 35 points on one task and 1 on another. |
| [GEPA](https://arxiv.org/abs/2507.19457) | abstract, method outline | A model reads saved traces, explains what went wrong and proposes one change. A candidate that is best on some task, and not beaten everywhere by another, stays a possible parent. With one small model it beat reinforcement learning by 6% on average, with up to 35 times fewer trials, but lost on one task. |
| [Hill Sampling](https://arxiv.org/abs/2609.25510) | abstract, introduction | Always editing the best program so far won on two mathematics problems. On the third it showed no clear gain and stayed below AlphaEvolve. This partly disagrees with ShinkaEvolve. |
| [Code-Space Response Oracles](https://arxiv.org/abs/2603.10098) | abstract, results, limits | In two small games, a model wrote programs against a growing pool of opponents. Refining them improved on one attempt. |
| [AgonEvolve](https://arxiv.org/abs/2606.10389) | method, ablation | The closest to our setting: programs evolve against a pool that takes in winners. Without new opponents, win rate on unseen ones was 26%, not 53%, over three runs each. New opponents without deep retests did no better than a fixed pool. |
| [Digital Red Queen](https://arxiv.org/abs/2601.03335) | method, experiments | Facing the last ten winners, not only the last one, cut rock-paper-scissors cycles by 77%. |

The papers disagree about archives and mating. They agree more on two things: what the
search is allowed to change matters, and comparisons need a plain baseline.

## What P121 got wrong

- **Genes.** The whole program was one gene. Rules could only be mixed when a model
  rewrote the file, and good rules could not be tested in other combinations.
- **Mutation.** A model made every change. The final program holds about 90 decimal numbers
  that a model chose and no search ever tuned.
- **Mating.** Writers saw notes on earlier ideas but only one parent's code. The largest gain,
  4.6 points in round two, came from a program that merged three ideas.
- **Variety.** Two parents a round and no check for near-copies. In round four, nine of twenty
  children moved no win rate by more than a point.
- **Opponents.** They never changed, and were also used in the test.

## A better design: use each for what it does well

The whole program stays open. No list of parameters is fixed in advance.

| | Language model | Ordinary evolution |
|---|---|---|
| Good at | new rules, new structure, game knowledge, merging code that must fit together | picking numbers, picking sets of rules, thousands of cheap trials, admitting noise |
| Poor at | choosing numbers, judging its own ideas, staying varied | inventing a rule, making code that runs |

1. **The model changes anything.** It may add, delete or rewrite rules, or replace the whole way of
   deciding, as the short duel in P121's last round did.
2. **Genes come from the program, not the other way round.** Each new program's numbers are found again by
   reading its code. Rules it marks as separate can also be switched off. A new rule brings its own
   genes.
3. **A new idea is tuned before it is judged.** P121 rejected ideas with the first
   numbers the model guessed. A good rule with a bad number looked like a bad rule.
4. **Evolution mixes** rules and numbers between relatives. When two programs differ too much to mix
   that way, the model merges them with both in view.
5. **Evolution reports back**: which rules never fire, which are worth points, which numbers ran to
   an extreme, and which opponents still win. The model writes its next ideas from that.
6. **Nothing is thrown away.** Every program keeps its parents, the reason for each change, its score in
   every matchup, and battles that can be replayed from their seeds. The model reads this history
   to choose a direction, much as a gradient would, but with a reason attached. It is only
   a guess, so battles still decide. P121 kept averages, not matchups, and showed the
   model 14 mistakes from one parent. Those added nothing we could measure. A comparison of parent and child
   on the same battles, showing where play first differed and who then won, may teach more.
7. **Variety is kept by behavior**, such as how often a player switches or boosts, and not by
   how its code looks. A program that is best in some matchups stays a parent even if its average is
   lower. Near-copies are rejected before they use battles.
8. **Opponents change**, and leaders are retested on new battles before they count. The pool includes past winners and the network from P123, with one
   opponent held back for the test.
9. **Baselines** get the same battles: one-shot programs, the model alone, and tuning alone.

[P125](../../experiments/plans/P125.md) tests tuning alone. It shows how much the numbers
matter, which decides how much of each budget step 3 deserves.
