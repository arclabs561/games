# What do papers say about evolving programs with a language model?

Read on 25 December 2026, after [P121](../results/p121.md). The first column says how much
was read. The question was which parts matter: how a program is represented, how
parents mix, how changes are made, and how variety is kept.

| Paper | Read | What it found |
|---|---|---|
| [AlphaEvolve](https://arxiv.org/abs/2506.13131) | method, ablations | The model writes edits to a parent after seeing other good programs. A database inspired by MAP-Elites and islands keeps variety. Repeatedly editing the first program did worse than evolving. The ablations do not test the islands or mixing parents alone. |
| [ShinkaEvolve](https://arxiv.org/abs/2509.19349) | method, ablations | On circle packing, choosing parents by score and by how few children they have beat always using the best one, which rose fast and then stalled. Rejecting near-copies helped a lot. |
| [CodeEvolve](https://arxiv.org/abs/2510.14150) | method, ablation text | Showing two or three other programs while editing helped. This is its form of mating. |
| [Simple baselines](https://arxiv.org/abs/2602.16805) | method, first results, discussion | With equal budgets, plain repeated sampling matched or beat evolution in many tasks. What could be changed, and what the prompt knew, mattered more than the search method. |
| [Mutation without variation](https://arxiv.org/abs/2606.05408) | abstract, discussion | Without selection, a model's edits kept returning to the same few program shapes. Classic random mutation did not. One small language was tested. |
| [Dictionaries, not Darwin](https://arxiv.org/abs/2607.04108) | introduction, limits | In equation discovery, asking a model to combine two parents did worse than starting afresh. Collecting parts from many proposals and choosing the best *set* did far better. The authors do not claim this for free-form programs, where mixing helped on some hard cases. |
| [GRAFT](https://arxiv.org/abs/2611.23509) | abstract, ablation, limits | Showing the parents' successes and failures while mixing them helped by 35 points on one task and 1 on another. |
| [Hill Sampling](https://arxiv.org/abs/2609.25510) | abstract, introduction | Always editing the best program so far was enough on three mathematics problems. This disagrees with ShinkaEvolve. |
| [Code-Space Response Oracles](https://arxiv.org/abs/2603.10098) | abstract, results, limits | In two small games, a model wrote programs against a growing pool of opponents. Refining them improved on one attempt. |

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

## A better design

1. **Genes** are named rules that can be turned on or off, and their numbers. A program is a set
   of both.
2. **The model writes new rules.** It is good at ideas. It does not choose the set or the numbers.
3. **Ordinary evolution mixes and tunes.** Children take each rule and its numbers from one parent
   or the other, then a few numbers move at random. A battle costs about 0.01 seconds, so this can
   try thousands of children.
4. **Variety is kept by behavior**, such as how often a player switches or boosts, and not by
   how its code looks.
5. **Opponents change.** The pool includes past winners and the
   network from P123, with one opponent held back for the test.
6. **Baselines** get the same battles: random sets of rules, and one-shot programs.

The first test should be the cheapest: tune only the final program's numbers. If that gains
nothing on new teams and a held-back opponent, the rest is unlikely to pay for itself.
