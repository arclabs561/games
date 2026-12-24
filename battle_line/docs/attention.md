# How many missing cards do you have to remember?

On turn 42 of deal 51017 against tactical, you own flags 3, 5 and 6.
Revealing green 5 or green 4 would secure flag 1. Revealing red 1
would secure flag 4. Which two facts can you safely forget?

The first two. Flag 4 completes a run. Playing red 1 at flag 7 wins
immediately. Storing the first two useful cards in board order misses
that proof. Count the paths to victory before counting cards.

## A bound you can use at the table

Pick a completed flag you can't claim. Find **one** way the opponent
could beat it with publicly unseen Troops. Only cards in that example
can unlock this flag by being played elsewhere. Reveal any other card
and the same counterexample survives.

In fact the enabling cards are exactly the intersection of all beating
completions, restricted to your hand. If every beating completion needs
red 3, revealing it rules out all of them. A single counterexample
with one empty slot therefore gives you at most one card to test.
With two slots, at most two. This bound concerns one flag and a
single Troop reveal under standard rules. A single card can still
[unlock eight flags](questions.md).

## Does the shortcut survive actual play?

A link means “exposing this card proves that flag.” On each Troop
decision by [short](short.md), keep the first k links in flag order,
breaking ties by hand order. Include claims already available and
claims at the placement itself for free in every arm. The detector
misses if no winning placement survives. Its fallback might still
win by accident. The reference enumerates all immediate Troop wins.

| On short's turns | Greedy | Tactical |
| --- | ---: | ---: |
| Deals, played from both seats | 128 | 32 |
| Troop decisions | 4,733 | 1,317 |
| Decisions with an immediate win | 180 | 38 |
| Short itself misses | 48 | 14 |
| Detector misses with zero links | 13 | 10 |
| With one | 0 | 2 |
| With two | 0 | 1 |
| With all | 0 | 0 |

The [predeclared](../../experiments/plans/BL5.md) primary result was
0/180. The bootstrap collapses to zero because all sampled deals have
zero misses. This gives no useful upper bound. Only 100 deals supplied
opportunities. As a sensitivity check, with independent identically
distributed such deals, the one-sided 95% upper limit on the chance
of **any miss per qualifying deal** is 1 − 0.05^(1/100), about 3%.
That is a different denominator. The tactical check was 2/38 (5.3%,
95% deal bootstrap 0–13.5%). The opponents share the first 32 seeds.

**Finding one link was expensive.** Even stopping at the first on
each turn would require 21,288 of 21,755 remote tests against greedy.
Most turns have no link. We measured the length of the necessary
prefix during exhaustive enumeration. The experimental engine stores
all links to compare the budgets. The budgets restrict which facts
the decision can use, without limiting the engine's physical memory.

## A cheaper exact way to look

1. Pretend you get every flag where your side is full. Add at most
   one flag where you're one card short. If no such set wins, skip
   the proof search. One Troop can only fill one more side.
2. Otherwise take **one hand card at a time**. Mark the full flags
   that exposing it would prove. Check only placements that can
   supply any remaining win. Forget those marks before the next card.
3. Take the first win in legal order. Otherwise play short. On flags
   with identical friendly cards, size and Fog, the same card gets
   the same formation score. Evaluate that score once, keeping the
   busiest opposing flag, then the leftmost.

This [exploratory audit](../results/sweep.json) replayed the same
turns. The first winning action, including no win, agreed on all
6,050 decisions. It skipped 5,135 searches. Counts include checking
full friendly flags for existing claims, remote proofs and local
completions. The exhaustive comparison finds *every* win. The player
can stop at the first. Both filtering and stopping contribute.

| Opponent | All proof checks | Sweep | Original formation scores | Grouped |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 42,052 | 6,159 | 206,808 | 77,007 |
| Tactical | 19,048 | 5,158 | 55,626 | 20,913 |

Proof checks fell 81.5%. Formation scores compare two versions of
short evaluated on every original turn. These counts omit the cost of
grouping, scanning the board and checking possible winning sets. A
single proof can require considering many hypothetical formations.
No seconds or human memory slots follow from these counts.

## Do the extra wins matter?

| Policy | Wins vs greedy / 256 | Wins vs tactical / 64 |
| --- | ---: | ---: |
| Short | 144 | 26 |
| Check one link first | 145 | 26 |
| Check all links first | 145 | 26 |
| Check all, then avoid revealing when possible | 143 | 23 |

The full search gained 0.39 percentage points against greedy (paired
95% interval 0 to 1.17). Only one loss flipped. Against tactical,
no final outcome changed. Multiple missed chances can occur in a
game you win anyway. Delaying reveals when no immediate win exists
cost 4.69 points against tactical relative to short (−10.94 to +1.56).
That policy also changes formation choices. It cannot isolate the
value of secrecy.

**Deal versus seat.** Against greedy, short won from both seats on
38 deals, lost both on 22 and split 68. Each seat won 72 games.
This measures sensitivity to switching seats for these two policies.
Estimating a general luck fraction would require varying players and
draws separately.

**Can the stall be avoided?** In the [29-turn deal](questions.md),
take a Troop after Fog on turn 28. For each of seven opposing plays
followed by a Troop draw, keep drawing Troops and play them at Fog.
The second player wins flag 9 and the game. The [test](../../tests/test_battle_line_attention.py)
replays all seven. A different opposing draw or a forced stall against
an adversary remains a separate question.

## What should we measure in people?

Use three different experiments. Practice can make several related
cards one familiar pattern. The board can also serve as external
memory. Track time and errors together.

- **Learning the rule.** Randomly assign equally experienced players
  to instructions. Record time and examples to a fixed criterion.
  A day later ask them to explain the rule unaided and apply it to
  unseen deals. Grade both recall and execution.
- **Holding a fact and working it out.** In the missing-card pilot,
  cross 1, 2 or 4 colored pairs with the middle number given or
  inferred and the evidence visible or covered at the probe.
  Two randomized blocks cover all 12 combinations. A 1.2-second
  blank precedes a random color cue and three choices. Log study
  time, response time, errors and interrupted trials. Compare covered
  minus visible at each load, and inferred minus given. The first
  includes any extra preparation when you expect to lose the display.
  The second also changes the visual cue. Neither isolates a pure
  mental operation. Chance accuracy is one third.
- **Playing the game.** Randomize matched fresh positions across
  people and methods. Keep the real board visible. Compare correct
  wins found within a fixed time budget, false claims and time to
  a legal decision. Include positions without wins. Counterbalance
  order and test on unseen people and deals. For repeated measures,
  model errors and log times separately with player and position
  effects. Validate which operation counts predict actual performance.

For personal sessions, export JSON and run
`python -m battle_line.effort missing-card-*.json` on one person's
files. It reports differences of means including errors. The on-screen
summary uses medians and correct responses for reply time. With at
least ten independent sessions the script also gives exploratory
session bootstrap intervals. Practice trends can invalidate that
assumption. This pilot measures gap finding and recall only.

Optimize for the simplest rule within an acceptable loss in actual
play, subject to a time budget and a next-day recall target. Until
people try the rules, report the separate costs. Giving a remembered
card an arbitrary price in milliseconds would decide the answer in
advance.

Background on [chess expertise](https://pubmed.ncbi.nlm.nih.gov/9709441/),
[external memory](https://pubmed.ncbi.nlm.nih.gov/16802878/) and
[speed versus accuracy](https://pubmed.ncbi.nlm.nih.gov/24966810/).

## Reproduce

Run from the repository root after [setup](../README.md).

```sh
python -m battle_line.attention --commit "$(git rev-parse HEAD)"
python -m battle_line.sweep
python -m pytest -q tests/test_battle_line*.py
(cd battle_line && npm run play -- sweep tactical --seed 51017)
```

[Raw BL5 outcomes](../results/attention.json) store one row per seed
in increasing order. Each row has seat outcomes in the listed arm order
and counts. Intervals resample deals 10,000 times with seed 514.
The sweep uses standard claims and falls back to short in advanced play.
