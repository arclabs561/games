# Can they stop the win?

On turn 37 of advanced deal 18206, P0 owns flags 4 and 5. At flag 6,
P0 has blue 6 and blue 1 against purple 6 and yellow 8. Playing blue 7
makes a Battalion Order. No single Troop could complete a better formation
across the flag. P0 must still wait a turn to claim it.

Run these from the game directory after `npm ci`.

```sh
npm run inspect -- planner tactical --advanced --seed 18206 --turn 37
node ts/inspect.ts planner tactical --advanced --seed 18206 --turn 37 --json
```

Three cards can stop this win. Mud adds a slot. Traitor steals a Troop.
Fog compares totals, and both sides already show 14. Any third opposing
Troop would put P1 ahead under Fog.

Five Tactics are unaccounted for. Four are in the pile, one in P1's
hand. If all five assignments are equally likely, the chance of holding
an answer is **3/5**. Both planner and Sentinel still choose blue 7.
P1 plays Fog. The [replay test](../ts/replies.test.ts) checks the
prediction before the reveal and verifies that the claim disappears.

## What the estimate means

The [counter evaluator](../counters.py) reconstructs a position from the
acting player's observation. It removes the player's own cards, public
cards and known pile tops from consideration. Scout can reveal cards
in the opposing hand. An answer known to be there has probability one.
Otherwise, among N unknown cards of one type, K answer the threat and
the opponent holds H unknown cards of that type. The chance of at least
one answer under uniform sampling is

$$1-\frac{\binom{N-K}{H}}{\binom{N}{H}}.$$

The numerator counts hands that miss every answer. Multiple uses of
one card count once. The model assumes the opponent takes available
claims first. It tests Tactics plays against the resulting board,
including the play limit and any Leader already used. Ordinary Troops
can only narrow the possibilities covered by an existing public proof.

For each pending flag, `risks` lists the cards that could break that
claim. For a potential victory, `stoppers` lists only cards with a legal
play that prevents **every** winning set of claims. One Mud can break
either of two independent wins without stopping both. The inspector's
`stopWin` column measures access to a stopper. It does not predict
whether an opponent will choose the right move or win the deal.

With one opposing slot open, the evaluator also groups the Troops by
the rank they would complete. A tie helps the side that finished first.
Sentinel compares this distribution to what it could build from hand.
The comparison is local to each flag. Its midpoint penalty when no
finish exists is a heuristic. The model ignores signals from earlier
choices such as holding a card through several opportunities to use it.

## Try it in a plugin

```ts
import type { Plugin } from "../types.ts";

const player: Plugin = () => async (d) => {
  if (d.view.advanced && d.view.phase === "play") {
    const { options } = await d.replies();
    const i = options.findIndex(o => o.threat && o.stop === 0);
    if (i >= 0) return i;
  }
  return d.recommend("tactical");
};
export default player;
```

The [Sentinel plugin](../ts/players/sentinel.ts) combines those estimates
with the planner's allocation, a preference for preserving disruptive
cards early and a different draw policy. In standard play it delegates
to planner. The JSON inspector exposes the acting hand. Keep that
output private during a game.

## Advanced benchmark

[Protocol](../../experiments/plans/BL3.md) · [Paired outcomes](../results/replies.json) · [Runner](../replies_benchmark.py)

| Opponent | Sentinel first | Sentinel second | Total wins |
| --- | ---: | ---: | ---: |
| Planner | 30/64 | 37/64 | 67/128 |
| Tactical | 16/32 | 17/32 | 33/64 |

Sentinel scored 52.3% against planner. It swept 15 deals, split 37 and
lost both seats on 12. The estimated advantage was +2.3 percentage points.
The 95% paired bootstrap interval ran from −5.5 to +10.2 points.
The two-sided sign-flip test gave p ≈ 0.70. Both procedures used 10,000
repetitions and kept both seats together. The design targeted large
differences of about 17.5 points.

The smaller tactical comparison was descriptive. All 192 games finished.
These results leave open a small gain or a loss. Tactical remains the
advanced default under the decision rule in the protocol. No single
change, including the draw policy, was tested in isolation.
