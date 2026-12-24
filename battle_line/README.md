# Battle Line

You hold the blue 10. Can you claim the flag?

You have a red 7–8–9. Your opponent has a blue 8–9. No Tactics cards
are in play. Under the standard rules, what you play elsewhere matters.

- **Keep the blue 10 in hand.** You can't claim yet. Only face-up cards
  count as proof, so you can't rule out a blue 8–9–10.
- **Play the blue 10 at another flag.** Now you can claim before you draw.
  The only other blue Wedge is 7–8–9. That ties yours, and you finished
  first. Every other formation ranks below a Wedge.

Unplayed Tactics cards don't enter the proof.

[Full English rules (PDF)](https://content.cmpl.org/bg/BattleLine.pdf)
by Reiner Knizia, © 2007 GMT Games. See pages 2–3 for formations and
claims, and pages 3–4 for Tactics and the advanced rule. Clinton-Macomb
Public Library hosts the scan. Redistribution terms are unknown.

Can you [unlock eight flags with one card](docs/questions.md)?
How much does [one more instruction](docs/short.md) buy a player?
How many [missing cards](docs/attention.md) do you have to remember?
What is [one counterexample](docs/witness.md) worth?

## Run a TypeScript player

Use Node 24 and Python 3.12 or later. Run these from the repository root.
If needed, set `PYTHON` to the interpreter path.

```sh
cd battle_line
npm ci
npm run check
npm test
npm run play -- planner tactical --seed 2
npm run inspect -- greedy greedy --seed 2 --turn 27
npm run play -- sentinel planner --advanced --seed 7
npm run inspect -- planner tactical --advanced --seed 18206 --turn 37
```

The inspector replays a related position with orange cards.
Greedy plays the green 8 at flag 7. The planner spots
that playing the orange 1 elsewhere wins flag 2 and the game.
The inspector shows the board, the acting hand, the top three plays
and the original choice. Scores are relative to that turn.

In advanced play, the inspector also shows [which replies can stop a win](docs/replies.md).
Use `node ts/inspect.ts` with the same arguments and `--json` for all moves.

Either seat accepts a built-in name or a path to a trusted TypeScript
module. Plugins run as ordinary Node code with your local permissions.
The [XState match](ts/match.ts) runs each player once per decision.
The [environment](ts/env.ts) keeps a Python process alive for the deal.
Both languages use [one rules engine](game.py).

## Write a player

Save this as `ts/players/mine.ts`. The host calls the factory once per
seat per match. Keep private memory inside the factory.

```ts
import type { Plugin } from "../types.ts";

const mine: Plugin = (seat) => async (d) => {
  if (d.view.phase === "play") {
    const wins = (await d.preview()).findIndex((p) => p.win);
    if (wins >= 0) return wins;
  }
  return d.recommend("greedy");
};
export default mine;
```

Return an index into the current legal moves. A move can play a card,
claim a flag, end claims, draw, pass or return a card after Scout.
The [types](ts/types.ts) distinguish a Troop from a Tactics card and
a flag index from the missing target, −1. Flags run from 0 to 8.
The [pressure player](ts/players/pressure.ts) scores moves itself.
The [cautious player](ts/players/cautious.ts) switches policies midgame.

For manual stepping, import `Environment` from [ts/index.ts](ts/index.ts).
Call `reset(options)`, then `decision(state)` and `step(index)` until
`state.done`. Always call `close()` in a finally block. A decision expires
on the next step. A plugin receives only its frozen observation and four
methods. [Information and previews](docs/rules.md#what-a-player-knows)
explains what they reveal.

## Compare players

| Name | How it chooses |
| --- | --- |
| [planner](ts/players/planner.ts) | Allocates cards across flags. Each card can finish just one formation. |
| [sentinel](ts/players/sentinel.ts) | Checks which replies could overturn a delayed claim. |
| random | Samples legal plays and takes available claims. |
| greedy | Scores the target flag and favors a formation it can finish from hand. |
| tactical | Checks every flag for a win after each play. Weighs threats and the cost of using a card elsewhere. |
| probabilistic | Compares up to five tactical choices on the same sampled opposing hands. |
| search | Tries up to four moves with a greedy opponent and one more play of its own. |
| learned | Adds a linear estimate of position value trained on exploratory self-play. |

The TypeScript planner won **86 of 128** standard games against tactical
on 64 new deals. Advanced play was close at 15 wins in 32 games.
See [how it allocates the hand](docs/planner.md) and [the paired results](results/planner.json).

Sentinel won 67 of 128 advanced games against planner. The [paired interval](docs/replies.md#advanced-benchmark)
includes zero, so tactical remains the advanced default.

[Earlier protocol](../experiments/plans/BL1.md) · [Results by deal](results/benchmark.json) · [Analysis](docs/players.md)

Tactical won **94 of 128** games against greedy on 64 fresh deals,
playing both seats. The other comparisons used eight deals each.
Search lost ten of its sixteen games against tactical at the small
budget. The Python runner defaults to tactical against greedy.
The TypeScript runner defaults to planner against tactical in standard
play and tactical against greedy in advanced play.

For batches, run these from the repository root.

```sh
uv run python -m battle_line.sim --seed 2 --trace
uv run python -m battle_line.sim --first tactical --second greedy --games 100
uv run pytest tests/test_battle_line*.py
```

The trace includes private Scout returns. Keep it away from players.
Use `--no-tactics` to deal Troops alone. A stall and a turn limit are
separate outcomes. Neither awards a win.
