import test from "node:test";
import assert from "node:assert/strict";
import { allocate, decide, type Bid } from "./players/planner.ts";
import { Environment } from "./env.ts";

// Five hand cards. The first two are leaders, the third is Cavalry.
const bits = (n: number) => n.toString(2).split("1").length - 1;
const bid = (mask: number, gain: number): Bid => ({
  mask,
  gain,
  tactics: bits(mask & 7),
  leaders: bits(mask & 3),
});

test("scarce cards can make the runner-up at one flag best for the whole line", () => {
  const options = [[bid(8, 10), bid(16, 9)], [bid(8, 8)]];
  assert.equal(allocate(options, 0, 0, false), 17);
  assert.equal(allocate(options, 16, 0, false), 10);
  assert.equal(allocate(options, 8, 0, false), 9);
});

test("compare dynamic programming with explicit triples and independent budgets", () => {
  const skip = bid(0, 0);
  const a = [skip, bid(1, 7), bid(6, 8), bid(16, 6), bid(8, 2)];
  const b = [skip, bid(2, 9), bid(5, 7), bid(12, 10), bid(24, 9)];
  const c = [skip, bid(4, 4), bid(10, 9), bid(3, 18), bid(17, 10)];
  for (let spent = 0; spent < 32; spent++) {
    for (const allowance of [0, 1, 2])
      for (const leader of [true, false]) {
        let oracle = 0;
        for (const x of a)
          for (const y of b)
            for (const z of c) {
              const union = x.mask | y.mask | z.mask;
              if (
                union & spent ||
                bits(union) !== bits(x.mask) + bits(y.mask) + bits(z.mask)
              )
                continue;
              if (
                bits(union & 7) > allowance ||
                bits(union & 3) + Number(leader) > 1
              )
                continue;
              oracle = Math.max(oracle, x.gain + y.gain + z.gain);
            }
        assert.equal(allocate([a, b, c], spent, allowance, leader), oracle);
      }
  }
});

test("planner finds all five held greedy mistakes from live decisions", async () => {
  const env = new Environment();
  try {
    for (const [seed, turn] of [
      [2, 27],
      [10, 19],
      [19, 51],
      [58, 45],
      [90, 26],
    ] as const) {
      let state = await env.reset({ seed });
      while (!state.done && state.view.turn < turn)
        state = await env.step(await env.decision(state).recommend("greedy"));
      assert(!state.done);
      const d = env.decision(state);
      const plans = await d.plans();
      assert(Object.isFrozen(plans.table));
      const chosen = await decide(d);
      assert((await d.preview())[chosen]?.win);
      assert(plans.options[chosen]!.win);
      state = await env.step(chosen);
      assert.throws(() => d.plans(), /Stale/);
      while (!state.done && state.view.phase === "claim")
        state = await env.step(0);
      assert(state.done && state.winner === d.view.player);
    }
  } finally {
    env.close();
  }
});
