import test from "node:test";
import assert from "node:assert/strict";
import { Environment } from "./env.ts";
import { builtin, match } from "./match.ts";
import pressure from "./players/pressure.ts";
import cautious from "./players/cautious.ts";

test("observations are frozen, private, and expire", async () => {
  const env = new Environment();
  try {
    const state = await env.reset({ seed: 2 });
    assert(!state.done);
    const d = env.decision(state);
    assert.equal(d.view.hand.length, 7);
    assert(!("decks" in d.view || "hands" in d.view || "seed" in d.view));
    assert(Object.isFrozen(d.view.flags[0]?.sides[0]));
    assert.equal((await d.preview()).length, d.moves.length);
    await assert.rejects(env.step(-1), RangeError);
    await env.step(0);
    assert.throws(() => d.preview(), /Stale/);
    assert.deepEqual(await env.reset({ seed: 2 }), state);
  } finally {
    env.close();
  }
});

test("actual seed 2 winning move lies at another flag", async () => {
  const env = new Environment();
  try {
    let s = await env.reset({ seed: 2 });
    while (!s.done && s.view.turn < 27)
      s = await env.step(await env.decision(s).recommend("greedy"));
    assert(!s.done);
    const d = env.decision(s);
    const i = await pressure(0)(d);
    assert.equal(s.moves[i]?.card, "O1");
    assert((await d.preview())[i]?.win);
    s = await env.step(i);
    assert(!s.done);
    const final = await env.step(0);
    assert(final.done && final.winner === 0);
  } finally {
    env.close();
  }
});

test("match completes and rejects illegal plugins", async () => {
  const r = await match([pressure, cautious], {
    seed: 3,
    advanced: true,
    tactics: false,
  });
  assert.equal(r.reason, "win");
  const limit = await match([builtin("greedy"), builtin("random")], {
    limit: 1,
  });
  assert.equal(limit.reason, "limit");
  await assert.rejects(match([() => () => -1, pressure]), /Illegal move index/);
});

test("each built-in policy supplies a legal action", async () => {
  const env = new Environment();
  try {
    const s = await env.reset({ seed: 5 });
    assert(!s.done);
    const d = env.decision(s);
    for (const name of [
      "random",
      "greedy",
      "short",
      "sweep",
      "witness",
      "tactical",
      "probabilistic",
      "search",
      "learned",
    ] as const)
      assert(d.moves[await d.recommend(name)]);
  } finally {
    env.close();
  }
});
