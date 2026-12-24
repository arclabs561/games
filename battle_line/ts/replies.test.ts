import { test } from "node:test";
import assert from "node:assert/strict";
import { Environment } from "./env.ts";
import { builtin } from "./match.ts";
import { decide } from "./players/planner.ts";
import { exposure, choose } from "./players/sentinel.ts";
import type { ReplyPosition } from "./types.ts";

test("a tie helps the side that can finish first", () => {
  const unfinished: ReplyPosition = {
    size: 3,
    fog: false,
    ours: ["R7", "R8"],
    theirs: ["B8", "B9"],
    finishes: [[1, 4, 24, 0, 0]],
    ceiling: [4, 27],
    last: [
      [4, 27, 0.2],
      [4, 24, 0.4],
      [2, 21, 0.9],
    ],
  };
  assert.equal(exposure(unfinished, 0, 0, false), 0.4);
  assert.equal(
    exposure(
      { ...unfinished, ours: ["R7", "R8", "R9"], finishes: [[0, 4, 24, 0, 0]] },
      0,
      0,
      false,
    ),
    0.2,
  );
  assert.equal(exposure(unfinished, 1, 0, false), 0.5);
});

test("standard delegates to planner and exposes no delayed-claim forecast", async () => {
  const env = new Environment();
  try {
    const s = await env.reset({ seed: 19 });
    assert(!s.done);
    const d = env.decision(s);
    assert.throws(() => d.replies(), /advanced/);
    assert.equal(await choose(d), await decide(d));
  } finally {
    env.close();
  }
});

test("flag 6 can be saved by Fog, Mud or Traitor on BL2 deal 18206", async () => {
  const env = new Environment();
  const players = [decide, builtin("tactical")(1)] as const;
  try {
    let s = await env.reset({ seed: 18206, advanced: true });
    while (!s.done && (s.view.turn < 37 || s.view.phase === "claim")) {
      const d = env.decision(s);
      s = await env.step(await players[d.view.player](d));
    }
    assert(!s.done);
    const d = env.decision(s);
    const action = await decide(d);
    assert.equal(d.moves[action]!.card, "B7");
    const answers = await d.replies();
    assert(Object.isFrozen(answers.options[action]?.risks));
    const o = answers.options[action]!;
    assert.equal(o.win, false);
    assert(o.threat);
    assert.deepEqual(o.stoppers, ["Fog", "Mud", "Traitor"]);
    assert.equal(o.stop, 0.6);
    assert.equal(o.risks[0]!.flag, 6);
    s = await env.step(action);
    assert.throws(() => d.replies(), /Stale/);
    while (!s.done && s.view.phase !== "play") {
      const obs = env.decision(s);
      s = await env.step(await players[obs.view.player](obs));
    }
    assert(!s.done);
    const reply = await players[1](env.decision(s));
    assert.equal(s.moves[reply]!.card, "Fog");
    assert.equal(s.moves[reply]!.target, 6);
    s = await env.step(reply);
    while (!s.done && s.view.turn === 38) {
      s = await env.step(await players[1](env.decision(s)));
    }
    assert(!s.done && s.view.phase === "claim");
    assert(!s.moves.some((m) => m.card === "claim" && m.target === 6));
  } finally {
    env.close();
  }
});
