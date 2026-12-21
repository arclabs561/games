// Check the archived decision trace. No battle advances past the opening position.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const sim = path.resolve(process.argv[2]);
const { Battle } = require(sim);
const d = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
assert.equal(
  execFileSync("git", ["rev-parse", "HEAD"], {
    cwd: sim,
    encoding: "utf8",
  }).trim(),
  d.showdown,
);
const scored = new Map();
const slots = new Set();
const details = d.details;
function pick(trio, foes) {
  const rank = (n) =>
    foes.reduce(
      (s, foe) => s + Math.max(...details[n].moves.map((m) => m.scores[foe])),
      0,
    );
  return [...trio].sort((a, b) => rank(b) - rank(a)).slice(0, 2);
}
// Use the engine's Gen III formula with ordinary noncritical damage and both roll endpoints.
function ranges(a, b) {
  const key = a + "/" + b;
  if (!scored.has(key)) {
    const player = (name) => ({ name, team: [structuredClone(d.sets[name])] });
    const battle = new Battle({
      formatid: "gen3customgame",
      seed: [1, 2, 3, 4],
      p1: player(a),
      p2: player(b),
    });
    const [attacker, defender] = battle.sides.map((s) => s.active[0]);
    const options = details[a].moves.map((m) => {
      const move = battle.dex.getActiveMove(m.name);
      if (move.category === "Status")
        return { name: m.name, min: 0, max: 0, status: true };
      move.willCrit = false;
      battle.randomizer = (x) => x;
      const max = battle.actions.getDamage(attacker, defender, move, true) || 0;
      return {
        name: m.name,
        min: Math.max(+!!max, Math.floor(max * 0.85)),
        max,
        accuracy: move.accuracy === true ? 100 : move.accuracy,
        priority: move.priority,
      };
    });
    battle.destroy();
    scored.set(key, options);
  }
  return scored.get(key);
}
const counts = {
  battles: 0,
  ties: 0,
  requests: 0,
  switches: 0,
  off_policy: 0,
  immune: 0,
  opening: 0,
  dominated: 0,
  choices: {},
  examples: {},
};
const jobs = [
  ...d.candidates,
  ...d.candidates.filter((r) => Object.hasOwn(d.test, r.id)),
];
assert.equal(jobs.length, d.records.length);
for (const [i, batch] of d.records.entries()) {
  const fresh = i >= d.candidates.length;
  const foes = fresh ? d.held : d.train;
  const row = jobs[i];
  assert.equal(batch.length, 2 * foes.length);
  for (const [j, b] of batch.entries()) {
    counts.battles++;
    counts.ties += Number(!b.winner);
    const half = Math.floor(j / foes.length),
      index = j % foes.length;
    const own = row.team.slice(3 * half, 3 * half + 3);
    const foe = foes[index];
    assert.deepEqual(b.pairs, [pick(own, foe), pick(foe, own)]);
    const ordered = index % 2 ? [...b.pairs].reverse() : b.pairs;
    const active = [0, 0];
    for (const [step, actions] of b.actions.entries()) {
      if (actions.includes("switch 2")) {
        for (const [side, action] of actions.entries()) {
          if (!action) continue;
          assert.equal(action, "switch 2");
          assert.equal(active[side], 0);
          active[side] = 1;
          counts.switches++;
        }
        continue;
      }
      for (const [side, action] of actions.entries()) {
        const a = ordered[side][active[side]],
          target = ordered[1 - side][active[1 - side]];
        const moves = details[a].moves;
        assert.match(action, /^move [1-4]$/);
        const slot = Number(action.slice(-1)) - 1;
        const scores = moves.map((m) => m.scores[target]);
        const best = scores.indexOf(Math.max(...scores));
        counts.requests++;
        counts.off_policy += Number(slot !== best);
        counts.immune += Number(moves[slot].bp > 0 && scores[slot] === 0);
        const name = a + " / " + moves[slot].name;
        counts.choices[name] = (counts.choices[name] || 0) + 1;
        slots.add(a + "/" + slot);
        if (step !== 0) continue;
        counts.opening++;
        const options = ranges(a, target);
        const selected = options[slot];
        const better = options
          .filter(
            (m) =>
              !m.status &&
              m.min > selected.max &&
              m.priority >= selected.priority &&
              m.accuracy >= selected.accuracy,
          )
          .sort((a, b) => b.min - a.min)[0];
        if (better) {
          counts.dominated++;
          const key = a + " vs " + target;
          counts.examples[key] ??= {
            selected,
            better,
            first: [row.id, fresh ? "fresh" : "selection", half, index, side],
            count: 0,
          };
          counts.examples[key].count++;
        }
      }
    }
  }
}
counts.used_slots = slots.size;
counts.unique_openings = scored.size;
console.log(JSON.stringify(counts, null, 2));
