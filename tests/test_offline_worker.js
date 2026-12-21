"use strict";
const assert = require("node:assert/strict");
const { Side } = require(process.argv[2]);
const { replacement } = require("../pokemon/offline_worker");
const original = Side.prototype.emitRequest;
const fast = replacement(original);
// Shapes from sim/battle.ts getRequests and sim/pokemon.ts getMoveRequestData.
const side = { id: "p1", pokemon: [] };
const requests = [
  { wait: true, side },
  { forceSwitch: [true], side },
  { teamPreview: true, maxChosenTeamSize: 3, side },
  { active: [{ moves: [{ move: "Surf", id: "surf", pp: 15, maxpp: 15, target: "allAdjacent", disabled: false }], trapped: false }], side },
];
for (const request of requests) {
  for (const updated of [false, true]) {
    for (const omit of [false, true]) {
      const a = { id: "p1", activeRequest: structuredClone(request), battle: { send: () => {
    } } };
      const b = { id: "p1", activeRequest: structuredClone(request), battle: { send: () => {
    } } };
      const update = omit ? undefined : structuredClone(request);
      original.call(a, structuredClone(update), updated);
      fast.call(b, structuredClone(update), updated);
      assert.deepEqual(b.activeRequest, a.activeRequest);
    }
  }
}
// Transport callbacks retain byte-for-byte messages and mutation order.
for (const request of requests) {
  const outputs = [[], []];
  const states = outputs.map((log) => ({
    id: "p1", activeRequest: { wait: true },
    battle: { send: (...args) => log.push(args) },
  }));
  original.call(states[0], structuredClone(request), true);
  fast.call(states[1], structuredClone(request), true);
  assert.deepEqual(outputs[0], outputs[1]);
  assert.deepEqual(states[0].activeRequest, states[1].activeRequest);
}
assert.throws(() => replacement(function changed() {}), /Unexpected/);
assert.equal(Side.prototype.emitRequest, original);
console.log("Pinned emitter, request states and callback equivalence pass.");
let serializations = 0;
const request = { wait: true, toJSON() { serializations++; return { wait: true }; } };
const silent = { id: "p1", activeRequest: request, battle: { send: () => {
    } } };
original.call(silent);
assert.equal(serializations, 1);
fast.call(silent);
assert.equal(serializations, 1);
assert.equal(silent.activeRequest, request);
