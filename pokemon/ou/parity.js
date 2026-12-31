"use strict";
// Plays the engine's recorded battles again in Pokemon Showdown, with player.js in both seats told
// to make the recorded choices, and compares what it saw with what the engine saw. See parity.py.
//
//   node pokemon/ou/parity.js SHOWDOWN_DIR BATTLES.jsonl
const fs = require("node:fs"), path = require("node:path");
const {seat} = require("./player");

const [showdown, file] = process.argv.slice(2);
const {Battle} = require(path.join(path.resolve(showdown), "dist/sim"));
const out = {battles: 0, decisions: 0, same: 0, differ: {}, maskDiffers: 0, noCommand: 0, outcomes: 0, refused: 0, errors: []};

for (const text of fs.readFileSync(file, "utf8").split("\n").filter(Boolean)) {
  const record = JSON.parse(text), script = record.script.split("\n").filter(Boolean);
  const start = JSON.parse(script[0].slice("START ".length));
  const b = new Battle({formatid: start.formatid, seed: start.seed});
  b.setPlayer("p1", start.p1);
  b.setPlayer("p2", start.p2);
  const seats = [seat({seed: 1}), seat({seed: 2})], next = [0, 0];
  try {
    for (const command of script.slice(1)) {
      if (command.startsWith("FORCELOSE")) continue;
      const [, id] = /^CHOOSE (p[12]) /.exec(command), i = +id[1] - 1, side = b[id];
      const engine = record.seats[i][next[i]++];
      const reply = seats[i](side, {force: engine.action, show: true});
      out.decisions++;
      const ours = Buffer.from(reply.row, "base64"), theirs = Buffer.from(engine.row, "base64");
      if (ours.equals(theirs)) out.same++;
      else for (let k = 0; k < theirs.length; k += 4) if (!ours.subarray(k, k + 4).equals(theirs.subarray(k, k + 4))) {
        const field = out.differ[k / 4] ||= {count: 0, first: null};
        field.count++;
        field.first ||= {battle: out.battles, decision: next[i] - 1, seat: id, engine: theirs.readFloatLE(k), showdown: ours.readFloatLE(k)};
      }
      if (reply.mask.join() !== engine.mask.join()) out.maskDiffers++;
      if (reply.mask.join() !== reply.legal.join()) out.noCommand++;
      // Battle.choose plays the turn out once both sides have chosen.
      if (!b.choose(id, reply.choice)) {
        if (!/trapped/.test(side.choice.error)) throw Error(`${reply.choice}: ${side.choice.error}`);
        out.refused++;
      }
    }
    // The engine ends a battle at its turn limit by forfeit, which the script holds.
    if (!script.at(-1).startsWith("FORCELOSE") && (!b.ended || b.turn !== record.turn)) out.outcomes++;
  } catch (e) {
    out.errors.push(`battle ${out.battles}: ${e.message.slice(0, 400)}`);
  }
  out.battles++;
}
console.log(JSON.stringify(out));
