"use strict";
// Loaded only for replays. Observe the usual player and leave its choice intact.
const player = require("./emerald_player");
const choose = player.choose;
const observed = new WeakSet();
player.choose = function (side) {
  if (observed.has(side)) return choose(side);
  observed.add(side);
  const { battle } = side;
  const me = side.active[0], foe = side.foe.active[0];
  if (battle.turn !== 1 || foe.lastMove || foe.species.name !== "Alakazam" ||
      battle.field.weather || foe.species.types.join() !== "Psychic")
    throw Error("Unexpected opening");
  // This particular fallback has a single special type and no weather.
  const threat = {type: "Psychic", category: "Special", basePower: 80, accuracy: 100};
  const moves = side.activeRequest.active[0].moves.map((slot, i) => {
    const move = battle.dex.moves.get(slot.id);
    if (move.category === "Status" || slot.disabled || !slot.pp) throw Error("Unexpected move");
    return {name: move.name, slot: i + 1, estimate: player.damage(battle, me, foe, move)};
  });
  const risk = player.damage(battle, foe, me, threat, false);
  const attack = player.estimate(foe, "spa");
  const defense = me.getStat("spd");
  const choice = choose(side);
  console.error(JSON.stringify({lead: me.species.name, hp: me.hp, attack, defense, level: me.level, risk, threat, moves, choice}));
  return choice;
};

// Record the draws used after the trainer decided against switching.
// Recompute scores using those same draws without advancing the battle RNG.
const trainer = require("./p20_ai");
const switches = require("./p20_switch");
const chooseTrainer = trainer.choose;
const chooseSwitch = switches.chooseSwitch;
const capture = new WeakMap();
switches.chooseSwitch = function (side, rng) {
  const result = chooseSwitch(side, rng);
  if (capture.has(side)) capture.get(side).length = 0;
  return result;
};
trainer.choose = function (side, rng, id) {
  if (side.battle.turn !== 1 || !side.activeRequest?.active) return chooseTrainer(side, rng, id);
  const draws = [];
  capture.set(side, draws);
  const choice = chooseTrainer(side, () => {
    const value = rng();
    draws.push(value);
    return value;
  }, id);
  capture.delete(side);
  const tieDraw = draws.pop();
  const rows = trainer.scores(side, () => draws.shift());
  const best = Math.max(...rows.map(r => r.score));
  const tied = rows.filter(r => r.score === best);
  if (draws.length || choice !== "move " + tied[Math.floor(tieDraw * tied.length)].slot)
    throw Error("Trainer choice mismatch");
  console.error(JSON.stringify({rows, choice, tieDraw}));
  return choice;
};
