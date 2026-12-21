// Gen III heuristic. Opponent stats use an explicit neutral 16-IV/84-EV prior.
"use strict";
const previousSwitch = new WeakMap();
const stage = (n) => (n >= 0 ? (2 + n) / 2 : 2 / (2 - n));
function estimate(p, stat) {
  const core = Math.floor(
    ((2 * p.species.baseStats[stat] + 16 + 21) * p.level) / 100,
  );
  return stat === "hp"
    ? core + p.level + 10
    : (core + 5) * stage(p.boosts[stat] || 0);
}
function damage(battle, attacker, defender, move, ownAttacker = true) {
  const dex = battle.dex;
  if (
    move.category === "Status" ||
    !dex.getImmunity(move.type, defender.species) ||
    (move.type === "Ground" && defender.species.name === "Flygon")
  )
    return 0;
  const physical = move.category === "Physical";
  const atk = ownAttacker
    ? attacker.getStat(physical ? "atk" : "spa")
    : estimate(attacker, physical ? "atk" : "spa");
  const def = ownAttacker
    ? estimate(defender, physical ? "def" : "spd")
    : defender.getStat(physical ? "def" : "spd");
  let power = move.basePower;
  if (move.id === "eruption" || move.id === "waterspout")
    power *= attacker.hp / attacker.maxhp;
  let amount =
    ((((2 * attacker.level) / 5 + 2) * power * atk) / def / 50 + 2) * 0.925;
  if (attacker.species.types.includes(move.type)) amount *= 1.5;
  amount *= 2 ** dex.getEffectiveness(move.type, defender.species);
  if (
    physical &&
    attacker.status === "brn" &&
    (!ownAttacker || attacker.ability !== "guts")
  )
    amount *= 0.5;
  const weather = battle.field.weather;
  if (weather === "raindance")
    amount *= move.type === "Water" ? 1.5 : move.type === "Fire" ? 0.5 : 1;
  if (weather === "sunnyday")
    amount *= move.type === "Fire" ? 1.5 : move.type === "Water" ? 0.5 : 1;
  return amount * (move.accuracy === true ? 1 : move.accuracy / 100);
}
function suggest(side) {
  const req = side.activeRequest;
  if (!req || req.wait) return { choice: "", reason: "Waiting for opponent" };
  const me = side.active[0],
    foe = side.foe.active[0],
    battle = side.battle;
  // Only the last revealed attack enters the threat estimate.
  const seen = foe.lastMove ? [battle.dex.moves.get(foe.lastMove.id)] : [];
  const threats = seen.filter((m) => m.category !== "Status");
  if (!threats.length)
    for (const type of foe.species.types)
      threats.push({
        type,
        basePower: 80,
        category: [
          "Fire",
          "Water",
          "Grass",
          "Electric",
          "Ice",
          "Psychic",
          "Dragon",
          "Dark",
        ].includes(type)
          ? "Special"
          : "Physical",
        accuracy: 100,
      });
  const incoming = (p) =>
    Math.max(0, ...threats.map((m) => damage(battle, foe, p, m, false)));
  const bench = side.pokemon
    .map((p, i) => ({ p, i }))
    .filter(({ p }) => !p.isActive && !p.fainted);
  bench.sort((a, b) => b.p.hp - incoming(b.p) - (a.p.hp - incoming(a.p)));
  if (req.forceSwitch) {
    if (!bench.length) throw Error("No legal replacement");
    return {
      choice: `switch ${bench[0].i + 1}`,
      reason: "Replacement with greatest estimated HP after an incoming hit",
    };
  }
  const legal = req.active[0].moves
    .map((m, i) => ({
      m: battle.dex.moves.get(m.id),
      i,
      legal: !m.disabled && m.pp !== 0,
    }))
    .filter((x) => x.legal);
  if (!legal.length)
    return { choice: "default", reason: "Forced simulator action" };
  const foeHP =
    (estimate(foe, "hp") * Math.ceil((100 * foe.hp) / foe.maxhp)) / 100;
  const speed = estimate(foe, "spe") * (foe.status === "par" ? 0.25 : 1);
  const risk = incoming(me);
  const ranked = legal
    .map((x) => {
      let value = damage(battle, me, foe, x.m);
      if (x.m.id === "calmmind" && me.boosts.spa < 6 && risk * 3 < me.hp)
        value = 20;
      if (
        value >= foeHP &&
        (x.m.priority > 0 || (x.m.priority === 0 && me.getStat("spe") > speed))
      )
        value += 1000;
      return { ...x, value };
    })
    .sort((a, b) => b.value - a.value);
  if (
    !req.active[0].trapped &&
    risk >= me.hp &&
    ranked[0].value < 1000 &&
    bench.length &&
    previousSwitch.get(side) !== battle.turn - 1 &&
    incoming(bench[0].p) < bench[0].p.hp / 2
  ) {
    previousSwitch.set(side, battle.turn);
    return {
      choice: `switch ${bench[0].i + 1}`,
      reason:
        "Active Pokémon risks a KO, replacement is estimated to survive two hits",
    };
  }
  const best = ranked[0];
  return {
    choice: `move ${best.i + 1}`,
    reason:
      best.m.id === "calmmind"
        ? "Calm Mind with room to survive setup"
        : `${best.m.name} leads the damage estimate${best.value >= 1000 ? " and can KO before the reply" : ""}`,
  };
}
module.exports = { suggest, tactical: (side) => suggest(side).choice, damage };
