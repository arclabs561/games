// Gen III heuristic. Opponent stats use an explicit neutral 16-IV/84-EV prior.
"use strict";
const previousSwitch = new WeakMap();
const observations = new WeakMap();
function revealedAttacks(side) {
  let memory = observations.get(side);
  if (!memory) {
    memory = {cursor: 0, active: null, moves: new Map()};
    observations.set(side, memory);
  }
  const prefix = side.foe.id + "a: ";
  const log = side.battle.log;
  for (; memory.cursor < log.length; memory.cursor++) {
    const fields = log[memory.cursor].split("|");
    if (!fields[2]?.startsWith(prefix)) continue;
    if (fields[1] === "switch" || fields[1] === "drag") memory.active = fields[2];
    if (fields[1] !== "move") continue;
    const move = side.battle.dex.moves.get(fields[3]);
    if (!move.exists || move.category === "Status") continue;
    if (!memory.moves.has(fields[2])) memory.moves.set(fields[2], new Set());
    memory.moves.get(fields[2]).add(move.id);
  }
  return [...(memory.moves.get(memory.active) || [])].map(id => side.battle.dex.moves.get(id));
}
const v2 = require("./policy_v2");
let p10 = true;
function configurePolicy(options = {}) {
  p10 = options.p10 === true;
}
const stage = (n) => (n >= 0 ? (2 + n) / 2 : 2 / (2 - n));
function estimate(p, stat) {
  if (stat === "hp" && p.species.baseStats.hp === 1) return 1;
  const core = Math.floor(
    ((2 * p.species.baseStats[stat] + 16 + 21) * p.level) / 100,
  );
  return stat === "hp"
    ? core + p.level + 10
    : (core + 5) * stage(p.boosts[stat] || 0);
}
function ability(p, own) {
  // A species with one possible ability reveals it by species alone.
  const choices = [...new Set(Object.values(p.species.abilities))];
  return own
    ? p.ability
    : choices.length === 1
      ? choices[0].toLowerCase().replace(/[^a-z]/g, "")
      : "";
}
function speedOf(p, own, weather) {
  const a = ability(p, own);
  let speed = own ? p.getStat("spe", false, true) : estimate(p, "spe");
  if (p.status === "par") speed = Math.max(1, Math.floor(speed / 4));
  if (
    (a === "swiftswim" && weather === "raindance") ||
    (a === "chlorophyll" && weather === "sunnyday")
  )
    speed *= 2;
  return speed;
}
function residual(p, weather) {
  const types = p.species.types;
  const sand =
    weather === "sandstorm" &&
    !types.some((t) => ["Rock", "Ground", "Steel"].includes(t));
  const hail = weather === "hail" && !types.includes("Ice");
  return sand || hail ? Math.max(1, Math.floor(p.maxhp / 16)) : 0;
}
function damage(
  battle,
  attacker,
  defender,
  move,
  ownAttacker = true,
  weather = battle.field.weather,
  options = {},
) {
  const dex = battle.dex;
  // Friendship belongs to our own specimen. Never read the opponent's hidden value.
  if (options.buildAware && ownAttacker && ["return", "frustration"].includes(move.id)) {
    const friendship = move.id === "return" ? attacker.happiness : 255 - attacker.happiness;
    move = {...move, basePower: Math.max(1, Math.floor(friendship * 10 / 25))};
  }
  if (options.dynamicMoves && ownAttacker) {
    let type = move.type, power = move.basePower;
    if (move.id === "hiddenpower") {
      type = attacker.hpType;
      power = attacker.hpPower;
    } else if (move.id === "weatherball") {
      const suppressed = battle.getAllActive().some(p =>
        ["airlock", "cloudnine"].includes(ability(p, p.side === attacker.side)));
      if (!suppressed) {
        type = {raindance:"Water",sunnyday:"Fire",sandstorm:"Rock",hail:"Ice"}[weather] || "Normal";
        if (weather) power *= 2;
      }
    }
    if (move.id === "hiddenpower" || move.id === "weatherball")
      move = {...move,type,basePower:power,category:
        ["Fire","Water","Grass","Electric","Ice","Psychic","Dragon","Dark"].includes(type) ? "Special" : "Physical"};
  }
  if (
    move.id !== "struggle" &&
    p10 &&
    v2.moveImmune(dex, move, defender, !ownAttacker)
  )
    return 0;
  if (
    move.category === "Status" ||
    (move.id !== "struggle" && !dex.getImmunity(move.type, defender.species)) ||
    (move.type === "Ground" && defender.species.name === "Flygon")
  )
    return 0;
  const fixed = options.dynamicMoves
    ? (move.damage === "level" ? attacker.level : typeof move.damage === "number" ? move.damage : null)
    : null;
  const physical = move.category === "Physical";
  const atk = ownAttacker
    ? attacker.getStat(physical ? "atk" : "spa")
    : estimate(attacker, physical ? "atk" : "spa");
  const def = ownAttacker
    ? estimate(defender, physical ? "def" : "spd")
    : defender.getStat(physical ? "def" : "spd");
  if (["counter", "mirrorcoat"].includes(move.id)) {
    const category = move.id === "counter" ? "Physical" : "Special";
    const revealed = defender.lastMove
      ? dex.moves.get(defender.lastMove.id)
      : null;
    if (revealed && !["counter", "mirrorcoat"].includes(revealed.id))
      return revealed.category === category
        ? 2 *
            damage(battle, defender, attacker, revealed, !ownAttacker, weather)
        : 0;
    return 0;
  }
  let power = move.basePower;
  if (move.id === "eruption" || move.id === "waterspout")
    power *=
      p10 && !ownAttacker
        ? v2.visibleHPFraction(attacker)
        : attacker.hp / attacker.maxhp;
  let amount =
    ((((2 * attacker.level) / 5 + 2) * power * atk) / def / 50 + 2) * 0.925;
  if (move.id !== "struggle" && attacker.species.types.includes(move.type))
    amount *= 1.5;
  if (move.id !== "struggle")
    amount *= 2 ** dex.getEffectiveness(move.type, defender.species);
  if (
    !p10 &&
    physical &&
    attacker.status === "brn" &&
    (!ownAttacker || attacker.ability !== "guts")
  )
    amount *= 0.5;
  if (
    ability(defender, !ownAttacker) === "thickfat" &&
    ["Fire", "Ice"].includes(move.type)
  )
    amount *= 0.5;
  if (
    !p10 &&
    !ownAttacker &&
    physical &&
    attacker.status &&
    ability(attacker, false) === "guts"
  )
    amount *= 1.5;
  if (p10 && physical)
    amount *=
      v2.burnMultiplier(attacker, ownAttacker) *
      v2.inferredAttackMultiplier(attacker, ownAttacker);
  if (weather === "raindance")
    amount *= move.type === "Water" ? 1.5 : move.type === "Fire" ? 0.5 : 1;
  if (weather === "sunnyday")
    amount *= move.type === "Fire" ? 1.5 : move.type === "Water" ? 0.5 : 1;
  if (options.dynamicMoves) {
    if (fixed !== null) amount = fixed;
    else if (move.id !== "brickbreak" && defender.side.sideConditions[physical ? "reflect" : "lightscreen"])
      amount *= defender.side.active.filter(p => p && !p.fainted).length > 1 ? 2 / 3 : 1 / 2;
  }
  let accuracy = move.accuracy === true ? 100 : move.accuracy;
  if (move.id === "thunder")
    accuracy =
      weather === "raindance" ? 100 : weather === "sunnyday" ? 50 : accuracy;
  const delta = Math.max(
    -6,
    Math.min(
      6,
      (attacker.boosts.accuracy || 0) - (defender.boosts.evasion || 0),
    ),
  );
  if (move.accuracy !== true)
    accuracy *= delta >= 0 ? (3 + delta) / 3 : 3 / (3 - delta);
  if (move.id === "solarbeam" && weather !== "sunnyday") amount *= 0.5;
  return amount * Math.min(1, accuracy / 100);
}
function suggest(side, style = "tactical", options = {}) {
  const predict = (battle, attacker, defender, move, own = true, weather = battle.field.weather) =>
    damage(battle, attacker, defender, move, own, weather, options);
  if (p10 && !["tactical", "tactical-safe", "tactical-bold"].includes(style))
    throw Error("Unknown tactical style");
  const setupTurns =
    p10 && style === "tactical-safe"
      ? 4
      : p10 && style === "tactical-bold"
        ? 2
        : 3;
  const switchRisk =
    p10 && style === "tactical-safe"
      ? 0.8
      : p10 && style === "tactical-bold"
        ? 1.2
        : 1;
  const req = side.activeRequest;
  if (!req || req.wait) return { choice: "", reason: "Waiting for opponent" };
  const me = side.active[0],
    foe = side.foe.active[0],
    battle = side.battle;
  // Only the last revealed attack enters the threat estimate.
  const seen = foe.lastMove ? [battle.dex.moves.get(foe.lastMove.id)] : [];
  const threats = (options.remember ? revealedAttacks(side) : seen).filter((m) => m.category !== "Status");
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
  const riskCache = new Map();
  const incoming = (p) => {
    if (!riskCache.has(p))
      riskCache.set(
        p,
        Math.max(
          0,
          ...threats.map((m) => {
            if (["counter", "mirrorcoat"].includes(m.id)) {
              const category = m.id === "counter" ? "Physical" : "Special";
              return (
                2 *
                Math.max(
                  0,
                  ...p.moveSlots.map((slot) => {
                    const attack = battle.dex.moves.get(slot.id);
                    return attack.category === category
                      ? predict(battle, p, foe, attack)
                      : 0;
                  }),
                )
              );
            }
            return predict(battle, foe, p, m, false);
          }),
        ),
      );
    return riskCache.get(p);
  };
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
    return {
      choice: "move 1",
      reason: "Request supplies Struggle when moves are exhausted",
    };
  const foeHP = battle.emeraldBar ? estimate(foe, "hp") * v2.visibleHPFraction(foe) :
    (estimate(foe, "hp") * Math.ceil((100 * foe.hp) / foe.maxhp)) / 100;
  const weather = battle.field.weather;
  const speed = speedOf(foe, false, weather);
  const weatherSuppressed =
    ["airlock", "cloudnine"].includes(ability(me, true)) ||
    ["airlock", "cloudnine"].includes(ability(foe, false));
  const risk = incoming(me) + (weatherSuppressed ? 0 : residual(me, weather));
  const base = legal.map((x) => predict(battle, me, foe, x.m));
  const bestDamage = Math.max(0, ...base);
  const foePriority = Math.max(0, ...threats.map((m) => m.priority || 0));
  const ranked = legal
    .map((x, index) => {
      let value = base[index];
      if (
        x.m.id === "calmmind" &&
        me.boosts.spa < 6 &&
        risk * setupTurns < me.hp
      )
        value = 20;
      let reason = "leads the damage estimate";
      if (x.m.id === "calmmind" && value > 0)
        reason = "builds special offense with room to survive setup";
      if (
        ["raindance", "sunnyday"].includes(x.m.id) &&
        weather !== x.m.id &&
        risk * setupTurns < me.hp
      ) {
        const after = Math.max(
          0,
          ...legal.map((y) => predict(battle, me, foe, y.m, true, x.m.id)),
        );
        const speedGain =
          speedOf(me, true, weather) <= speed &&
          speedOf(me, true, x.m.id) > speed;
        value = Math.max(0, 3 * (after - bestDamage) + (speedGain ? risk : 0));
        reason = "weather gains outweigh one setup turn over three attacks";
      }
      if (x.m.heal && me.hp < me.maxhp && risk < me.hp) {
        let fraction = x.m.heal[0] / x.m.heal[1];
        if (["synthesis", "morningsun", "moonlight"].includes(x.m.id))
          fraction = weather === "sunnyday" ? 2 / 3 : weather ? 1 / 4 : 1 / 2;
        value = Math.max(
          0,
          Math.min(me.maxhp - me.hp, me.maxhp * fraction) - risk,
        );
        reason = "recovery exceeds the estimated incoming damage";
      }
      if (
        x.m.status &&
        !foe.status &&
        risk * 2 < me.hp &&
        (p10
          ? v2.canInflictStatus(battle.dex, x.m, foe)
          : battle.dex.getImmunity(x.m.status, foe.species))
      ) {
        value = Math.max(
          value,
          x.m.status === "par" && speed > speedOf(me, true, weather) ? risk : 0,
        );
        reason = "status can reverse the speed disadvantage";
      }
      if (
        x.m.category !== "Status" &&
        value >= foeHP &&
        (x.m.priority > foePriority ||
          (x.m.priority === foePriority && speedOf(me, true, weather) > speed))
      )
        value += 1000;
      return { ...x, value, reason };
    })
    .sort((a, b) => b.value - a.value);
  if (
    !me.trapped &&
    !req.active[0].trapped &&
    !req.active[0].maybeTrapped &&
    risk >= switchRisk * me.hp &&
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
    reason: `${best.m.name} ${best.reason}${best.value >= 1000 ? " and may KO before the reply" : ""}`,
  };
}
// Estimates remain heuristic and use species priors and public revealed moves.
function choose(side, options = {}) {
  const request = side.activeRequest;
  if (!request || request.wait) return null;
  return suggest(side, "tactical", options).choice;
}
module.exports = {
  revealedAttacks,
  noteSwitch: (side) => previousSwitch.set(side, side.battle.turn),
  choose,
  estimate,
  suggest,
  tactical: (side, style) => suggest(side, style).choice,
  configurePolicy,
  damage,
  speedOf,
  residual,
};
