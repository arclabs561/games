"use strict";
// A player that follows a plan for the whole battle: weaken the opponent in front until it
// is harmless, bring in one Pokémon to set up safely, then sweep. It reads each Pokémon's
// job from its moves, so the same code plays any game. It uses its own team, public HP,
// status, stat changes and moves it has seen. Opposing stats and unseen moves are guesses.
const memory = new WeakMap();
const SPECIAL = ["Fire","Water","Grass","Electric","Ice","Psychic","Dragon","Dark"];
const PHAZE = ["whirlwind","roar"], LOWER = ["growl","charm","featherdance"];
const id = x => String(x).toLowerCase().replace(/[^a-z0-9]/g, "");
const stage = n => (n >= 0 ? (2 + n) / 2 : 2 / (2 - n));

// An item or ability becomes public when the game names it. An empty item is one used up.
function announced(m, f, foe) {
  const of = f.find(x => x.startsWith("[of] ")), owner = of ? of.slice(5) : f[2];
  const note = (who, kind, name) => { if (who?.startsWith(foe)) m[kind].set(who, id(name)); };
  if (f[1] === "-ability") note(f[2], "abilities", f[3]);
  for (const x of f.slice(3)) {
    const hit = /^(?:\[from\] )?(ability|item): (.+)$/.exec(x);
    if (hit) note(x.startsWith("[from]") ? owner : f[2], hit[1] === "item" ? "items" : "abilities", hit[2]);
  }
  if (f[1] === "-item") note(f[2], "items", f[3]);
  if (f[1] === "-enditem") note(f[2], "items", "");
}
function watch(side) {
  // Read only announced events, never the opponent's request or set.
  let m = memory.get(side);
  if (!m) memory.set(side, m = {at: 0, foe: "", seen: new Map(), items: new Map(), abilities: new Map(), last: "", mine: "", switched: -9, protect: -9});
  const log = side.battle.log, foe = side.foe.id + "a: ";
  for (; m.at < log.length; m.at++) {
    const f = log[m.at].split("|");
    announced(m, f, foe);
    if (!f[2]?.startsWith(foe)) continue;
    if (["switch", "drag"].includes(f[1])) { m.foe = f[2]; m.last = ""; }
    if (f[1] === "move" && !f.some(x => x.startsWith("[from]"))) {
      if (!m.seen.has(f[2])) m.seen.set(f[2], new Map());
      const uses = m.seen.get(f[2]), k = id(f[3]);
      uses.set(k, (uses.get(k) || 0) + 1);
      m.last = k;
    }
  }
  return m;
}
function guess(p, stat, gen) {
  const invested = gen <= 2 ? 30 + 63 : 31 + 40;
  const core = Math.floor((2 * p.species.baseStats[stat] + invested) * p.level / 100);
  return stat === "hp" ? core + p.level + 10 : core + 5;
}
function physical(move, gen) {
  return gen <= 3 ? !SPECIAL.includes(move.type) : move.category === "Physical";
}
function abilityOf(p, own) {
  if (own) return p.ability;
  const told = memory.get(p.side.foe)?.abilities.get(p.side.id + "a: " + p.name);
  if (told) return told;
  const all = [...new Set(Object.values(p.species.abilities).map(id))];
  return all.length === 1 ? all[0] : "";
}
// Average damage before misses. `own` says whose stats are known exactly.
function damage(b, from, to, move, own) {
  const struggle = move.id === "struggle";
  if (move.category === "Status" || (!struggle && !b.dex.getImmunity(move.type, to.species))) return 0;
  const shield = abilityOf(to, !own);
  if (!struggle && ((shield === "levitate" && move.type === "Ground") || (shield === "voltabsorb" && move.type === "Electric") ||
      (shield === "waterabsorb" && move.type === "Water") || (shield === "flashfire" && move.type === "Fire"))) return 0;
  if (move.ohko) return shield === "sturdy" ? 0 : (own ? guess(to, "hp", b.gen) : to.maxhp) * 0.3;
  if (move.damage === "level") return from.level;
  if (typeof move.damage === "number") return move.damage;
  const phys = physical(move, b.gen), a = phys ? "atk" : "spa", d = phys ? "def" : "spd";
  const attack = own ? from.getStat(a, true, true) : guess(from, a, b.gen);
  const defense = own ? guess(to, d, b.gen) : to.getStat(d, true, true);
  let power = move.basePower;
  if (["return", "frustration"].includes(move.id)) power = 100;
  if (move.multihit) power *= Array.isArray(move.multihit) ? 3 : move.multihit;
  let x = ((2 * from.level / 5 + 2) * power * attack * stage(from.boosts[a] || 0) /
    (defense * stage(to.boosts[d] || 0)) / 50 + 2) * 0.925;
  if (!struggle) {
    if (from.types.includes(move.type)) x *= 1.5;
    x *= 2 ** b.dex.getEffectiveness(move.type, to.species);
  }
  if (shield === "thickfat" && ["Fire", "Ice"].includes(move.type)) x /= 2;
  if (phys && from.status === "brn") x /= 2;
  const weather = b.field.weather;
  if (weather === "raindance") x *= move.type === "Water" ? 1.5 : move.type === "Fire" ? 0.5 : 1;
  if (weather === "sunnyday") x *= move.type === "Fire" ? 1.5 : move.type === "Water" ? 0.5 : 1;
  if (to.side.sideConditions[phys ? "reflect" : "lightscreen"]) x /= 2;
  return x;
}
function job(b, p) {
  // Borrow each move rather than copy it: this runs for every Pokémon on every turn of every trial.
  const moves = p.moveSlots.filter(s => s.pp > 0).map(s => Object.create(b.dex.moves.get(s.id), {slot: {value: s, enumerable: true}}));
  const has = f => moves.find(f);
  const attacks = moves.filter(m => m.category !== "Status");
  const boost = has(m => m.category === "Status" && m.target === "self" && m.boosts &&
    ["atk", "spa"].some(k => m.boosts[k] > 0)) || has(m => m.id === "curse" && !p.types.includes("Ghost"));
  return {moves, attacks, boost, guard: has(m => m.id === "substitute"), protect: has(m => m.id === "protect"),
    heal: has(m => m.heal || ["rest", "softboiled", "recover"].includes(m.id)), phaze: has(m => PHAZE.includes(m.id) && b.gen > 1),
    lower: has(m => LOWER.includes(m.id)), torment: has(m => m.id === "torment"), rest: has(m => m.id === "rest"),
    status: has(m => m.status || m.id === "toxic")};
}
function threats(b, m, foe) {
  const band = m.items.get(m.foe) === "choiceband" && m.last && m.last !== "struggle";
  const uses = m.seen.get(m.foe) || new Map();
  const known = [...uses.keys()].map(k => b.dex.moves.get(k)).filter(x => x.exists && x.id !== "struggle");
  // Up to three PP Ups may be present; count the plain amount unless it was exceeded.
  const left = known.filter(x => uses.get(x.id) < x.pp || (uses.get(x.id) > x.pp && uses.get(x.id) < x.pp * 1.6));
  const struggling = m.last === "struggle";
  // A Choice Band leaves only the last move, with half again the power.
  const locked = band && left.find(x => x.id === m.last);
  if (locked) return {list: [{...locked, basePower: locked.basePower * 1.5}], struggling: false, complete: true};
  const list = struggling ? [b.dex.moves.get("struggle")] : left.slice();
  if (!struggling && known.length < 4) for (const type of foe.types) if (type !== "???")
    list.push({id: "guess", type, basePower: 80, category: b.gen > 3 && guess(foe, "spa", b.gen) > guess(foe, "atk", b.gen) ? "Special" : "Physical", accuracy: 100});
  if (!list.length) list.push(b.dex.moves.get("struggle"));
  return {list, struggling, complete: known.length === 4 || struggling};
}
function boosted(p) { return Object.values(p.boosts).reduce((n, v) => n + Math.max(0, v), 0); }

function choose(side) {
  const req = side.activeRequest, b = side.battle;
  if (!req || req.wait) return null;
  if (req.teamPreview) return "team " + side.pokemon.map((_, i) => i + 1).join("");
  const m = watch(side), foe = side.foe.active[0], me = side.active[0];
  const t = threats(b, m, foe);
  const hits = p => t.list.map(x => damage(b, foe, p, x, false)).sort((x, y) => y - x);
  // Torment stops the same move twice in a row, so the average of the two best is what lands.
  const danger = p => { const h = hits(p); return h[0] || 0; };
  const steady = p => { const h = hits(p); return foe.volatiles.torment && !t.struggling ? ((h[0] || 0) + (h[1] ?? h[0] ?? 0)) / 2 : h[0] || 0; };
  const foeHP = guess(foe, "hp", b.gen) * Math.ceil(48 * foe.hp / foe.maxhp) / 48;
  const reply = p => Math.max(0, ...job(b, p).attacks.map(x => damage(b, p, foe, x, true) * (x.accuracy === true ? 1 : x.accuracy / 100)));
  const last = side.foe.pokemonLeft === 1;
  const bench = side.pokemon.map((p, i) => ({p, i, j: job(b, p)})).filter(x => !x.p.isActive && !x.p.fainted);
  const canSetUp = (p, j) => j.boost && j.attacks.length && !["slp", "frz"].includes(p.status) && !boosted(foe) && steady(p) <= p.maxhp * 0.24;
  const worth = x => (canSetUp(x.p, x.j) ? 3 : 0) + Math.min(1.5, reply(x.p) / Math.max(1, foeHP)) -
    2 * Math.min(1.5, danger(x.p) / Math.max(1, x.p.hp)) - (x.j.boost && !canSetUp(x.p, x.j) ? 0.7 : 0);
  bench.sort((x, y) => worth(y) - worth(x));
  if (req.forceSwitch) return "switch " + (bench[0].i + 1);
  const active = req.active[0], legal = new Set(active.moves.filter(x => !x.disabled && x.pp !== 0).map(x => id(x.id)));
  if (!legal.size || active.moves.length === 1) return "move 1";
  const use = move => { if (move.id === "protect") m.protect = b.turn; m.mine = move.id; return "move " + (active.moves.findIndex(x => id(x.id) === move.id) + 1); };
  const ok = move => move && legal.has(move.id);
  const free = !active.trapped && !active.maybeTrapped && !me.trapped;
  const swap = x => { m.switched = b.turn; return "switch " + (x.i + 1); };
  const j = job(b, me), hit = danger(me), avg = steady(me), hp = me.hp, max = me.maxhp;
  const best = j.attacks.filter(ok).map(x => ({x, v: damage(b, me, foe, x, true) * (x.accuracy === true ? 1 : x.accuracy / 100)})).sort((x, y) => y.v - x.v)[0];
  const faster = me.getStat("spe", false, true) > guess(foe, "spe", b.gen) * stage(foe.boosts.spe || 0) * (foe.status === "par" ? 0.25 : 1);
  const kill = best && best.v * 0.92 >= foeHP;
  const doll = me.volatiles.substitute;
  const healed = () => j.heal.id === "rest" ? !["slp"].includes(me.status) && hp < max : hp < max * 0.75;

  if (j.boost) {
    const stat = j.boost.id === "curse" ? "atk" : ["spa", "atk"].find(k => j.boost.boosts[k] > 0);
    const full = me.boosts[stat] >= 6, safe = steady(me) <= max * 0.24;
    if (kill && (faster || hit < hp || doll) && (full || !safe || last || me.boosts[stat] >= 4 && !t.struggling)) return use(best.x);
    if (ok(j.heal) && healed() && hit < hp && hp < Math.max(max * 0.5, hit * 1.3) && avg < max * 0.45) return use(j.heal);
    if (safe && !full || (safe && !doll && j.guard)) {
      if (ok(j.guard) && !doll && hp > max * 0.5 && hit < max * 0.5) return use(j.guard);
      if (ok(j.heal) && healed() && hp < max * 0.7 && (doll || avg < max * 0.24)) return use(j.heal);
      if (ok(j.boost) && !full) return use(j.boost);
    }
    if (me.boosts[stat] >= 2 && best?.v > 0) return use(best.x);
    if (kill) return use(best.x);
    // Not a safe place to set up. Leave if a teammate can take this opponent.
    const wall = bench.find(x => danger(x.p) < x.p.hp * 0.45);
    if (free && !doll && wall && hit > hp * 0.3 && b.turn - m.switched > 1) return swap(wall);
    if (ok(j.boost) && !full && hit < hp * 0.35) return use(j.boost);
    return best?.v > 0 ? use(best.x) : use(j.moves.find(ok) || {id: id(active.moves.find(x => !x.disabled).id)});
  }

  const sweeper = bench.find(x => canSetUp(x.p, x.j) && x.p.hp > x.p.maxhp * 0.6 && danger(x.p) < x.p.hp * 0.5);
  const asleep = me.status === "slp" && me.statusState.time > 1;
  if (kill && (faster || hit < hp) && !(sweeper && t.complete)) return use(best.x);
  if (free && sweeper && !asleep && (t.struggling || t.complete || foe.volatiles.torment || steady(sweeper.p) < sweeper.p.maxhp * 0.12)) return swap(sweeper);
  if (boosted(foe) >= 1 && ok(j.phaze) && !last) return use(j.phaze);
  const protectedLast = m.protect === b.turn - 1;
  if (ok(j.torment) && !foe.volatiles.torment && !foe.volatiles.substitute && hit < hp) return use(j.torment);
  if (ok(j.heal) && healed() && hit < hp && hp < Math.max(max * 0.45, hit * 1.6)) return use(j.heal);
  if (hit >= hp * 0.9 || avg > max * 0.4) {
    const wall = bench.find(x => !x.j.boost && danger(x.p) < Math.min(x.p.hp * 0.5, hit));
    if (free && wall && b.turn - m.switched > 1) return swap(wall);
  }
  if (ok(j.status) && !foe.status && !foe.volatiles.substitute && b.dex.getImmunity(j.status.status || "psn", foe.species) &&
      (j.status.id !== "thunderwave" || b.dex.getImmunity("Electric", foe.species)) && hit < hp) return use(j.status);
  if (ok(j.guard) && !doll && hp > max * 0.55 && hit < max * 0.6) return use(j.guard);
  if (ok(j.lower) && foe.boosts.atk > -6 && !["clearbody", "hypercutter", "whitesmoke"].includes(abilityOf(foe, false))) return use(j.lower);
  if (best && best.v > 0) return use(best.x);
  if (ok(j.protect) && !protectedLast) return use(j.protect);
  if (ok(j.lower)) return use(j.lower);
  if (ok(j.heal) && healed()) return use(j.heal);
  const idle = ["torment", "protect", "substitute", "whirlwind", "rest", "softboiled"].find(k => legal.has(k));
  return idle ? use({id: idle}) : "move " + (active.moves.findIndex(x => !x.disabled && x.pp !== 0) + 1);
}
// Give a copied battle the same public memory, so it need not carry the whole log.
function adopt(side, from) { memory.set(side, {...structuredClone(watch(from)), at: side.battle.log.length}); }
module.exports = {adopt, choose, damage, guess, job, physical, threats, watch};
