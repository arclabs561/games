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
  if (!m) memory.set(side, m = {at: 0, foe: "", seen: new Map(), nap: new Map(), items: new Map(), abilities: new Map(), last: "", mine: "", switched: -9, protect: -9});
  const log = side.battle.log, foe = side.foe.id + "a: ";
  for (; m.at < log.length; m.at++) {
    const f = log[m.at].split("|");
    announced(m, f, foe);
    // Count the turns our Rest has used: Sleep Talk fails on the turn the user wakes.
    if (f[2]?.startsWith(side.id + "a: ")) {
      if (f[1] === "-status" && f[3] === "slp") m.nap.set(f[2], f.some(x => x.includes("Rest")) ? 0 : -9);
      if (f[1] === "cant" && f[3] === "slp" && m.nap.has(f[2])) m.nap.set(f[2], m.nap.get(f[2]) + 1);
    }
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
  // Gen 2 has no abilities: its Gengar and Misdreavus are hit by Ground moves.
  if (p.side.battle.gen < 3) return "";
  if (own) return p.ability;
  const told = memory.get(p.side.foe)?.abilities.get(p.side.id + "a: " + p.name);
  if (told) return told;
  const all = [...new Set(Object.values(p.species.abilities).map(id))];
  return all.length === 1 ? all[0] : "";
}
const BOOSTER = {silkscarf:"Normal", pinkbow:"Normal", polkadotbow:"Normal", charcoal:"Fire", mysticwater:"Water", magnet:"Electric",
  miracleseed:"Grass", nevermeltice:"Ice", blackbelt:"Fighting", poisonbarb:"Poison", softsand:"Ground", sharpbeak:"Flying",
  twistedspoon:"Psychic", silverpowder:"Bug", hardstone:"Rock", spelltag:"Ghost", dragonfang:"Dragon", dragonscale:"Dragon",
  blackglasses:"Dark", metalcoat:"Steel"};
const boom = move => move.id === "explosion" || move.id === "selfdestruct";
// Average damage before misses. `own` says whose stats are known exactly.
function damage(b, from, to, move, own) {
  const struggle = move.id === "struggle";
  // Hidden Power's listed type and power are placeholders; its owner carries the real ones.
  const hidden = move.id === "hiddenpower";
  const type = hidden && own ? from.hpType || move.type : move.type;
  if (move.category === "Status" || (!struggle && !b.dex.getImmunity(type, to.species))) return 0;
  const shield = abilityOf(to, !own);
  if (!struggle && ((shield === "levitate" && type === "Ground") || (shield === "voltabsorb" && type === "Electric") ||
      (shield === "waterabsorb" && type === "Water") || (shield === "flashfire" && type === "Fire"))) return 0;
  if (move.ohko) return shield === "sturdy" ? 0 : (own ? guess(to, "hp", b.gen) : to.maxhp) * 0.3;
  if (move.damage === "level") return from.level;
  if (typeof move.damage === "number") return move.damage;
  const phys = physical(hidden ? {type, category: move.category} : move, b.gen), a = phys ? "atk" : "spa", d = phys ? "def" : "spd";
  const attack = own ? from.getStat(a, true, true) : guess(from, a, b.gen);
  let defense = own ? guess(to, d, b.gen) : to.getStat(d, true, true);
  // Explosion and Self-Destruct halve the target's Defense in these games.
  if (boom(move)) defense /= 2;
  // These fail or cannot work outside their condition.
  if ((move.id === "dreameater" && to.status !== "slp") || (move.id === "snore" && from.status !== "slp") ||
      (own && move.id === "fakeout" && from.activeTurns > 1) || ["counter", "mirrorcoat", "bide", "endeavor"].includes(move.id)) return 0;
  if (!struggle && abilityOf(to, !own) === "wonderguard" && b.dex.getEffectiveness(type, to.species) <= 0) return 0;
  if (move.id === "superfang") return (own ? guess(to, "hp", b.gen) * to.hp / to.maxhp : to.hp) / 2;
  if (move.id === "psywave") return from.level;
  // Variable-power moves list 0 (or a placeholder) as their power.
  let power = hidden ? (own && from.hpPower) || 70 : move.basePower;
  if (move.id === "return") power = own ? Math.max(1, Math.floor(from.happiness * 10 / 25)) : 100;
  if (move.id === "frustration") power = own ? Math.max(1, Math.floor((255 - from.happiness) * 10 / 25)) : 100;
  if (["flail", "reversal"].includes(move.id)) {
    const r = Math.floor(48 * from.hp / from.maxhp);
    power = r < 2 ? 200 : r < 5 ? 150 : r < 10 ? 100 : r < 17 ? 80 : r < 33 ? 40 : 20;
  }
  if (move.id === "magnitude") power = 71;
  if (move.id === "present") power = 40;
  if (move.id === "lowkick" && b.gen > 2) {
    const w = to.species.weightkg;
    power = w < 10 ? 20 : w < 25 ? 40 : w < 50 ? 60 : w < 100 ? 80 : w < 200 ? 100 : 120;
  }
  if (move.id === "facade" && ["brn", "par", "psn", "tox"].includes(from.status)) power *= 2;
  if (["eruption", "waterspout"].includes(move.id)) power = Math.max(1, 150 * from.hp / from.maxhp);
  if (move.multihit) power *= Array.isArray(move.multihit) ? 3 : move.multihit;
  let x = ((2 * from.level / 5 + 2) * power * attack * stage(from.boosts[a] || 0) /
    (defense * stage(to.boosts[d] || 0)) / 50 + 2) * 0.925;
  if (!struggle) {
    if (from.types.includes(type)) x *= 1.5;
    x *= 2 ** b.dex.getEffectiveness(type, to.species);
  }
  if (shield === "thickfat" && ["Fire", "Ice"].includes(type)) x /= 2;
  const power2 = abilityOf(from, own);
  if (phys && ["hugepower", "purepower"].includes(power2)) x *= 2;
  if (own) {
    if (phys && from.item === "choiceband") x *= 1.5;
    if (phys && from.item === "thickclub" && ["Marowak", "Cubone"].includes(from.species.name)) x *= 2;
    if (!phys && from.item === "lightball" && from.species.name === "Pikachu") x *= 2;
    if (BOOSTER[from.item] === type) x *= 1.1;
  }
  if (phys && power2 === "guts" && from.status) x *= 1.5;
  else if (phys && from.status === "brn") x /= 2;
  const PINCH = {overgrow:"Grass", blaze:"Fire", torrent:"Water", swarm:"Bug"};
  if (PINCH[power2] === type && from.hp * 3 <= from.maxhp) x *= 1.5;
  if (phys && shield === "marvelscale" && to.status) x /= 1.5;
  const weather = b.field.weather;
  if (weather === "raindance") x *= type === "Water" ? 1.5 : type === "Fire" ? 0.5 : 1;
  if (weather === "sunnyday") x *= type === "Fire" ? 1.5 : type === "Water" ? 0.5 : 1;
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
    heal: has(m => m.heal || ["rest", "softboiled", "recover", "morningsun", "synthesis", "moonlight"].includes(m.id)), phaze: has(m => PHAZE.includes(m.id) && b.gen > 1),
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
  // Choice Band raises Attack only.
  if (locked) return {list: [physical(locked, b.gen) ? {...locked, basePower: locked.basePower * 1.5} : locked], struggling: false, complete: true};
  // A seen Hidden Power has an unknown type: count it as a neutral hit.
  const list = struggling ? [b.dex.moves.get("struggle")] : left.map(x => x.id === "hiddenpower" ? {...x, type: "???", basePower: 70} : x);
  if (!struggling && known.length < 4) for (const type of foe.types) if (type !== "???")
    list.push({id: "guess", type, basePower: 80, category: b.gen > 3 && guess(foe, "spa", b.gen) > guess(foe, "atk", b.gen) ? "Special" : "Physical", accuracy: 100});
  if (!list.length) list.push(b.dex.moves.get("struggle"));
  return {list, struggling, complete: known.length === 4 || struggling};
}
function boosted(p) { return Object.values(p.boosts).reduce((n, v) => n + Math.max(0, v), 0); }

// Paralysis and the weather abilities change who moves first; the raw stat misses both.
function speed(b, p) {
  const a = abilityOf(p, true), w = b.field.weather;
  const quick = (a === "swiftswim" && w === "raindance") || (a === "chlorophyll" && w === "sunnyday");
  return p.getStat("spe", false, true) * (quick ? 2 : 1) * (p.status === "par" ? 0.25 : 1);
}
// A status that fails wastes the turn: types, abilities, Safeguard, a substitute and sleep clause all stop it.
const BLOCKS = {psn:["immunity"], tox:["immunity"], slp:["insomnia","vitalspirit"], par:["limber"], brn:["waterveil"]};
function canStatus(b, move, foe) {
  const s = move.status || "tox";
  if (foe.status || foe.volatiles.substitute || foe.side.sideConditions.safeguard) return false;
  if (!b.dex.getImmunity(s === "tox" ? "psn" : s, foe.species)) return false;
  if (move.id === "thunderwave" && !b.dex.getImmunity("Electric", foe.species)) return false;
  if (BLOCKS[s]?.includes(abilityOf(foe, false))) return false;
  return !(s === "slp" && foe.side.pokemon.some(p => !p.fainted && p.status === "slp"));
}
function plan(side) {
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
  const reply = p => Math.max(0, ...job(b, p).attacks.filter(x => !boom(x)).map(x => damage(b, p, foe, x, true) * (x.accuracy === true ? 1 : x.accuracy / 100)));
  const last = side.foe.pokemonLeft === 1;
  const bench = side.pokemon.map((p, i) => ({p, i, j: job(b, p)})).filter(x => !x.p.isActive && !x.p.fainted);
  const canSetUp = (p, j) => j.boost && j.attacks.length && !["slp", "frz"].includes(p.status) && !boosted(foe) && steady(p) <= p.maxhp * 0.24;
  // Compare hits needed with hits survived, speed breaking ties; `taken` is the free hit on entry.
  const wins = (p, taken, hurt) => {
    const out = reply(p), left = p.hp - taken;
    if (out <= 0 || left <= 0) return false;
    const need = Math.ceil(foeHP / out), live = hurt > 0 ? Math.ceil(left / hurt) : 99;
    const first = speed(b, p) > guess(foe, "spe", b.gen) * stage(foe.boosts.spe || 0) * (foe.status === "par" ? 0.25 : 1);
    return need < live || (need === live && first);
  };
  const worth = x => (wins(x.p, 0, danger(x.p)) ? 2 : 0) + (canSetUp(x.p, x.j) ? 3 : 0) + Math.min(1.5, reply(x.p) / Math.max(1, foeHP)) -
    2 * Math.min(1.5, danger(x.p) / Math.max(1, x.p.hp)) - (x.j.boost && !canSetUp(x.p, x.j) ? 0.7 : 0);
  bench.sort((x, y) => worth(y) - worth(x));
  if (req.forceSwitch) return "switch " + (bench[0].i + 1);
  const active = req.active[0], legal = new Set(active.moves.filter(x => !x.disabled && x.pp !== 0).map(x => id(x.id)));
  if (!legal.size || active.moves.length === 1) return "move 1";
  // A Choice Band locked into a move that barely hurts should leave.
  if (me.item === "choiceband" && legal.size === 1 && !active.trapped && !active.maybeTrapped && bench.length &&
      damage(b, me, foe, b.dex.moves.get([...legal][0]), true) < foeHP * 0.2) { m.switched = b.turn; return "switch " + (bench[0].i + 1); }
  const use = move => { if (move.id === "protect") m.protect = b.turn; m.mine = move.id; return "move " + (active.moves.findIndex(x => id(x.id) === move.id) + 1); };
  const ok = move => move && legal.has(move.id);
  const free = !active.trapped && !active.maybeTrapped && !me.trapped;
  const swap = x => { m.switched = b.turn; return "switch " + (x.i + 1); };
  // A sleeping or frozen opponent often loses its turn; a recharging one surely does.
  const calm = foe.volatiles.mustrecharge ? 0 : ["slp", "frz"].includes(foe.status) ? 0.5 : 1;
  const waking = me.status === "slp" && (m.nap.get(side.id + "a: " + me.name) ?? 0) >= 2;
  const j = job(b, me), hit = danger(me) * calm, avg = steady(me) * calm, hp = me.hp, max = me.maxhp;
  // Exploding spends the user: keep it for a Pokémon that is nearly done, and never spend the last one early.
  const spend = (hp < max * 0.5 || hit >= hp) && (side.pokemonLeft > 1 || last);
  const faster = speed(b, me) > guess(foe, "spe", b.gen) * stage(foe.boosts.spe || 0) * (foe.status === "par" ? 0.25 : 1);
  const usable = j.attacks.filter(ok), kept = usable.filter(x => spend || !boom(x));
  // Damage past the foe's remaining HP is worth nothing; accuracy, recoil, a lost turn and fainting cost.
  const rate = x => {
    const d = damage(b, me, foe, x, true), acc = x.accuracy === true ? 1 : x.accuracy / 100;
    const slow = x.id === "solarbeam" && b.field.weather !== "sunnyday" ? 0.5 : x.id === "focuspunch" && !me.volatiles.substitute ? 0.4 : 1;
    // Damage rolls run from 85% to 100%, and a critical hit doubles it.
    const fixed = x.damage || x.ohko || ["superfang", "psywave"].includes(x.id);
    const over = top => top <= 0 ? 0 : Math.max(0, Math.min(1, (1 - foeHP / top) / 0.15));
    const crit = ["battlearmor", "shellarmor"].includes(abilityOf(foe, false)) ? 0 : x.critRatio > 1 ? (b.gen < 3 ? 0.25 : 0.125) : 0.0625;
    const pko = fixed ? +(d >= foeHP) : (1 - crit) * over(d / 0.925) + crit * over(2 * d / 0.925);
    const rest = x.flags.recharge ? 0.65 : 1;
    let score = acc * slow * (1.5 * pko + (1 - pko) * rest * Math.min(1, d / Math.max(1, foeHP)));
    if (x.priority > 0) score += 0.3 * pko;
    // Paralysis, freeze, burn and flinches matter when the foe survives the hit.
    if (d > 0 && !foe.volatiles.substitute) for (const s of x.secondaries || []) {
      let worth = 0;
      if (s.status && canStatus(b, {id: x.id, status: s.status}, foe))
        worth = {par: faster ? 0.2 : 0.35, brn: guess(foe, "atk", b.gen) > guess(foe, "spa", b.gen) ? 0.35 : 0.12, frz: 0.6, psn: 0.1, tox: 0.2, slp: 0.5}[s.status] || 0;
      if (s.volatileStatus === "flinch" && faster) worth = 0.3;
      score += acc * (1 - pko) * worth * Math.min(1, (s.chance || 100) / 100 * (abilityOf(me, true) === "serenegrace" ? 2 : 1));
    }
    if (x.recoil) score -= 0.5 * Math.min(d, foeHP) * x.recoil[0] / x.recoil[1] / me.maxhp;
    if (boom(x)) score -= me.hp / me.maxhp;
    return {x, v: d * acc * slow * (pko < 0.5 ? rest : 1), score, pko: pko * acc * slow};
  };
  const best = (kept.length ? kept : usable).map(rate).sort((x, y) => y.score - x.score)[0];
  const kill = best && best.pko >= 0.7;
  const doll = me.volatiles.substitute;
  // A priority move that knocks out does so before the opponent acts.
  const first = kept.find(x => x.priority > 0 && damage(b, me, foe, x, true) * 0.92 >= foeHP);
  if (first && me.status !== "slp") return use(first);
  // Rest without Sleep Talk is only worth it if the user outlasts the two turns asleep.
  // Healing that the foe out-damages only gives it free turns. Weather changes the sunlight moves.
  const sunny = ["morningsun", "synthesis", "moonlight"].includes(j.heal?.id) && b.field.weather;
  const back = j.heal?.id === "rest" ? 1 : sunny ? (sunny === "sunnyday" ? 0.66 : 0.25) : 0.5;
  const healed = () => avg < max * back * 0.95 && (j.heal.id === "rest" ? me.status !== "slp" && hp < max && (j.moves.some(x => x.id === "sleeptalk") || avg * 2 < max) : hp < max * 0.75);

  // Sleep Talk is the only thing that acts while asleep.
  const talk = j.moves.find(x => x.id === "sleeptalk");
  if (me.status === "slp" && !waking && ok(talk)) return use(talk);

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
    // Leaving a race we win gives the foe a free hit for nothing. Otherwise hand over only to a
    // teammate that wins after the entry hit, or save a slower user that would faint first.
    if (free && !doll && !wins(me, 0, hit) && hit > hp * 0.3 && b.turn - m.switched > 1) {
      const wall = bench.find(x => wins(x.p, danger(x.p), danger(x.p))) ||
        (hit >= hp && !faster ? bench.find(x => danger(x.p) < x.p.hp * 0.45) : null);
      if (wall) return swap(wall);
    }
    if (ok(j.boost) && !full && hit < hp * 0.35) return use(j.boost);
    return best?.v > 0 ? use(best.x) : use(j.moves.find(ok) || {id: id(active.moves.find(x => !x.disabled).id)});
  }

  const sweeper = bench.find(x => canSetUp(x.p, x.j) && x.p.hp > x.p.maxhp * 0.6 && danger(x.p) < x.p.hp * 0.5);
  const asleep = me.status === "slp" && !waking;
  if (kill && (faster || hit < hp || best.x.priority > 0) && !(sweeper && t.complete)) return use(best.x);
  if (free && sweeper && !asleep && (t.struggling || t.complete || foe.volatiles.torment || steady(sweeper.p) < sweeper.p.maxhp * 0.12)) return swap(sweeper);
  // Two hits or fewer that win the damage race beat any healing, utility or retreat.
  const need = best?.v > 0 ? Math.ceil(foeHP / best.v) : 99, live = hit > 0 ? Math.ceil(hp / hit) : 99;
  if (!asleep && need <= 2 && (need < live || (need === live && faster))) return use(best.x);
  if (boosted(foe) >= 1 && ok(j.phaze) && !last) return use(j.phaze);
  const protectedLast = m.protect === b.turn - 1;
  if (ok(j.torment) && !foe.volatiles.torment && !foe.volatiles.substitute && hit < hp) return use(j.torment);
  if (ok(j.heal) && healed() && hit < hp && hp < Math.max(max * 0.45, hit * 1.6)) return use(j.heal);
  // Leave a lost matchup only for a teammate that still wins after the hit it takes coming in.
  if (free && b.turn - m.switched > 1 && !wins(me, 0, hit) && (hit >= hp * 0.5 || (best?.v || 0) < foeHP * 0.25)) {
    const better = bench.find(x => wins(x.p, danger(x.p), danger(x.p)));
    if (better) return swap(better);
    const wall = bench.find(x => !x.j.boost && hit >= hp && danger(x.p) < x.p.hp * 0.3);
    if (wall && !faster) return swap(wall);
  }
  if (ok(j.status) && canStatus(b, j.status, foe) && hit < hp) return use(j.status);
  if (ok(j.guard) && !doll && hp > max * 0.55 && hit < max * 0.6) return use(j.guard);
  // Growl and its kind lower Attack only, which does nothing against special moves.
  const bites = t.list.some(x => x.category !== "Status" && physical(x, b.gen) && damage(b, foe, me, x, false) > 0);
  if (ok(j.lower) && bites && foe.boosts.atk > -6 && !["clearbody", "hypercutter", "whitesmoke"].includes(abilityOf(foe, false))) return use(j.lower);
  // With nothing to hit, lower or inflict, a passive wall only feeds the foe turns: leave.
  if (free && !asleep && !usable.length && !doll && b.turn - m.switched > 1) {
    const other = bench.filter(x => x.j.attacks.length && danger(x.p) < x.p.hp * 0.5)
      .sort((x, y) => reply(y.p) - reply(x.p))[0];
    if (other) return swap(other);
  }
  if (best && best.v > 0) return use(best.x);
  if (ok(j.protect) && !protectedLast) return use(j.protect);
  if (ok(j.lower) && bites) return use(j.lower);
  if (ok(j.heal) && healed()) return use(j.heal);
  const idle = ["torment", "protect", "substitute", "whirlwind", "rest", "softboiled"].find(k => legal.has(k));
  return idle ? use({id: idle}) : "move " + (active.moves.findIndex(x => !x.disabled && x.pp !== 0) + 1);
}
// The rules above pick between attacking, boosting and healing by fixed thresholds. This plays
// out the one-on-one duel on expected numbers (a few turns, both damage rolls, misses) and
// overrides only when another of those three actions is clearly better.
const DEPTH = 6;
function solve(side, picked) {
  const b = side.battle, req = side.activeRequest, me = side.active[0], foe = side.foe.active[0];
  if (!picked?.startsWith("move ") || req.forceSwitch || !foe || foe.fainted) return picked;
  if (["slp", "frz"].includes(me.status) || me.volatiles.substitute || foe.volatiles.substitute || foe.volatiles.torment) return picked;
  const active = req.active[0];
  if (active.moves.length === 1) return picked;
  const m = watch(side), t = threats(b, m, foe), j = job(b, me);
  const legal = new Set(active.moves.filter(x => !x.disabled && x.pp !== 0).map(x => id(x.id)));
  const foeMax = guess(foe, "hp", b.gen), max = me.maxhp;
  const calm = foe.volatiles.mustrecharge ? 0 : ["slp", "frz"].includes(foe.status) ? 0.5 : 1;
  let phys = 0, spec = 0;
  for (const x of t.list) {
    const d = damage(b, foe, me, x, false) * calm * (x.accuracy === true || !x.accuracy ? 1 : x.accuracy / 100);
    if (physical(x, b.gen)) phys = Math.max(phys, d); else spec = Math.max(spec, d);
  }
  const raise = j.boost ? (j.boost.id === "curse" ? {atk: 1, def: 1, spe: -1} : j.boost.boosts) : {};
  // Stat multiplier after `k` more boosts, relative to now.
  const gain = (stat, k) => {
    const now = me.boosts[stat] || 0, then = Math.max(-6, Math.min(6, now + k * (raise[stat] || 0)));
    return stage(then) / stage(now);
  };
  const foeSpeed = guess(foe, "spe", b.gen) * stage(foe.boosts.spe || 0) * (foe.status === "par" ? 0.25 : 1);
  const mySpeed = speed(b, me);
  const actions = [];
  for (const x of j.attacks) {
    if (!legal.has(x.id) || boom(x) || ["focuspunch", "fakeout"].includes(x.id)) continue;
    const d = damage(b, me, foe, x, true) / foeMax;
    if (d <= 0) continue;
    actions.push({key: x.id, d, acc: x.accuracy === true ? 1 : x.accuracy / 100, stat: physical(x, b.gen) ? "atk" : "spa",
      recoil: x.recoil ? x.recoil[0] / x.recoil[1] : 0, hits: x.flags.recharge || (x.id === "solarbeam" && b.field.weather !== "sunnyday") ? 2 : 1,
      priority: x.priority});
  }
  if (j.boost && legal.has(j.boost.id)) actions.push({key: j.boost.id, boost: true, priority: 0});
  if (j.heal && legal.has(j.heal.id) && j.heal.id !== "rest") {
    const sunny = ["morningsun", "synthesis", "moonlight"].includes(j.heal.id) && b.field.weather;
    actions.push({key: j.heal.id, heal: sunny ? (sunny === "sunnyday" ? 0.66 : 0.25) : 0.5, priority: 0});
  }
  const chosen = id(active.moves[+picked.slice(5) - 1]?.id || "");
  if (actions.length < 2 || !actions.some(a => a.key === chosen)) return picked;
  const mine = me.item === "leftovers" ? 1 / 16 : 0, theirs = m.items.get(m.foe) === "leftovers" ? 1 / 16 : 0;
  const seen = new Map();
  const value = (hp, fhp, k, turn) => {
    if (fhp <= 0) return 0.65 + 0.35 * hp - 0.01 * turn;
    if (hp <= 0) return 0.3 * (1 - fhp);
    if (turn >= DEPTH) return 0.4 + 0.3 * (hp - fhp);
    const key = turn + "," + k + "," + Math.round(hp * 48) + "," + Math.round(fhp * 48);
    let v = seen.get(key);
    if (v === undefined) {
      v = 0;
      for (const a of actions) v = Math.max(v, act(a, hp, fhp, k, turn));
      seen.set(key, v);
    }
    return v;
  };
  const act = (a, hp, fhp, k, turn) => {
    const hurt = after => Math.max(phys / gain("def", after), spec / gain("spd", after)) / max;
    const first = a.priority > 0 || mySpeed * gain("spe", k) > foeSpeed;
    const end = (h, f, n) => value(h > 0 ? Math.min(1, h + mine) : h, f > 0 ? Math.min(1, f + theirs) : f, n, turn + 1);
    const struck = (h, after) => { const x = hurt(after); return [h - x * 0.92, h - x * 1.08]; };
    if (!a.d) {
      const next = a.boost ? Math.min(6, k + 1) : k, up = h => a.heal ? Math.min(1, h + a.heal) : h;
      if (first) { const [p, q] = struck(up(hp), next); return (end(p, fhp, next) + end(q, fhp, next)) / 2; }
      const [p, q] = struck(hp, k);
      return (end(p > 0 ? up(p) : p, fhp, next) + end(q > 0 ? up(q) : q, fhp, next)) / 2;
    }
    const d = a.d * gain(a.stat, k);
    let total = 0;
    for (const [f, chance] of [[fhp - d * 0.92, a.acc / 2], [fhp - d * 1.08, a.acc / 2], [fhp, 1 - a.acc]]) {
      if (chance <= 0) continue;
      const self = a.recoil * Math.max(0, fhp - Math.max(0, f)) * foeMax / max;
      const blow = hurt(k) * a.hits;
      let out = 0;
      for (const roll of [0.92, 1.08]) {
        if (first) out += f <= 0 ? end(hp - self, f, k) : end(hp - self - blow * roll, f, k);
        else out += hp - blow * roll / a.hits <= 0 ? end(0, fhp, k) : end(hp - blow * roll - self, f, k);
      }
      total += chance * out / 2;
    }
    return total;
  };
  const hp = me.hp / max, fhp = Math.ceil(48 * foe.hp / foe.maxhp) / 48;
  const scored = actions.map(a => ({a, v: act(a, hp, fhp, 0, 0)})).sort((x, y) => y.v - x.v);
  const current = scored.find(s => s.a.key === chosen).v;
  if (scored[0].v < current + 0.08) return picked;
  return "move " + (active.moves.findIndex(x => id(x.id) === scored[0].a.key) + 1);
}
function choose(side) { return solve(side, plan(side)); }
// Give a copied battle the same public memory, so it need not carry the whole log.
function adopt(side, from) { memory.set(side, {...structuredClone(watch(from)), at: side.battle.log.length}); }
module.exports = {adopt, choose, damage, guess, job, physical, threats, watch};
