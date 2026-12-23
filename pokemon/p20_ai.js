"use strict";
// Selective translation of pret 6794a61d battle_ai_scripts.s and AI commands.
// Untranslated viability branches and approximate base damage remain limitations.
const legacy = require("./emerald_ai");
const states = new WeakMap();
const id = x => String(x || "").toLowerCase().replace(/[^a-z0-9]/g, "");
function history(side) {
  let h = states.get(side);
  if (!h) { h = { cursor: 0, abilities: {}, items: {}, moves: {} }; states.set(side,h); }
  const log = side.battle.log || [];
  for (; h.cursor < log.length; h.cursor++) {
    const f = log[h.cursor].split("|");
    if (f[1] === "-ability") h.abilities[f[2]] = id(f[3]);
    if (f[1] === "-item" || f[1] === "-enditem") h.items[f[2]] = id(f[3]);
    if (f[1] === "move") {
      if (!h.moves[f[2]]) h.moves[f[2]] = [];
      if (!h.moves[f[2]].includes(id(f[3]))) h.moves[f[2]].push(id(f[3]));
    }
  }
  return h;
}
function ability(foe, h, rng) {
  const key = String(foe);
  if (h.abilities[key]) return h.abilities[key];
  const choices = [...new Set(Object.values(foe.species.abilities).map(id))];
  return choices[Math.floor(rng() * choices.length)] || "";
}
function targetsFoe(move) {
  return ["normal", "adjacentFoe", "allAdjacentFoes", "allAdjacent", "randomNormal"].includes(move.target);
}
function immune(dex,move,foe,known) {
  // The bad-move script bypasses attack-type checks for most status effects.
  // Self recovery and field changes never test the opposing Pokémon's type.
  if (!targetsFoe(move)) return 0;
  const checksType = move.category !== "Status" || move.id === "thunderwave";
  if (checksType && !dex.getImmunity(move.type,foe.species)) return 10;
  if (move.category !== "Status" && ((known === "voltabsorb" && move.type === "Electric") ||
      (known === "waterabsorb" && move.type === "Water") ||
      (known === "flashfire" && move.type === "Fire"))) return 12;
  if (checksType && known === "levitate" && move.type === "Ground") return 10;
  if (known === "wonderguard" && move.category !== "Status" && dex.getEffectiveness(move.type,foe.species) <= 0) return 10;
  if (known === "soundproof" && move.flags?.sound) return 10;
  return 0;
}
function viability(move, me, foe, seen, rng) {
  const low = n => Math.floor(rng()*256)<n;
  const faster = foe.getStat("spe") > me.getStat("spe");
  const hp = Math.floor(100*me.hp/me.maxhp);
  // battle_ai_scripts.s:2603, 1396. Speed ties follow the non-faster branch.
  if (move.id === "dragondance") {
    return faster ? (low(128)?0:1) : hp>50 || low(70) ? 0 : -1;
  }
  if (move.id === "rest") {
    if (!faster && hp===100) return -8;
    const good = faster ? hp<60 || (hp<=70 && low(50)) : hp<40 || (hp<=50 && low(70));
    if (!good) return -3;
    if (seen.includes("snatch") && low(50)) return 0;
    return low(10)?0:3;
  }
  return 0;
}
function scores(side,rng) {
  const me=side.active[0],foe=side.foe.active[0],dex=side.battle.dex,h=history(side);
  // Setup samples all four multipliers before evaluating scripts.
  const rolls=Array.from({length:4},()=>100-Math.floor(rng()*16));
  const moves=side.activeRequest.active[0].moves.map((r,i)=>({m:dex.moves.get(r.id),r,i})).filter(x=>!x.r.disabled && x.r.pp!==0);
  const estimates=moves.map(({m,i})=>{
    const amount=legacy.damage(side,me,foe,m);
    // Fixed damage does not include the legacy mean-roll multiplier.
    if (m.damage === "level" || typeof m.damage === "number") return amount;
    return Math.floor(amount/.925*rolls[i]/100);
  });
  const best=Math.max(0,...estimates);
  return moves.map(({m,i},j)=>{
    let score=100;
    const bad=immune(dex,m,foe,ability(foe,h,rng));
    const d=bad?0:estimates[j];
    score-=bad;
    if (targetsFoe(m) && m.status && foe.status) score-=10;
    if (m.id==="dragondance" || m.id==="calmmind") {
      const [a,b]=m.id==="dragondance"?["atk","spe"]:["spa","spd"];
      if (me.boosts[a]>=6) score-=10;
      else if (me.boosts[b]>=6) score-=8;
    } else if (m.boosts && m.target==="self" && Object.entries(m.boosts).every(([k,v])=>v<=0 || me.boosts[k]>=6)) score-=10;
    // TryToFaint:2616. The cartridge compares against actual target HP.
    if (m.basePower>=2 && d>=foe.hp && m.id!=="explosion" && m.id!=="selfdestruct") score+=m.id==="quickattack" || m.id==="machpunch" || m.id==="extremespeed"?6:4;
    else if (m.basePower>=2 && d>0) {
      if (d<best) score--;
      else if (dex.getEffectiveness(m.type,foe.species)===2 && Math.floor(rng()*256)>=80) score+=2;
    }
    score+=viability(m,me,foe,h.moves[String(foe)]||[],rng);
    return {slot:i+1,score:Math.max(0,score),damage:d};
  });
}
function choose(side,rng,trainerId) {
  if (!Number.isInteger(trainerId)) throw Error("Trainer ID required");
  if (!side.activeRequest || side.activeRequest.wait) return null;
  history(side);
  const switched=require("./p20_switch").chooseSwitch(side,rng);
  if (switched) return switched;
  if (!side.activeRequest.active) throw Error("Missing forced replacement");
  const rows=scores(side,rng);
  if (!rows.length) return "move 1";
  const best=Math.max(...rows.map(r=>r.score));
  const tied=rows.filter(r=>r.score===best);
  return "move "+tied[Math.floor(rng()*tied.length)].slot;
}
module.exports={choose,scores,viability,history};
