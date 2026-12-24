// A bounded rule language. The caller supplies data, never executable code.
"use strict";
const player = require("./emerald_player");
const observed = require("./policy_v2");
function tactics(side, move) {
  const me=side.active[0], foe=side.foe.active[0], dex=side.battle.dex;
  const legal=side.activeRequest.active[0].moves.filter(m=>!m.disabled && m.pp>0).map(m=>dex.moves.get(m.id));
  const has=category=>legal.some(m=>m.category===category);
  const screen=id=>move.id===id && !side.sideConditions[id];
  const boosts=move.boosts || {};
  const useful=Object.entries(boosts).some(([stat,n])=>n>0 && me.boosts[stat]<6 &&
    (stat==='atk'?has('Physical'):stat==='spa'?has('Special'):true));
  const blocked=Boolean(foe.volatiles.substitute || foe.side.sideConditions.safeguard);
  const ability=observed.knownAbility(foe);
  const target=move.target==='normal';
  const accuracyDrop=move.boosts?.accuracy<0 || move.secondary?.boosts?.accuracy<0;
  return {
    reflect:Number(screen('reflect')),
    lightscreen:Number(screen('lightscreen')),
    setup:Number(move.category==='Status' && move.target==='self' && useful && move.id!=='agility'),
    agility:Number(move.id==='agility' && me.boosts.spe<6 && player.speedOf(me,true,side.battle.field.weather)<=player.speedOf(foe,false,side.battle.field.weather)),
    toxic:Number(move.id==='toxic' && !blocked && observed.canInflictStatus(dex,move,foe)),
    substitute:Number(move.id==='substitute' && !me.volatiles.substitute && me.hp>Math.floor(me.maxhp/4)),
    protect:Number(move.id==='protect' && !me.volatiles.stall &&
      (['psn','tox','brn'].includes(foe.status) || foe.volatiles.leechseed || me.item==='leftovers' && me.hp<me.maxhp)),
    accuracy:Number(accuracyDrop && target && !foe.volatiles.substitute && foe.boosts.accuracy>-6 &&
      !['keeneye','clearbody','whitesmoke'].includes(ability) && !observed.moveImmune(dex,move,foe)),
    recovery:Number(Boolean(move.heal) && me.hp<me.maxhp && !me.volatiles.healblock),
    leechseed:Number(move.id==='leechseed' && !foe.volatiles.leechseed && !foe.volatiles.substitute && !foe.species.types.includes('Grass')),
  };
}
function choose(side, program, options = {}) {
  const req = side.activeRequest;
  if (!program.length || !req?.active || req.wait || req.forceSwitch)
    return player.choose(side, options);
  const me = side.active[0], foe = side.foe.active[0], battle = side.battle;
  const hp = battle.emeraldBar ? 100 * require("./policy_v2").visibleHPFraction(foe) : Math.ceil(100 * foe.hp / foe.maxhp);
  const weather = battle.field.weather;
  const conditions = {
    always: true,
    opening: battle.turn === 1,
    hurt: me.hp * 2 <= me.maxhp,
    healthy: me.hp * 4 > 3 * me.maxhp,
    finish: hp <= 40,
    faster: player.speedOf(me,true,weather) > player.speedOf(foe,false,weather),
    sand: weather === "sandstorm",
    slower: player.speedOf(me,true,weather)<=player.speedOf(foe,false,weather),
    unstatused: !foe.status,
    poisoned: ['psn','tox'].includes(foe.status),
    unboosted: Object.values(me.boosts).every(n=>n===0),
    substitute: Boolean(me.volatiles.substitute),
    screened: Boolean(side.sideConditions.reflect || side.sideConditions.lightscreen),
  };
  const moves = req.active[0].moves.map((v,i)=>{
    if (v.disabled || v.pp === 0) return null;
    const m = battle.dex.moves.get(v.id);
    const hit = player.damage(battle,me,foe,m,true,battle.field.weather,options);
    const acc = m.accuracy === true ? 100 : m.accuracy;
    return {i, scores:{
      ...tactics(side,m),
      damage: hit,
      reliable: acc === 100 ? hit : 0,
      power: hit > 0 ? m.basePower : 0,
      coverage: hit > 0 ? 2 ** battle.dex.getEffectiveness(m.type,foe.species) : 0,
      knockout: hit >= player.estimate(foe,"hp")*hp/100 ? acc : 0,
      stab: me.species.types.includes(m.type) ? hit : 0,
      physical: m.category === "Physical" ? hit : 0,
      special: m.category === "Special" ? hit : 0,
    }};
  }).filter(Boolean);
  for (const [when,action] of program) {
    if (!Object.hasOwn(conditions,when)) throw Error("Unknown condition");
    if (!conditions[when]) continue;
    let best=0, choice=null;
    for (const {i,scores} of moves) {
      if (!Object.hasOwn(scores,action)) throw Error("Unknown action");
      if (scores[action]>best) {best=scores[action]; choice="move "+(i+1)}
    }
    if (choice) return choice;
  }
  return player.choose(side, options);
}
module.exports={choose};
