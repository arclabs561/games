// A bounded rule language. The caller supplies data, never executable code.
"use strict";
const player = require("./emerald_player");
function choose(side, program) {
  const req = side.activeRequest;
  if (!program.length || !req?.active || req.wait || req.forceSwitch)
    return player.choose(side);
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
  };
  const moves = req.active[0].moves.map((v,i)=>{
    if (v.disabled || v.pp === 0) return null;
    const m = battle.dex.moves.get(v.id);
    const hit = player.damage(battle,me,foe,m);
    const acc = m.accuracy === true ? 100 : m.accuracy;
    return {i, scores:{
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
  return player.choose(side);
}
module.exports={choose};
