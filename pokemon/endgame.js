// P15 exercises the same damage ranking and tactical policies as the P11 worker.
"use strict";
const assert = require("node:assert/strict");
const { Battle } = require(process.argv[2]);
const { sets } = require("./results/width.json");
const { configurePolicy, damage, tactical } = require("./dome_policy");
configurePolicy({p10:true});
const b = new Battle({
  formatid:"gen3customgame", seed:[1,2,3,4],
  p1:{name:"p1",team:[{...sets.Horsea,moves:["Surf","Hydro Pump"]}]},
  p2:{name:"p2",team:[{...sets.Dusclops,moves:["Shadow Punch"]}]},
});
const side = b.sides[0], me = side.active[0], foe = b.sides[1].active[0];
me.hp = 1;
assert.ok(me.getStat("spe") > foe.getStat("spe"));
assert.ok(!b.field.weather && !me.item && !foe.item);
const moves = side.activeRequest.active[0].moves.map(m=>b.dex.moves.get(m.id));
assert.deepEqual(moves.map(m=>m.accuracy),[100,80]);
assert.equal(b.dex.moves.get("shadowpunch").accuracy,true);
function rolls(source,target,id){
  const raw=b.random, chance=b.randomChance;
  try {
    return [false,true].map(crit=>Array.from({length:16},(_,roll)=>{
      let calls=0, checks=0;
      b.randomChance=(x,y)=>{assert.deepEqual([x,y],[1,16]); checks++; return crit};
      b.random=n=>{assert.equal(n,16); calls++; return roll};
      const move=b.dex.getActiveMove(id);
      assert.equal(move.priority,0);
      const amount=b.actions.getDamage(source,target,move,true);
      assert.ok(amount>0 && calls===1 && checks===1);
      return amount;
    }));
  } finally {b.random=raw; b.randomChance=chance}
}
const reply=rolls(foe,me,"shadowpunch");
const distributions=moves.map(m=>rolls(me,foe,m.id));
const decisions=[];
for(let hp=1;hp<=foe.maxhp;hp++){
  foe.hp=hp;
  const values=moves.map(m=>damage(b,me,foe,m));
  const row={damage:values.indexOf(Math.max(...values))};
  for(const style of ["tactical","tactical-safe","tactical-bold"]){
    const action=tactical(side,style);
    assert.match(action,/^move [12]$/);
    row[style]=Number(action.at(-1))-1;
  }
  decisions.push(row);
}
console.log(JSON.stringify({reply,distributions,decisions}));
b.destroy();
