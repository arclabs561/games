// Singles port of pret 6794a61 battle_ai_switch_items.c, opt-in.
// Keeps Arena Trap's missing Flying/Levitate exception and the reversed
// replacement type preference. Replacement damage fallback is approximate:
// it uses current stats rather than reproducing the cartridge's stale-current-
// move/active-stat and u8 overflow behavior. RNG words are independently drawn,
// not coupled to the cartridge PRNG. No doubles, Arena or trainer bag items.
"use strict";
function chooseSwitch(side, rng) {
  const req=side.activeRequest;
  if (!req || req.wait) return null;
  const me=side.active[0], foe=side.foe.active[0], dex=side.battle.dex;
  const word=()=>Math.floor(rng()*65536);
  const bench=side.pokemon.map((p,i)=>({p,i})).filter(({p})=>p.hp>0&&!p.fainted&&!p.isActive);
  if (!bench.length || !foe) return null;
  const types=p=>p.getTypes ? p.getTypes() : p.species.types;
  const mult=(type,p)=>dex.getImmunity(type,p)?2**dex.getEffectiveness(type,p):0;
  const effectiveness=(move,p)=>{
    const a=p.ability;
    if ((a==="levitate"&&move.type==="Ground")||
        (a==="voltabsorb"&&move.type==="Electric")||
        (a==="waterabsorb"&&move.type==="Water")||
        (a==="flashfire"&&move.type==="Fire"&&p.status!=="frz")) return 0;
    const e=mult(move.type,p);
    return a==="wonderguard"&&move.category!=="Status"&&e<=1?0:e;
  };
  const moves=p=>p.moveSlots.map(s=>dex.moves.get(s.id));
  // Cartridge scans all moves, even depleted or currently disabled ones.
  const hasSE=(p,noRng)=>moves(p).some(m=>effectiveness(m,foe)>1&&(noRng||word()%10!==0));
  const command=entry=>"switch "+(entry.i+1);
  const replacement=()=>{
    // Cartridge multiplies the foe's types against candidate defensive types
    // and chooses the largest incoming multiplier, then demands a SE reply.
    const ordered=bench.slice().sort((a,b)=>
      types(foe).reduce((v,t)=>v*mult(t,b.p),1)-
      types(foe).reduce((v,t)=>v*mult(t,a.p),1));
    const compatible=ordered.find(({p})=>types(foe).reduce((v,t)=>v*mult(t,p),1)>0&&hasSE(p,true));
    if(compatible)return command(compatible);
    const estimate=p=>Math.max(0,...moves(p).map(m=>{
      const physical=m.category==="Physical";
      return m.category==="Status"?0:
        (((2*p.level/5+2)*m.basePower*p.getStat(physical?"atk":"spa")/
          foe.getStat(physical?"def":"spd")/50)+2)*
          effectiveness(m,foe)*(types(p).includes(m.type)?1.5:1);
    }));
    return command(bench.slice().sort((a,b)=>estimate(b.p)-estimate(a.p))[0]);
  };
  if(req.forceSwitch?.some(Boolean)) return replacement();
  if(!req.active?.[0])return null;
  if(me.trapped||req.active[0].trapped||req.active[0].maybeTrapped||me.volatiles.ingrain||
    foe.ability==="shadowtag"||foe.ability==="arenatrap"||
    (foe.ability==="magnetpull"&&types(me).includes("Steel")))return null;
  if(me.volatiles.perishsong?.duration===1)return replacement();
  if(foe.ability==="wonderguard"&&!hasSE(me,true)){
    for(const entry of bench)
      for(const m of moves(entry.p))
        if(effectiveness(m,foe)>1&&word()%3<2)return command(entry);
  }
  // attackedBy records landed hits rather than the opponent's attempted move.
  // Immunity misses are absent, a remaining difference from cartridge history.
  const hit=me.attackedBy?.at(-1);
  const last=hit?.move?dex.moves.get(hit.move):null;
  if(!(hasSE(me,true)&&word()%3!==0)&&last?.basePower){
    const absorber={Fire:"flashfire",Water:"waterabsorb",Electric:"voltabsorb"}[last.type];
    if(absorber&&me.ability!==absorber)
      for(const entry of bench)
        if(entry.p.ability===absorber&&(word()&1))return command(entry);
  }
  const defensive=(immune,modulo)=>{
    if(!last?.basePower)return null;
    for(const entry of bench){
      const e=effectiveness(last,entry.p);
      if(immune?e!==0:e<=0||e>=1)continue;
      for(const m of moves(entry.p))
        if(effectiveness(m,hit.source)>1&&word()%modulo===0)return command(entry);
    }
    return null;
  };
  if(me.status==="slp"&&me.ability==="naturalcure"&&me.hp>=me.maxhp/2){
    if(!last?.basePower&&(word()&1))return replacement();
    const cured=defensive(true,1)||defensive(false,1);
    if(cured)return cured;
    if(word()&1)return replacement();
  }
  if(hasSE(me,false))return null;
  if(Object.values(me.boosts).reduce((n,v)=>n+Math.max(0,v),0)>3)return null;
  return defensive(true,2)||defensive(false,3);
}
module.exports={chooseSwitch};
