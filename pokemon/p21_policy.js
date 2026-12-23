// A shared scorer over legally available actions. No trainer internals or simulator RNG.
"use strict";
const {encode,names,legacyNames}=require("./p21_features");
const id=s=>s.toLowerCase().replace(/[^a-z0-9]/g,"");

// Metamon MinimalActionSpace convention. Map back to the actual Showdown slot
// only after scoring, since the party order changes with switches.
function schema(model) {
  if (!model) return names;
  const fields = [names,legacyNames].find(v=>JSON.stringify(v)===JSON.stringify(model.names));
  if (!fields || !model.out?.length || model.hidden?.length!==model.out.length ||
      model.hidden.some(w=>w.length!==fields.length)) throw Error("Observation schema mismatch");
  return fields;
}
function actions(side,last,legacy=false) {
  const candidates=encode(side,last,legacy);
  if (!candidates.length) return [];
  const moves=side.activeRequest.active?.[0]?.moves || [];
  const indices=rows=>rows.sort((a,b)=>a[0]<b[0]?-1:a[0]>b[0]?1:a[1]-b[1]).map(r=>r[1]);
  const attacks=indices(moves.map((m,i)=>[id(m.id),i+1]));
  const reserves=indices(side.pokemon.flatMap((p,i)=>p.fainted||p.isActive?[]:[[id(p.species.name),i+1]]));
  for(const c of candidates) {
    const [kind,slot]=c.action.split(" ");
    const k=kind==="move"?attacks.indexOf(+slot):reserves.indexOf(+slot);
    if(k<0) throw Error("Unmapped legal action");
    c.index=(kind==="move"?0:4)+k;
  }
  return candidates.sort((a,b)=>a.index-b.index);
}

function score(model,x) {
  let v=0;
  for(let i=0;i<model.out.length;i++) {
    let t=0;const w=model.hidden[i];
    for(let j=0;j<x.length;j++)t+=w[j]*x[j];
    v+=model.out[i]*Math.tanh(t);
  }
  if(!Number.isFinite(v)) throw Error("Invalid score");
  return v;
}

function controller(model,teacher,override,collect) {
  const legacy=schema(model)===legacyNames;
  const records=[];
  let last=-10, decisions=0, applied=false;
  function choose(side) {
    if(!side.activeRequest||side.activeRequest.wait)return null;
    const options=actions(side,last,legacy);
    if(!options.length)throw Error("No legal choice "+side.battle.turn);
    let action;
    if (!model) action=teacher.choose(side);
    else {
      let high=-Infinity;
      for(const o of options){
        const value=score(model,o.x);
        if (value>high){high=value;action=o.action}
      }
    }
    if(override && decisions===override.at) {
      if (JSON.stringify(options)!==JSON.stringify(override.options)) throw Error("Different fork state");
      action=override.action;
      applied=true;
    }
    const k=options.findIndex(o=>o.action===action);
    if(k<0)throw Error("Invalid demonstration or replay: "+action+" "+JSON.stringify(options.map(o=>o.action)));
    if(collect && options.length>1 && records.length<10)records.push({at:decisions,options,k});
    if(action.startsWith("switch "))last=side.battle.turn;
    decisions++;
    return action;
  }
  return {choose,records,applied:()=>applied};
}

function run(request,play,teacher){
  const {mode,model}=request;
  const fields=schema(model);
  if(!["demo","practice","test","base"].includes(mode)||Boolean(model)!==["practice","test"].includes(mode))
    throw Error("Missing or unexpected model");
  const games=request.batch.map(q=>{
    function simulate(override) {
      const c=mode==="base"?null:controller(model,teacher,override,!override&&mode!=="test");
      const result=play({...q,ladder:true,controller:c});
      if(override&&!c.applied())throw Error("Did not replay choice");
      return {win:Number(result.winner==="p1"&&!result.capped),cap:Number(result.capped),opening:result.commands[0][0],
        records:c?.records,turn:result.turn};
    }
    const main=simulate(null);
    let games=1,caps=main.cap,examples=[];
    if(mode==="demo")examples=main.records;
    if(mode==="practice"&&main.records.length){
      const r=main.records[Math.floor(q.draw*main.records.length)];
      const outcomes=r.options.map((o,k)=>{
        if(k===r.k)return main.win;
        const alt=simulate({...r,action:o.action});
        games++;caps+=alt.cap;
        return alt.win;
      });
      examples=[{...r,outcomes}];
    }
    return {games,caps,win:main.win,opening:main.opening,turn:main.turn,examples};
  });
  return {games,names:fields};
}
module.exports={actions,score,controller,run};
