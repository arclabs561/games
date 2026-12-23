'use strict';
function controller(spec){
 if(spec.mode==='v2')return {choose:require('./p61_worker').publicWeather(require('./generation_policy_v2').choose)};
 if(spec.mode==='guided'||spec.mode==='random')return {choose:require('./p61_worker').controller(spec.genes,{})};
 if(spec.mode==='neural')return {choose(side){
  if(!side.activeRequest||side.activeRequest.wait)return '';
  const obs=require('./universal_obs'),network=require('./universal_worker');
  const encoded=obs.encode(side);
  if(!encoded.actions.length)return '';
  return encoded.actions[network.pick(network.logits(encoded,spec.model),'greedy',()=>0)].command;
 }};
 throw Error('Unknown P64 mode');
}
module.exports={controller};
