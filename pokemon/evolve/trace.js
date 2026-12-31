"use strict";
// What happened in a battle and why, as data: for every turn the options of both sides, how the programs rated them, what they picked, and the events.
// `notes` marks the choices worth a look: several options rated best, or a likely knockout not taken.
// It only watches, so a traced battle goes exactly like the same battle in a match.
const {player, OLD} = require("./view"), {rated: listen} = require("./rated");
const round = x => typeof x === "number" ? Math.round(x * 1000) / 1000 : x;
// All that a position says of an action or a Pokémon, but not what is as usual: 0, false, "none", empty, an accuracy of 1, and that a move works.
const CERTAIN = {accuracy: 1, statChance: 1, works: true}, FIELD = ["unseen", "myHazards", "foeHazards", "myScreens", "foeScreens"], LEFT_OUT = new Set(["kind", "against", "uses", "base", "fainted", "active", "canBoost", "canHeal", "actsAsleep"]);
function facts(o) {
  const out = {};
  for (const k in o) {
    const x = o[k], some = x !== null && typeof x === "object" && !Array.isArray(x) ? facts(x) : round(x);
    if (LEFT_OUT.has(k) || (k in CERTAIN ? some === CERTAIN[k] : !some || some === "none" || typeof some === "object" && !Object.keys(some).length)) continue;
    out[k] = some;
  }
  return out;
}
// The one in front, with its place in the list, as actions and programs name it.
const front = (list, i) => list[i] ? {place: i, ...facts({...list[i], hp: 0}), hp: round(list[i].hp)} : null;
const STATUS = {brn: "burn", par: "paralysis", slp: "sleep", psn: "poison", tox: "bad poison", frz: "freeze"};

// `play` is the worker's own. Turn 0 is the start. A choice between turns, after a faint, belongs to the turn before.
function trace(q, g, play) {
  const turns = [{turn: 0, choices: [], events: []}], health = {}, seen = [null, null];
  // How often each side did what, over the choices with more than one option. `undecided`: its program rated several options best, so the turn decided.
  const habits = [0, 1].map(() => ({choices: 0, attack: 0, other: 0, switch: 0, undecided: 0, hardest: 0, couldKnockout: 0, missedKnockout: 0}));
  const seats = [q.player, q.against].map((file, i) => {
    if (OLD[file]) return require(OLD[file]).choose;
    const pair = s => ({ours: front(s.mine, s.active), theirs: front(s.foes, s.foeActive), field: facts(Object.fromEntries(FIELD.map(k => [k, s[k]]))),
      trade: s.actions.map(a => a.kind === "switch" ? {to: a.to, hp: round(s.mine[a.to].hp), deals: round(s.give[a.to]?.[s.foeActive]), takes: round(s.take[a.to]?.[s.foeActive]), ...s.mine[a.to].status !== "none" && {status: s.mine[a.to].status}} : null)});
    let rated = {};
    const fresh = listen(file, (k, v) => { rated[k] = v; });
    return player(() => {
      const {act} = fresh();
      return {act: (s, notes) => { rated = {}; seen[i] = null; const {actions, forced, front} = structuredClone({actions: s.actions, forced: s.forced, front: pair(s)}), pick = act(s, notes); seen[i] = {actions, forced, front, rated, pick}; return pick; }};
    });
  });
  const who = x => ({side: x.startsWith("p1") ? "a" : "b", pokemon: x.replace(/^p\d\w?: /, "")});
  let read = 0;
  function saw(b) {
    for (; read < b.log.length; read++) {
      // After "|split|" comes a private line with exact HP, then the public one in percent.
      if (b.log[read].startsWith("|split|")) read += 2;
      const [, kind, ...x] = (b.log[read] || "").split("|"), cause = x.find(y => y.startsWith("[from] "))?.slice(7);
      const add = more => turns.at(-1).events.push({what: kind.replace(/^-/, ""), ...who(x[0]), ...more, ...cause && {cause}});
      if (kind === "turn") turns.push({turn: Number(x[0]), choices: [], events: []});
      else if (kind === "switch" || kind === "drag") add({health: health[x[0]] = parseInt(x[2])});
      else if (kind === "move") add({move: x[1]});
      else if (kind === "-damage" || kind === "-heal") { const was = health[x[0]]; add({was, health: health[x[0]] = parseInt(x[1])}); }
      else if (kind === "-status" || kind === "-curestatus") add({status: STATUS[x[1]] || x[1]});
      else if (kind === "-boost" || kind === "-unboost") add({stat: x[1], by: kind === "-boost" ? Number(x[2]) : -x[2]});
      else if (["faint", "-supereffective", "-resisted", "-immune", "-miss", "-crit", "-fail"].includes(kind)) add();
      else if (kind === "cant") add({why: x[1]});
      else if (kind === "-start" || kind === "-end" || kind === "-activate") add({effect: x[1]});
      else if (kind === "-weather" && !x.includes("[upkeep]")) turns.at(-1).events.push({what: "weather", weather: x[0]});
    }
  }
  function chose(i, side, choose) {
    if (!seen[i]) return;
    const {actions, forced, front, rated, pick} = seen[i], h = habits[i], options = choose.options() || [], slots = side.active[0]?.moveSlots || [], chosen = actions[pick];
    const values = Object.values(rated), best = Math.max(...values), notes = [];
    if (actions.length > 1 && chosen) {
      h.choices++;
      h[chosen.kind === "switch" ? "switch" : chosen.damage > 0 ? "attack" : "other"]++;
      if (values.filter(v => v === best).length > 1) { h.undecided++; notes.push("tied"); }
      const hit = a => (a.damage || 0) * (a.accuracy || 0), kill = a => a.spendsUser || a.failsIfHit ? 0 : (a.knockout || 0) * (a.accuracy || 0);
      if (!forced && hit(chosen) > 0 && hit(chosen) >= Math.max(...actions.map(hit)) - 1e-9) h.hardest++;
      if (!forced && actions.some(a => kill(a) > 0.5)) { h.couldKnockout++; if (kill(chosen) <= 0.5) { h.missedKnockout++; notes.push("missed knockout"); } }
    }
    // `at` is how many events of the turn came before.
    turns.at(-1).choices.push({side: "ab"[i], at: turns.at(-1).events.length, forced: Boolean(forced), names: [side.active[0]?.name, side.foe.active[0]?.name], ours: front.ours, theirs: front.theirs, field: front.field, ...notes.length && {notes}, options: actions.map((a, k) => {
      const [what, n] = String(options[k]).split(" "), name = what === "switch" ? side.pokemon[n - 1]?.species.name : slots[n - 1]?.move || options[k];
      return {[what === "switch" ? "switch" : "move"]: name, ...a.kind === "switch" ? front.trade[k] : facts(a), rated: round(rated[k]), ...k === pick && {picked: true}};
    })});
  }
  try {
    const [won, length, , lead] = play({...q, seats, watch: {saw, chose}}, g);
    return {won, length, lead: round(lead), habits, turns};
  } catch (e) { return {fault: e.fault, error: String(e.message).split("\n")[0], habits, turns}; }
}
module.exports = {trace};
