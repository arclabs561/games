// Showdown handles the battle. The player only estimates attack power.
"use strict";
const {Battle, Dex, TeamValidator} = require(process.argv[2]);
const dex = Dex.mod("gen3");
const validator = new TeamValidator("gen3ou");
const lines = require("node:readline").createInterface({input: process.stdin});
let sets;

function power(name, move, foe) {
  const m = dex.moves.get(move);
  const target = dex.species.get(foe);
  if (!dex.getImmunity(m.type, target) || (foe === "Flygon" && m.type === "Ground")) return 0;
  const stab = dex.species.get(name).types.includes(m.type) ? 1.5 : 1;
  return m.basePower * stab * (m.accuracy === true ? 1 : m.accuracy / 100)
    * 2 ** dex.getEffectiveness(m.type, target);
}

function pick(trio, foes) {
  function score(name) {
    return foes.reduce((s, foe) => s + Math.max(...sets[name].moves.map(m => power(name, m, foe))), 0);
  }
  return [...trio].sort((a,b) => score(b) - score(a)).slice(0,2);
}

function action(side) {
  const request = side.activeRequest;
  if (!request || request.wait) return "";
  if (request.forceSwitch) return "switch 2";
  const moves = request.active[0].moves;
  const name = side.active[0].species.name;
  const foe = side.foe.active[0].species.name;
  const scores = moves.map(m => m.disabled ? -1 : power(name, m.id, foe));
  return "move " + (1 + scores.indexOf(Math.max(...scores)));
}

function play({team, foe, seed, flip}) {
  const pairs = [pick(team, foe), pick(foe, team)];
  const player = i => ({name: "p"+(i+1), team: structuredClone(pairs[i ^ flip].map(n => sets[n]))});
  const battle = new Battle({formatid:"gen3customgame", seed, p1:player(0), p2:player(1)});
  const actions = [];
  while (!battle.ended) {
    if (battle.turn > 100 || actions.length > 210) throw Error("Turn limit");
    const choices = battle.sides.map(action);
    actions.push(choices);
    for (const [i, choice] of choices.entries()) {
      if (choice && !battle.sides[i].choose(choice)) throw Error("Illegal choice " + choice);
    }
    if (!battle.allChoicesDone()) throw Error("Missing choice");
    battle.commitChoices();
  }
  const winner = battle.winner;
  battle.destroy();
  return {pairs, actions, winner, win:Number(winner === (flip ? "p2" : "p1"))};
}

lines.on("line", line => {
  const msg = JSON.parse(line);
  if (msg.sets) {
    sets = msg.sets;
    for (const set of Object.values(sets)) {
      const problems = validator.validateTeam([structuredClone(set)]);
      if (problems) throw Error(problems.join("\n"));
    }
    console.log("true");
  } else console.log(JSON.stringify(msg.map(play)));
});
