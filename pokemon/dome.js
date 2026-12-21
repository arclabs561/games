// Showdown handles the battle. The player only estimates attack power.
"use strict";
const { Battle, Dex, TeamValidator } = require(process.argv[2]);
const dex = Dex.mod("gen3");
const { suggest, tactical, damage, configurePolicy } = require("./dome_policy");
const P10 = process.argv.includes("--p10");
const v2 = require("./policy_v2");
configurePolicy({ p10: P10 });
const validator = new TeamValidator("gen3ou");
const lines = require("node:readline").createInterface({
  input: process.stdin,
});
let sets;
let expanded = false;
let opponents = [];

// Separate unscored lead positions. Suggestions never enter the search.
function advice(name, foe) {
  const battle = new Battle({
    formatid: "gen3customgame",
    seed: [1, 2, 3, 4],
    p1: { name: "p1", team: [structuredClone(sets[name])] },
    p2: { name: "p2", team: [structuredClone(sets[foe])] },
  });
  const answer = suggest(battle.sides[0]);
  if (!battle.sides[0].choose(answer.choice)) throw Error("Illegal suggestion");
  battle.destroy();
  return answer.reason;
}

function power(name, move, foe, status) {
  const m = dex.moves.get(move);
  const target = dex.species.get(foe);
  if (P10 && v2.moveImmune(dex, m, { species: target, status })) return 0;
  if (
    !dex.getImmunity(m.type, target) ||
    (foe === "Flygon" && m.type === "Ground")
  )
    return 0;
  const stab = dex.species.get(name).types.includes(m.type) ? 1.5 : 1;
  return (
    m.basePower *
    stab *
    (m.accuracy === true ? 1 : m.accuracy / 100) *
    2 ** dex.getEffectiveness(m.type, target)
  );
}

function pick(trio, foes) {
  function score(name) {
    return foes.reduce(
      (s, foe) =>
        s + Math.max(...sets[name].moves.map((m) => power(name, m, foe))),
      0,
    );
  }
  return [...trio].sort((a, b) => score(b) - score(a)).slice(0, 2);
}

function action(side) {
  const request = side.activeRequest;
  if (!request || request.wait) return "";
  if (request.forceSwitch) return "switch 2";
  const moves = request.active[0].moves;
  const name = side.active[0].species.name;
  const foe = side.foe.active[0].species.name;
  const scores = moves.map((m) =>
    m.disabled ? -1 : power(name, m.id, foe, side.foe.active[0].status),
  );
  return "move " + (1 + scores.indexOf(Math.max(...scores)));
}

function towerAction(side, policy) {
  if (expanded && side.activeRequest?.active && !side.activeRequest.wait) {
    const me = side.active[0],
      foe = side.foe.active[0],
      options = side.activeRequest.active[0].moves;
    const slot = (id) => options.findIndex((m) => m.id === id && !m.disabled);
    const move = (id) => "move " + (slot(id) + 1);
    if (slot("transform") >= 0) return move("transform");
    if (
      slot("spore") >= 0 &&
      !foe.status &&
      (!P10 || v2.canInflictStatus(dex, dex.moves.get("spore"), foe))
    )
      return move("spore");
    if (slot("counter") >= 0 || slot("mirrorcoat") >= 0) {
      const phys =
        foe.lastMove?.category === "Physical" ||
        (!foe.lastMove &&
          foe.species.baseStats.atk >= foe.species.baseStats.spa);
      const id = phys ? "counter" : "mirrorcoat";
      if (slot(id) >= 0) return move(id);
      return move(phys ? "mirrorcoat" : "counter");
    }
    if (
      (policy === "tactical" ||
        (P10 && ["tactical-safe", "tactical-bold"].includes(policy))) &&
      !side.battle.field.weather &&
      me.hp > me.maxhp * 0.75
    ) {
      for (const [id, types] of [
        ["sandstorm", ["Rock", "Ground", "Steel"]],
        ["hail", ["Ice"]],
      ]) {
        if (
          slot(id) >= 0 &&
          me.species.types.some((t) => types.includes(t)) &&
          !foe.species.types.some((t) => types.includes(t))
        )
          return move(id);
      }
    }
  }
  if (
    policy === "tactical" ||
    (P10 && ["tactical-safe", "tactical-bold"].includes(policy))
  )
    return tactical(side, policy);
  const req = side.activeRequest;
  if (!req || req.wait) return "";
  if (req.forceSwitch) {
    const i = side.pokemon.findIndex((p) => !p.fainted && !p.isActive);
    if (i < 0) throw Error("No replacement");
    return "switch " + (1 + i);
  }
  if (policy === "power") return action(side);
  if (policy !== "damage") throw Error("Unknown player");
  const scores = req.active[0].moves.map((m) =>
    m.disabled
      ? -1
      : damage(
          side.battle,
          side.active[0],
          side.foe.active[0],
          side.battle.dex.moves.get(m.id),
        ),
  );
  return "move " + (1 + scores.indexOf(Math.max(...scores)));
}

function play({ team, foe, seed, flip, policy, duel, custom, opponent }) {
  const rival = opponent === undefined ? null : opponents[opponent];
  if (opponent !== undefined && !rival) throw Error("Missing archive opponent");
  const pairs = duel
    ? team.length === 1
      ? [team, foe.slice(0, 1)]
      : [pick(team, foe).slice(0, 1), pick(foe, team).slice(0, 1)]
    : policy
      ? [team, foe]
      : [pick(team, foe), pick(foe, team)];
  const player = (i) => ({
    name: "p" + (i + 1),
    team: structuredClone(
      i === flip && custom
        ? custom
        : rival
          ? rival.custom
          : pairs[i ^ flip].map((n, j) =>
              custom
                ? {
                    ...sets[n],
                    item: ["Leftovers", "Lum Berry", "Sitrus Berry"][j],
                  }
                : sets[n],
            ),
    ),
  });
  const battle = new Battle({
    formatid: "gen3customgame",
    seed,
    p1: player(0),
    p2: player(1),
  });
  const actions = [];
  while (!battle.ended) {
    if (battle.turn > 100 && expanded) break;
    if (battle.turn > 100 || actions.length > 210) throw Error("Turn limit");
    const choices = battle.sides.map((side, i) =>
      policy
        ? towerAction(side, i === flip ? policy : (rival?.policy ?? "tactical"))
        : action(side),
    );
    actions.push(choices);
    for (const [i, choice] of choices.entries()) {
      if (choice && !battle.sides[i].choose(choice))
        throw Error(
          "Illegal choice " +
            choice +
            " " +
            battle.sides[i].choice.error +
            " " +
            seed +
            " " +
            JSON.stringify(pairs),
        );
    }
    if (!battle.allChoicesDone()) throw Error("Missing choice");
    battle.commitChoices();
  }
  const capped = !battle.ended;
  const winner = capped ? "" : battle.winner;
  const weather = battle.log
    .filter(
      (l) =>
        l.startsWith("|-weather|") &&
        !l.includes("upkeep") &&
        !l.includes("|none"),
    )
    .map((l) => l.split("|")[2]);
  battle.destroy();
  return {
    ...(policy ? { weather } : {}),
    ...(expanded ? { capped } : {}),
    pairs,
    actions,
    winner,
    win: Number(winner === (flip ? "p2" : "p1")),
  };
}

lines.on("line", (line) => {
  const msg = JSON.parse(line);
  if (msg.opponents) {
    opponents = msg.opponents;
    console.log(JSON.stringify(opponents.length));
  } else if (msg.race) {
    const results = msg.race.map((entry) =>
      entry.indices.map((i) => {
        const b = play({
          ...msg.games[i],
          team: entry.custom.map((s) => s.species),
          policy: entry.policy,
          custom: entry.custom,
        });
        return [
          b.win,
          b.capped,
          b.winner,
          b.actions
            .map((a) => a.map((v) => (v ? v[0] + v.slice(-1) : "-")).join(""))
            .join(","),
          b.weather,
        ];
      }),
    );
    console.log(JSON.stringify(results));
  } else if (msg.check) {
    const verifier = new TeamValidator({
      ...Dex.formats.get("gen3customgame"),
      name: "Emerald obtainable",
      ruleset: ["Obtainable", "Max Level = 50"],
    });
    const calc = new Battle({ formatid: "gen3customgame" });
    const verified = msg.check.map((set) => {
      const problems = verifier.validateTeam([structuredClone(set)]);
      if (problems) throw Error(problems.join(" / "));
      const stats = calc.spreadModify(
        dex.species.get(set.species).baseStats,
        set,
      );
      if (set.species === "Shedinja") stats.hp = 1;
      return stats;
    });
    console.log(JSON.stringify(verified));
  } else if (msg.emerald) {
    const catalog = require("./emerald_sets").build(
      process.argv[2],
      msg.root,
      msg.emerald,
    );
    const calc = new Battle({ formatid: "gen3customgame" });
    const details = {};
    for (const [name, set] of Object.entries(catalog.sets)) {
      const species = dex.species.get(name);
      details[name] = {
        num: species.num,
        base: species.baseStats,
        types: species.types,
        stats: calc.spreadModify(species.baseStats, set),
        moves: set.moves.map((id) => ({
          name: id,
          type: dex.moves.get(id).type,
        })),
      };
      if (name === "Shedinja") details[name].stats.hp = 1;
    }
    console.log(JSON.stringify({ ...catalog, details }));
  } else if (msg.expanded) {
    sets = msg.expanded;
    expanded = true;
    console.log(JSON.stringify(Object.keys(sets).length));
  } else if (msg.sets) {
    sets = msg.sets;
    for (const set of Object.values(sets)) {
      const problems = validator.validateTeam([structuredClone(set)]);
      if (problems) throw Error(problems.join("\n"));
    }
    const calc = new Battle({ formatid: "gen3customgame" });
    const details = {};
    for (const [name, set] of Object.entries(sets)) {
      const species = dex.species.get(name);
      details[name] = {
        num: species.num,
        types: species.types,
        base: species.baseStats,
        plus: dex.natures.get(set.nature).plus,
        minus: dex.natures.get(set.nature).minus,
        stats: calc.spreadModify(species.baseStats, set),
        advice: Object.fromEntries(
          Object.keys(sets).map((foe) => [foe, advice(name, foe)]),
        ),
        moves: set.moves.map((id) => {
          const m = dex.moves.get(id);
          return {
            name: m.name,
            type: m.type,
            category: m.category,
            bp: m.basePower,
            scores: Object.fromEntries(
              Object.keys(sets).map((foe) => [foe, power(name, id, foe)]),
            ),
          };
        }),
      };
    }
    console.log(JSON.stringify(details));
  } else console.log(JSON.stringify(msg.map(play)));
});
