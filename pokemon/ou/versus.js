"use strict";
// Plays the OU player against Kakuna in Pokemon Showdown's own Gen 3 OU format, one battle for each
// line of JSON it is sent. See versus.py, which also starts the Kakuna server that KAKUNA_HUB names.
//
//   node pokemon/ou/versus.js SHOWDOWN_DIR KAKUNA_CODE   (its folder, or a file like rivals/hand.js)
const path = require("node:path"), readline = require("node:readline");
const ou = require("./player");

const [showdown, code] = process.argv.slice(2).map(x => path.resolve(x));
const {Battle} = require(path.join(showdown, "dist/sim"));
const rival = (code, env) => code.endsWith(".js") ? x => require(code).player({...x, env}) : require(path.join(code, "outside_player")).open(env).player;
const second = rival(code, process.env);
// FIRST puts another outside player in place of the network: {code, env}.
const given = process.env.FIRST && JSON.parse(process.env.FIRST), other = given && rival(path.resolve(given.code), given.env);

function play({teams, seed, seat, luck, sample, rivalSample, trace}) {
  // The names do not say who is who.
  const b = new Battle({formatid: "gen3ou", seed, p1: {name: "p1", team: teams[0]}, p2: {name: "p2", team: teams[1]}});
  // Each of our decisions, with how much of the battle's log came before it.
  const seen = [], tell = trace && (r => seen.push({turn: b.turn, at: b.log.length, ...r}));
  const players = [other ? other({seed: luck[0], sample: rivalSample}) : ou.create({seed: luck[0], sample, tell}), second({seed: luck[1], sample: rivalSample})];
  if (seat) players.reverse();
  const refused = [0, 0], defaults = [0, 0];
  try {
    while (!b.ended) {
      const asked = b.sides.map(s => s.activeRequest && !s.activeRequest.wait);
      // Both choose before either choice is entered.
      const picks = b.sides.map((s, i) => asked[i] ? players[i](s) : null);
      b.sides.forEach((s, i) => {
        for (let tries = 0; picks[i] && !s.choose(picks[i]); tries++) {
          // Showdown says that a Pokemon is trapped only once a switch is refused.
          if (tries > 5) throw Error(`${picks[i]}: ${s.choice.error}`);
          refused[i]++;
          if (tries > 3) defaults[i]++;
          picks[i] = tries > 3 ? "default" : players[i](s);
        }
      });
      b.commitChoices();
    }
    if (seat) { refused.reverse(); defaults.reverse(); }
    return {won: b.winner ? +(b.winner === (seat ? "p2" : "p1")) : 0.5, turns: b.turn, refused, defaults,
      ...(trace && {decisions: seen, log: b.log, input: b.inputLog})};
  } finally { b.destroy(); }
}
readline.createInterface({input: process.stdin}).on("line", line => {
  let out;
  try { out = play(JSON.parse(line)); } catch (e) { out = {error: String(e.message).slice(0, 2000)}; }
  console.log(JSON.stringify(out));
}).on("close", () => process.exit());
