"use strict";
// Plays many battles in step, so that one network from outside can decide for all of them at once: crowd.js SHOWDOWN OU_DIR
// A line asks {rules, turns, sample, keep, games: [{team, rival, seed, luck: [n, n]}]}. The reply has for each game what worker.js gives: won, turn, times that a choice was
// refused to the end, health left. The first `keep` games come with their public log.
const path = require("node:path"), readline = require("node:readline");
const {battles} = require("../match");
// So often a side may be refused before the simulator chooses for it, as in match.js.
const TRIES = 4;
// `watcher(luck)` tells what one side has been sent since it last chose, and `ask` takes a list of such questions, one for each side that has to choose.
function crowd(begin, {watcher, ask}, {rules, turns, sample = true, keep = 0, games}) {
  const all = games.map((g, n) => ({n, b: begin({rules, ...g}, false), look: g.luck.map(watcher), tries: [0, 0], slips: 0, end: null, log: null}));
  const waits = side => side.activeRequest && !side.activeRequest.wait && !side.isChoiceDone();
  const left = side => side.pokemon.reduce((sum, p) => sum + p.hp / p.maxhp, 0) / side.pokemon.length;
  for (let live = all; live.length; live = live.filter(x => !x.end)) {
    const asked = live.flatMap(x => x.b.sides.map((side, i) => ({x, side, i})).filter(a => waits(a.side)));
    if (!asked.length) throw Error("Battles go on and nobody has to choose");
    const replies = ask(asked.map(({x, side, i}) => ({...x.look[i](side), battle: String(x.n), sample})));
    replies.forEach((r, k) => {
      const {x, side, i} = asked[k];
      if (r.error) throw Error(`Battle ${x.n}, ${side.id}: ${r.error}`);
      // Whoever is refused knows more now, and is asked again in the next round.
      if (side.choose(r.choice)) x.tries[i] = 0;
      else if (++x.tries[i] >= TRIES) { side.choose("default"); x.tries[i] = 0; x.slips++; }
    });
    const over = [];
    for (const x of live) {
      const b = x.b;
      if (b.sides.some(waits)) continue;
      b.commitChoices();
      if (!b.ended && b.turn <= turns) continue;
      x.end = [b.winner === "p1" ? 1 : b.winner === "p2" ? 0 : 0.5, b.turn, x.slips, left(b.sides[0]) - left(b.sides[1])];
      if (x.n < keep) x.log = b.log.slice();
      over.push(...b.sides.map(s => ({battle: String(x.n), seat: s.id, over: true})));
      b.destroy();
    }
    // The network keeps something for each side until it hears that the battle is over.
    if (over.length) ask(over);
  }
  return {ok: all.map(x => x.end), logs: all.slice(0, keep).map(x => x.log)};
}
if (require.main === module) {
  const begin = battles(require(process.argv[2])), player = require(path.resolve(process.argv[3], "player.js"));
  readline.createInterface({input: process.stdin}).on("line", line => {
    let out;
    try { out = crowd(begin, player, JSON.parse(line)); } catch (e) { out = {error: String(e.message).slice(0, 2000)}; }
    process.stdout.write(JSON.stringify(out) + "\n");
  }).on("close", () => process.exit());
}
module.exports = {crowd};
