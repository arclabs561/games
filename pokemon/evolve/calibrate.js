"use strict";
// How well the rulebook's numbers predict what the simulator then does.
//   node calibrate.js SIMULATOR GENERATION BATTLES
// Both sides play race.js with a third of their choices at random, so unusual moves are tried too.
const path = require("node:path");
const { Battle, Dex, Teams } = require(process.argv[2]);
const { load, player } = require("./view");
const gen = Number(process.argv[3]),
  battles = Number(process.argv[4]);
const race = load(path.join(__dirname, "general/race.js"))().act;
const id = (x) => String(x).toLowerCase().replace(/[^a-z0-9]/g, "");
let state = 1;
const random = () => (state = (state * 48271) % 2147483647) / 2147483647;

const hits = [], // Actual damage over predicted damage, for hits that left the target standing.
  kills = [], // [predicted chance of a knockout, whether it came], for moves that hit.
  order = { plain: [0, 0], changed: [0, 0] }, // [wrong, all] when the rulebook was sure who is faster.
  status = { said: 0, failed: 0 }, // Status moves that it said would work.
  refused = { said: 0, worked: 0 }, // Status moves that it said would do nothing.
  duds = {},
  missed = {}, // Moves that it refused although they worked.
  odd = {}, // Attacks whose damage was more than a quarter off, by what was involved.
  places = new Set();

const team = (seed) =>
  Teams.getGenerator(`gen${gen}randombattle`, seed)
    .getTeam()
    .slice(0, 3)
    .map((m) => ({ ...m, name: "", level: 50, nature: m.nature || "Serious" }));

function study(b, from, made, hp) {
  // The public log hides exact HP, so read the private line that comes first after "|split|".
  const lines = b.log.slice(from).filter((x, i, all) => !(i > 1 && all[i - 2].startsWith("|split|")));
  const moves = [];
  let now = null;
  const swapped = new Set();
  for (const line of lines) {
    const f = line.split("|"),
      side = Number(f[2]?.[1]) - 1;
    if (f[1] === "switch" || f[1] === "drag") {
      swapped.add(side);
      hp.set(f[2], f[4].split("/").map(parseFloat));
    } else if (f[1] === "move" || f[1] === "cant") {
      now = { side, name: f[1] === "move" && !line.includes("[from]") ? id(f[3]) : "", crit: false, hurt: [], lines: [], stale: swapped.has(1 - side) };
      moves.push(now);
    } else if (now && f[1] === "-crit") now.crit = true;
    else if (["-damage", "-heal", "-sethp"].includes(f[1])) {
      const [left] = f[3].split("/").map(parseFloat),
        old = hp.get(f[2]);
      if (now && f[1] === "-damage" && side === 1 - now.side && f.length < 5 && old) now.hurt.push([(old[0] - left) / old[1], left]);
      if (old) old[0] = left;
    }
    // A stage change of 0 means that the stat was already at its limit.
    if (now && (f[1][0] === "-" || f[1] === "switch" || f[1] === "drag") && f[4] !== "0") now.lines.push(f[1]);
    if (f[1] === "move" && line.includes("[from]")) moves[moves.length - 2]?.lines.push("called");
  }
  for (const m of moves) {
    const mine = made[m.side];
    if (!mine || m.stale || !m.name || mine.a.kind !== "move" || mine.move !== m.name) continue;
    const move = Dex.mod(`gen${gen}`).moves.get(m.name);
    if (mine.a.attack) {
      if (m.hurt.length !== 1 || mine.a.damage <= 0 || move.multihit || move.damage) continue;
      if (m.hurt[0][1] > 0 && !m.crit) {
        const ratio = m.hurt[0][0] / mine.a.damage;
        hits.push(ratio);
        if (Math.abs(ratio - 1) > 0.25) for (const x of [m.name, mine.with, mine.against]) (odd[x] ||= []).push(+ratio.toFixed(2));
      }
      kills.push([mine.a.knockout, m.hurt[0][1] === 0]);
    } else {
      const bad = ["-fail", "-immune", "-notarget"].some((x) => m.lines.includes(x)) || !m.lines.length;
      const kind = mine.a.works ? status : refused;
      if (m.lines.includes("-miss")) continue;
      kind.said++;
      if (mine.a.works && bad) {
        status.failed++;
        duds[m.name] = (duds[m.name] || 0) + 1;
      }
      if (!mine.a.works && !bad) {
        refused.worked++;
        missed[m.name] = (missed[m.name] || 0) + 1;
      }
    }
  }
  const [x, y] = moves;
  if (made.every((m) => m?.a.kind === "move") && x?.name && y?.name && x.side !== y.side && made[0].a.priority === made[1].a.priority) {
    const s = made[0].s,
      sure = s.faster[s.active][s.foeActive];
    if (sure !== 0.5) {
      const [p, q] = [s.mine[s.active], s.foes[s.foeActive]];
      const slot = order[p.stats.speed || q.stats.speed || p.status === "paralysis" || q.status === "paralysis" ? "changed" : "plain"];
      slot[0] += sure !== (x.side === 0 ? 1 : 0);
      slot[1]++;
    }
  }
}

for (let n = 1; n <= battles; n++) {
  const format = { ...Dex.formats.get(`gen${gen}customgame`), debug: false };
  const b = new Battle({ formatid: `gen${gen}customgame`, format, seed: [n, 2, 3, 4],
    p1: { name: "p1", team: team([n, 5, 6, 7]) }, p2: { name: "p2", team: team([n, 8, 9, 10]) } }); // prettier-ignore
  const last = [null, null],
    hp = new Map();
  const seats = [0, 1].map((i) =>
    player(() => ({
      act(s) {
        const k = random() < 0.35 ? Math.floor(random() * s.actions.length) : race(s);
        last[i] = { s, a: s.actions[k] };
        places.add(s.active);
        return k;
      },
    })),
  );
  let from = 0;
  while (!b.ended && b.turn <= 150) {
    const made = b.sides.map((side, i) => {
      last[i] = null;
      if (!side.activeRequest || side.activeRequest.wait) return null;
      const preview = side.activeRequest.teamPreview,
        pick = seats[i](side);
      if (!side.choose(pick)) side.choose("default");
      const slot = /^move (\d)/.exec(pick);
      return last[i] && !preview && { ...last[i], move: slot && side.activeRequest.active?.[0].moves[slot[1] - 1]?.id,
        with: `own ${side.active[0].item} ${side.active[0].ability}`, against: `foe ${side.foe.active[0].item} ${side.foe.active[0].ability}` };
    });
    b.commitChoices();
    study(b, from, made, hp);
    from = b.log.length;
  }
  b.destroy();
}
hits.sort((a, b) => a - b);
const at = (q) => +hits[Math.floor(q * (hits.length - 1))]?.toFixed(3);
const curve = [[0, 0.02], [0.02, 0.35], [0.35, 0.65], [0.65, 0.98], [0.98, 1.01]].map(([lo, hi]) => { // prettier-ignore
  const x = kills.filter(([p]) => p >= lo && p < hi);
  return { from: lo, to: hi, count: x.length, came: x.length ? +(x.filter((k) => k[1]).length / x.length).toFixed(3) : null };
});
console.log(JSON.stringify({
  gen, hits: hits.length, damage: { p10: at(0.1), median: at(0.5), p90: at(0.9), farOff: +(hits.filter((x) => Math.abs(x - 1) > 0.25).length / hits.length).toFixed(3) },
  knockouts: curve, order, status, refused, places: [...places].sort(),
  missed: Object.entries(missed).sort((a, b) => b[1] - a[1]).slice(0, 14),
  odd: Object.entries(odd).filter(([, x]) => x.length > 4).sort((a, b) => b[1].length - a[1].length).slice(0, 24).map(([k, x]) => [k, x.length, x.sort()[x.length >> 1]]),
  duds: Object.entries(duds).sort((a, b) => b[1] - a[1]).slice(0, 14),
})); // prettier-ignore
