"use strict";
// Lets a player that lives in another program choose commands. It is sent the lines our side
// would read on Pokemon Showdown and our own request, and nothing about the opponent beyond that.
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {spawn, execFileSync} = require("node:child_process");

// One player and the program behind it. Two of them, each with an environment of its own, can meet in one battle.
function open(env) {
let link = null;
// One server may decide for many workers at once, see kakuna_server.py.
// RIVAL_SERVER and RIVAL_PYTHON start another program that speaks the same way, one for each worker.
function join(hub) {
  const to = path.join(hub, process.pid + ".to"), from = path.join(hub, process.pid + ".from");
  execFileSync("mkfifo", ["-m", "600", to, from]);
  const door = fs.openSync(path.join(hub, "door"), "w");
  fs.writeSync(door, process.pid + "\n");
  fs.closeSync(door);
  // Each waits here for the server to open the other end.
  link = {out: fs.openSync(to, "w"), in: fs.openSync(from, "r"), log: path.join(hub, "log"), rest: ""};
}
function connect() {
  const home = env.KAKUNA_HOME;
  if (env.KAKUNA_HUB) return join(env.KAKUNA_HUB);
  if (!home) throw Error("Set KAKUNA_HOME to the folder that holds metamon-env and metamon-kakuna");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "outside-")), to = path.join(dir, "to"), from = path.join(dir, "from");
  execFileSync("mkfifo", ["-m", "600", to, from]);
  const log = fs.openSync(path.join(dir, "log"), "w");
  const python = env.RIVAL_PYTHON || path.join(home, "metamon-env/bin/python");
  const child = spawn(python, [env.RIVAL_SERVER || path.join(__dirname, "kakuna_server.py"), home, to, from, env.KAKUNA_DEVICE || "cpu"],
    {stdio: ["ignore", log, log], env});
  child.unref();
  link = {out: fs.openSync(to, "w"), in: fs.openSync(from, "r"), log: path.join(dir, "log"), rest: ""};
}
function ask(q) {
  if (!link) connect();
  fs.writeSync(link.out, JSON.stringify(q) + "\n");
  const buffer = Buffer.alloc(65536);
  while (!link.rest.includes("\n")) {
    const n = fs.readSync(link.in, buffer);
    if (!n) throw Error("The outside player stopped:\n" + fs.readFileSync(link.log, "utf8").slice(-3000));
    link.rest += buffer.toString("utf8", 0, n);
  }
  const [line, ...rest] = link.rest.split("\n");
  link.rest = rest.join("\n");
  const reply = JSON.parse(line);
  if (reply.error) throw Error(reply.error);
  return reply;
}
function player({seed, sample = true}) {
  let battle = null, read = 0;
  return side => {
    const b = side.battle, fresh = b !== battle;
    if (fresh) { battle = b; read = 0; }
    const lines = heard(b.log.slice(read), side.id, env.RIVAL_TIMES);
    read = b.log.length;
    const reply = ask({seat: side.id, start: fresh ? {gen: b.gen, me: side.id, foes: side.foe.pokemon.length, seed: seed >>> 0, team: side.pokemon.map(p => ({species: p.set.species || p.set.name, nature: p.set.nature, evs: p.set.evs || {}}))} : null,
      lines, request: side.activeRequest, sample});
    if (env.KAKUNA_TRACE) fs.appendFileSync(env.KAKUNA_TRACE, JSON.stringify({turn: b.turn, ...reply, lines}) + "\n");
    return reply.choice || "default";
  };
}
return {player, ask};
}
// What this side reads: its own exact health, and the opponent's as a percentage.
// `times` keeps the time that starts each update, for a player that splits a battle there.
function heard(lines, me, times) {
  const unheard = times ? /^\|(debug|request|inactive|raw)/ : /^\|(debug|t:|request|inactive|raw)/;
  const out = [];
  for (let i = 0; i < lines.length; i++) {
    let line = lines[i];
    if (line.startsWith("|split|")) {
      line = line.slice(7) === me ? lines[i + 1] : lines[i + 2];
      i += 2;
    }
    if (!line || unheard.test(line)) continue;
    const parts = line.split("|");
    if (parts[2] && /^p[12][a-c]?: /.test(parts[2]) && !parts[2].startsWith(me)) for (let k = 3; k < parts.length; k++) {
      const m = /^(\d+)\/(\d+)( .*)?$/.exec(parts[k]);
      if (m) {
        const share = Math.ceil(100 * m[1] / m[2]);
        parts[k] = (share === 100 && +m[1] < +m[2] ? 99 : share) + "/100" + (m[3] || "");
      }
    }
    out.push(parts.join("|"));
  }
  return out;
}
module.exports = {...open(process.env), open, heard};
