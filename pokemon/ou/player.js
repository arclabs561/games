"use strict";
// The Gen 3 OU player as a player for battles run in Pokemon Showdown: a `localPlayers` file for
// tournament_worker.js. The network runs in serve.py. It is sent the lines our side would read on
// Pokemon Showdown, our own request and our own team, and nothing else about the battle.
//
// OU_NET is the saved network. OU_PYTHON is a Python with PyTorch and NumPy; without it uv makes one.
const fs = require("node:fs"), os = require("node:os"), path = require("node:path");
const {spawn, execFileSync} = require("node:child_process");
const {heard} = require("../outside_player");

let link = null;
function connect() {
  const net = process.env.OU_NET;
  if (!net) throw Error("Set OU_NET to a network saved by pokemon.ou.train");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ou-")), to = path.join(dir, "to"), from = path.join(dir, "from");
  execFileSync("mkfifo", ["-m", "600", to, from]);
  const log = fs.openSync(path.join(dir, "log"), "w"), root = path.join(__dirname, "../..");
  const python = process.env.OU_PYTHON ? [process.env.OU_PYTHON]
    : ["uv", "run", "--no-project", "--python", "3.12", "--with", "torch==2.9.1", "--with", "numpy", "python"];
  execFileSync(python[0], ["--version"], {stdio: "ignore"});  // or the reason would only be in the log
  // The shell opens the pipes, and they close when the server ends. If the server opened them itself and
  // died before that, we would wait forever. -P keeps out a `pokemon` package in the current folder.
  const start = 'exec 3<"$1" 4>"$2"; shift 2; exec "$@"';
  const child = spawn("/bin/sh", ["-c", start, "sh", to, from, ...python, "-P", "-m", "pokemon.ou.serve", path.resolve(net), "/dev/fd/3", "/dev/fd/4"],
    {stdio: ["ignore", log, log], env: {...process.env, PYTHONPATH: root}});
  child.unref();
  link = {out: fs.openSync(to, "w"), in: fs.openSync(from, "r"), log: path.join(dir, "log"), rest: ""};
}
function stopped() { return Error("The player stopped:\n" + fs.readFileSync(link.log, "utf8").slice(-3000)); }
function ask(q) {
  if (!link) connect();
  try { fs.writeSync(link.out, JSON.stringify(q) + "\n"); } catch (e) { throw e.code === "EPIPE" ? stopped() : e; }
  const buffer = Buffer.alloc(65536);
  while (!link.rest.includes("\n")) {
    const n = fs.readSync(link.in, buffer);
    if (!n) throw stopped();
    link.rest += buffer.toString("utf8", 0, n);
  }
  const [line, ...rest] = link.rest.split("\n");
  link.rest = rest.join("\n");
  const reply = JSON.parse(line);
  if (reply.error) throw Error(reply.error);
  return reply;
}
// The team this side entered, packed, as the battle itself recorded it. The request does not show
// natures, EVs or IVs, and the network was trained knowing its own.
function entered(battle, me) {
  const start = `>player ${me} `;
  const line = battle.inputLog.find(x => x.startsWith(start));
  return JSON.parse(line.slice(start.length)).team;
}
// Some lines go to one side only and are not in the log: the error that rejects a trapped switch,
// and the notice that our Pokemon has no move left and will Struggle. They are collected from the
// first time this side is asked, one list for each message. Requests are read off the side instead.
function listen(battle, me) {
  const heard = [], send = battle.send;
  battle.send = (type, data) => {
    if (type === "sideupdate") {
      const [to, ...lines] = data.split("\n");
      if (to === me && !lines[0].startsWith("|request|")) heard.push(lines);
    }
    return send.call(battle, type, data);
  };
  return heard;
}
// What to send for each choice of one seat: the writes it was sent since its last one. The last
// write is the public lines and our request.
function watcher(seed) {
  let battle = null, read = 0, aside = [];
  return side => {
    const b = side.battle, fresh = b !== battle;
    if (fresh) { battle = b; read = 0; aside = listen(b, side.id); }
    const lines = heard(b.log.slice(read), side.id), request = "|request|" + JSON.stringify(side.activeRequest);
    read = b.log.length;
    return {seat: side.id, start: fresh ? {name: side.name, team: entered(b, side.id), seed: seed >>> 0} : null,
      writes: [...aside.splice(0), [...lines, request]]};
  };
}
function seat({seed, sample = true}) {
  const look = watcher(seed);
  return (side, more) => ask({...look(side), sample, ...more});
}
// `tell`, if given, is called with every reply, which then has the odds of each command too.
function create({seed, sample = true, tell}) {
  const choose = seat({seed, sample});
  return side => {
    if (side.battle.gen !== 3) throw Error("This player only knows Generation 3");
    // It was trained without team preview, so where a format has one the order stands.
    if (side.activeRequest.teamPreview) return "default";
    const reply = choose(side, tell && {odds: true});
    if (tell) tell(reply);
    return reply.choice;
  };
}
module.exports = {ask, create, seat, watcher};
