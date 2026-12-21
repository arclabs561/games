// Optional local transport shortcut for the pinned, synchronous simulator.
"use strict";
const { execFileSync } = require("node:child_process");
const path = require("node:path");

const COMMIT = "5b88c476113d51a939bddbcd00b5cd182a5d8058";
const EMITTER = 'emitRequest(update = this.activeRequest, updatedRequest = false) {\n    if (updatedRequest) this.activeRequest.update = true;\n    this.battle.send("sideupdate", `${this.id}\n|request|${JSON.stringify(update)}`);\n    this.activeRequest = update;\n  }';
const NOOP = "() => {\n    }";

function replacement(original) {
  if (original.toString() !== EMITTER)
    throw Error("Unexpected pinned request emitter");
  return function emitRequest(update = this.activeRequest, updatedRequest = false) {
    if (Function.prototype.toString.call(this.battle.send) !== NOOP)
      return original.call(this, update, updatedRequest);
    if (updatedRequest) this.activeRequest.update = true;
    this.activeRequest = update;
  };
}

function install(simPath) {
  const revision = execFileSync("git", ["rev-parse", "HEAD"], {
    cwd: simPath,
    encoding: "utf8",
  }).trim();
  if (revision !== COMMIT) throw Error("Unexpected simulator revision");
  const { Side } = require(path.resolve(simPath));
  Side.prototype.emitRequest = replacement(Side.prototype.emitRequest);
}

module.exports = { replacement, install };
if (require.main === module) {
  install(process.argv[2]);
  require("./dome.js");
}
