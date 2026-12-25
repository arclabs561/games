"use strict";
// Reproduce the P98 controller through the tournament worker's local-player interface.
const player = require("./emerald_player");
exports.create = () => side => {
  side.battle.emeraldBar = true;
  return player.choose(side, {dynamicMoves: true, buildAware: true});
};
