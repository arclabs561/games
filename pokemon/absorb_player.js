"use strict";
// The gen3 player, but it stops using a type the foe has been seen to absorb. It is a file of its
// own, loaded by path, because past studies check that the built-in list of players is unchanged.
exports.create = () => require("./tactical_retaliation").chooseSeen;
