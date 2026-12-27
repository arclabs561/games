`module.exports = {act}`, where `act(state, notes)` returns the place in `state.actions` of the action it chooses. `notes` is an empty object
that lasts for the battle. Every amount of HP or damage is a share of the full HP of the Pokémon that loses it.

| Field | Meaning |
|---|---|
| `turn`, `forced` | turn number; `forced` is true when you must send in a replacement |
| `active`, `foeActive` | places of the two Pokémon in front, in `mine` and `foes`. A Pokémon keeps its place all battle, so `notes` can store facts about it by place |
| `mine[i]`, `foes[j]` | `hp`, `fainted`, `active` (in front now), `status` ("none", "burn", "paralysis", "sleep", "freeze", "poison", "badPoison"), `stats` (stages by name: attack, defense, specialAttack, specialDefense, speed, accuracy, evasion; absent means 0), `poisonTurns` (turns with "badPoison", which hurts more each turn), `sleepTurns` (turns asleep so far), `selfSleep` (it put itself to sleep), `decoy` (a decoy takes the hits for it), `seeded` (loses HP to the other side each turn), `confused`, `mustRest` (loses its next turn), `noRepeats` (cannot use a move twice in a row), `repeating` (has to repeat its last move), `yawning` (falls asleep after this turn unless it leaves), `wear` and `regains` (HP lost and regained at the end of each turn in front) |
| `canBoost`, `canHeal`, `actsAsleep` | only in `mine[i]`: whether one of its moves raises its own attack, heals it, or works while it is asleep. They say what it has and not how it is now: whether it is asleep is `status === "sleep"` |
| `types`, `base` | in every Pokémon of `mine` and `foes`: its types, a list such as `["Water", "Ground"]`, and its species' stats divided by 100: `hp`, `attack`, `defense`, `specialAttack`, `specialDefense`, `speed`. Everybody can look these up |
| `unseen` | opponents that have not appeared yet. `foes` holds only those seen |
| `give[i][j]` | damage your i does to foe j with its best move per turn, accuracy included. Moves that take two turns count half, and moves that make the user faint are left out |
| `take[i][j]` | damage foe j does to your i the same way, from its seen moves and a guess for unseen ones. Moves that make the user faint count here |
| `faster[i][j]` | 1 if your i is faster than foe j, 0 if slower, 0.5 if unclear |
| `foeMoves` | the active foe's likely moves against your active Pokémon, described like move actions but without `uses`, and with `known` |
| `myHazards`, `foeHazards` | layers that hurt or poison Pokémon coming in on that side |
| `myScreens`, `foeScreens` | what protects that side now: `physical`, `special`, `status`, each true or false |
| `habits` | counts of what this opponent chose: `leaves`, `attacks`, `boosts`, `heals`, `other`. Also `turnsIn` and `myTurnsIn`, turns since each side last came in |

An action is `{kind: "switch", to: i}` or `{kind: "move", ...}` with:
`type` (a word such as "Fire"), `power` (divided by 100), `attack` (true if it is meant to do damage), `damage`, `knockout` (chance, before accuracy), `accuracy`, `priority`, `physical`, `works` (false if it would do nothing as things stand), `heal`,
`healsLater` (at the end of the next turn), `sleepsUser` (it heals all and then sleeps for two turns), `cost` (HP it costs you), `spendsUser` (you faint), `inflicts` (a status, "confusion" or "none"), `inflictChance`, `flinch`, `myStats`, `foeStats`,
`statChance`, `wear` (damage each turn after), `wearHeals` (that damage heals you), `blocks` (nothing hits you this turn), `decoy` (makes one), `forcesOut` (the foe has to switch), `clearsStats` (all stages of both to 0), `trapsFoe` (it cannot switch), `hazard`, `clearsHazard`, `curesTeam` (statuses of all),
`screen` ("physical", "special" or "none"), `weather` (1 if it changes the weather), `stopsRepeats`, `forcesRepeat`, `stopsStatusMoves` (what the foe may choose in the next turns), `returns` (sends back "physical" or "special" damage, else "none"), `takesFoeAlong` (if you faint from its next hit), `onlyAsleep` (works only while the user sleeps), `sharesHP` (both get the mean of their HP), `waits` (hits only in the next turn), `rests` (you lose the next turn), `failsIfHit` (if the foe hits first),
`passesStats` (you switch and the next one gets your stages), `curesSelf`, `sleepsLater` (the foe sleeps after its next turn), `endsBoth` (both faint in three turns unless they leave), `guardsTeam` (stops statuses),
`repeats` (same as your last move; in `foeMoves`, the foe's), `uses` (left).

Your own move actions also have `lastUsed` (the Pokémon in front used it on its latest turn since it came in; false if that
turn it could not move) and `lastFailed` (that use visibly did nothing: it failed, missed or was blocked).

Your own move actions also have `against`: `against[j]` is what `damage` would be if foe `j` were in front now, so
`against[foeActive]` equals `damage`. It is 0 for a fainted foe, and also where the move does no damage to that foe.
Use it for the foe that may switch in. `unseen` foes have no place in it. Switches and `foeMoves` have no `against`.

"none" is a word, and every word counts as true in an `if`. Write `a.screen !== "none"`, not `a.screen`. The check finds this.

Damage numbers already include types, stats, stages, weather, items, abilities and what earlier hits showed about the opponent. Trust them
and do not rebuild them.
