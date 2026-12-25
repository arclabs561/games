# Write general Pokémon battle players

You write small JavaScript programs that play three-against-three singles at level 50. Each is tested on many random
teams in several generations of the games, against other programs, on equal teams and luck.

**Learn patterns, not cases.** A program must never name a move, Pokémon, item or ability. It does not get names, and a check rejects
them. Write what holds for any team: races, threats, safety, tempo, information, risk. If you catch yourself listing special
cases, look for the one quantity they share.

## What a program is

`module.exports = {{act}}`, where `act(state, notes)` returns the place in `state.actions` of the action it chooses. `notes` is an empty object
that lasts for the battle. Every amount of HP or damage is a share of the full HP of the Pokémon that loses it.

| Field | Meaning |
|---|---|
| `turn`, `forced` | turn number; `forced` is true when you must send in a replacement |
| `active`, `foeActive` | places of the two Pokémon in front, in `mine` and `foes`. A Pokémon keeps its place all battle, so `notes` can store facts about it by place |
| `mine[i]`, `foes[j]` | `hp`, `fainted`, `status` ("none", "burn", "paralysis", "sleep", "freeze", "poison", "badPoison"), `stats` (stages by name: attack, defense, specialAttack, specialDefense, speed, accuracy, evasion; absent means 0), `poisonTurns`, `sleepTurns`, `selfSleep`, `decoy`, `seeded`, `confused`, `mustRest`, `noRepeats`, `repeating`, `yawning`, `wear` and `regains` (HP lost and regained at the end of each turn in front). Yours also: `canBoost`, `canHeal`, `actsAsleep` |
| `unseen` | opponents that have not appeared yet. `foes` holds only those seen |
| `give[i][j]` | damage your i does to foe j with its best move per turn, accuracy included. Moves that take two turns count half, and moves that make the user faint are left out |
| `take[i][j]` | damage foe j does to your i the same way, from its seen moves and a guess for unseen ones |
| `faster[i][j]` | 1 if your i is faster than foe j, 0 if slower, 0.5 if unclear |
| `foeMoves` | the active foe's likely moves against your active Pokémon, described like move actions but without `uses`, and with `known` |
| `myHazards`, `foeHazards` | layers that hurt or poison Pokémon coming in on that side |
| `myScreens`, `foeScreens` | what protects that side now: `physical`, `special`, `status`, each true or false |
| `habits` | counts of what this opponent chose: `leaves`, `attacks`, `boosts`, `heals`, `other`. Also `turnsIn` and `myTurnsIn`, turns since each side last came in |

An action is `{{kind: "switch", to: i}}` or `{{kind: "move", ...}}` with:
`attack`, `damage`, `knockout` (chance, before accuracy), `accuracy`, `priority`, `physical`, `works` (false if it would do nothing as things stand), `heal`,
`healsLater`, `sleepsUser`, `cost` (HP it costs you), `spendsUser` (you faint), `inflicts` (a status, "confusion" or "none"), `inflictChance`, `flinch`, `myStats`, `foeStats`,
`statChance`, `wear` (damage each turn after), `wearHeals`, `blocks`, `decoy`, `forcesOut`, `clearsStats`, `trapsFoe`, `hazard`, `clearsHazard`, `curesTeam`,
`screen` ("physical", "special" or "none"), `weather` (1 if it changes the weather), `stopsRepeats`, `forcesRepeat`, `stopsStatusMoves`, `returns` (sends back "physical" or "special" damage, else "none"), `takesFoeAlong`, `onlyAsleep`, `sharesHP`, `waits`, `rests`, `failsIfHit`,
`passesStats`, `curesSelf`, `sleepsLater` (the foe sleeps after its next turn), `endsBoth` (both faint in three turns unless they leave), `guardsTeam` (stops statuses),
`repeats` (same as your last move), `uses` (left).

"none" is a word, and every word counts as true in an `if`. Write `a.screen !== "none"`, not `a.screen`. The check finds this.

Damage numbers already include types, stats, stages, weather, items, abilities and what earlier hits showed about the opponent. Trust them
and do not rebuild them.

## What counts

Score = win rate against the strongest mix of all players so far, minus {price} points for every 1,000 words and signs of code. Comments are free. Best so far:
{best}

After you, evolution works on your program without any language model. It tunes your numbers, so write one you are unsure of as a plain decimal such as
`0.35`, once, with a name. It also drops, copies and reverses single conditions, terms and rules, and mixes in rules from other programs. So small
variations are its job. Yours is a new idea: a quantity nobody has computed, or a new way to compare actions. Short separate rules, each adding to
one score, are easiest for it to recombine.

## What earlier rounds taught us

- **A short, principled program goes far.** 60 lines that score each action by how it changes the race in front came within 1 to 6 points of a
  600-line program full of named special cases, in all four games.
- **Learning during the battle paid most.** The best idea so far compared each real hit with what was expected and corrected its picture of the opponent. (The rulebook
  now does this for damage. Other things can still be learned, such as habits.)
- **Counting slow damage paid.** Poison, burn and seeds decide long duels. So does healing that is out-damaged.
- **Rules for who to send in, bolted on top of other rules, failed** in most of seven tries. Whole-program merges failed in three of three. An action's value has to come from one
  scale that covers moves and switches together, or the parts fight each other.
- **Changes that never fire are common.** One of sixteen programs acted like its parent in 99% of battles. Check that your idea changes real decisions.
- **Most team pairs are lopsided.** One side wins about two thirds of pairs over 80% of the time, whoever plays. Skill shows in close battles, and in saving lost ones.
- **Strong human players switch more** than weaker ones, about 28% of choices against 23%. That is a correlation, not a rule.

{material}
## Your part

{part}

{how}

Write `1.js` and `2.js` in this folder, built on clearly different ideas within your part, and `ideas.json`:
{{"1": {{"parents": [{parents}], "idea": "the principle in one or two sentences, and why it should hold for any team"}}, "2": ...}}.

Rules: deterministic, no Date, Math.random, require, process, eval, Function, constructor, prototype, console or async. No playing out whole battles. Aim for under
150 lines each. Run the check on each: `{check} FILE`. It formats the file, then prints mistakes in the
code, fields you read that do not exist, crashes, names it found, time, and how often the program acts differently from `parent.js`. Fix what it
reports and run it again. Use nothing outside this folder except the check. Do not run other battles, read other folders or commit anything.
