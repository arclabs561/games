# What is a tournament, in any Pokémon game?

A strong team in Emerald's Battle Tower can be useless in Blue, which has no
Tower. To compare teams and players across games, each tournament here fills in
the same form. The form never mentions who enters.

| Field | What it fixes |
|---|---|
| `rules` | Simulator rules for the game, singles or doubles, level, turn limit |
| `teams` | Party size, whether trades are allowed, repeats, banned species |
| `opponents` | Where parties come from and what chooses their moves |
| `schedule` | Number of battles, how levels rise, healing, when a run ends |
| `information` | What a player may see |
| `score` | Wins before the first non-win, or share of matches won |

An entry is a team and a player. Change one and keep the other to see which
mattered. The fifteen definitions are in [`tournaments/`](../tournaments).

## Three formats

**Native** is the game's own challenge. Sapphire, Emerald and Platinum have a
Battle Tower. Blue and Gold have no such place, so theirs is the Pokémon League:
four Elite Four members and a champion.

**Climb** never runs out. Opponents start at level 30 against your level 50 and
gain one level after every win. The simulator accepts levels above 100, so there
is always a harder battle. Parties come from Pokémon Showdown's random-battle
sets, which exist for every generation, and one rule chooses their moves.

**Round robin** has every team play every other team from both seats.

Scores from different games are not averaged. A climb of 25 in Blue and one of 25
in Platinum met different Pokémon under different rules.

## Whose ranking is it?

Showdown's battle engine applies the rules. A player is a program that sees the
public state and returns a command. Change the program and the same three Pokémon
can win a different number of battles, so a list of best teams is a list for the
players that were tried.

Write g(p) for the expected lead of team A over team B when player p uses both.

**Lemma 1 (mixing players).** If g(p) ≥ d for every player p on a list, then
A leads by at least d for anyone who picks a player from that list at random
before each run, whatever the odds.

*Proof.* The expected lead is a weighted average of the g(p), with weights that
sum to 1. An average of numbers no smaller than d is no smaller than d. ∎

Choosing a new player on every turn is a different player and is not covered.

**Lemma 2 (one player speaks for a class).** Suppose that within some class of
players the lead never differs by more than r from one player to another. If one
member has g(p) > r, A leads for every member.

*Proof.* For any other member q, g(q) ≥ g(p) − r > 0. ∎

**Lemma 3 (a new player).** Draw a player from a population in which the lead has
mean m > 0 and variance v. The chance that A does not lead for that player is at
most v / (v + m²).

*Proof.* Let X = m − g(p), which has mean 0 and variance v. For any c ≥ 0,
g(p) ≤ 0 means X + c ≥ m + c, so by Markov's inequality its chance is at most
E[(X + c)²] / (m + c)² = (v + c²) / (m + c)². Take c = v / m. ∎

The bound in Lemma 3 cannot be improved without knowing more. If the lead is 0
for one player in five and 5 for the rest, then m = 4, v = 4, and the bound is
exactly 1/5.

The lemmas are exact, but m, v and r must be measured. We have five players,
three of them variations on two ideas. They are not a random sample of all
players, and a much stronger one could rank teams differently.

[P94](p94.md) measured them. In Emerald and Platinum every player preferred one
hand-written team to the other. The team our search found led with the simplest
player and lost that lead with the one that looks ahead. [P97](p97.md) let that
player choose the team.

## What can a player see and do?

Every player may use any legal command, including switching. Whether it does is
part of the player.

| Player | Switches by choice | Looks at |
|---|---|---|
| `estimate` | Never, only after a knockout | Own team, the opponent's species, HP, status and stat changes |
| `gen3` | When a knockout looks likely | The same, and attacks seen so far |
| `plan` | To set up safely or to escape | The same, and announced items and abilities |
| `search` | Tries every switch | The same, and guessed hidden sets drawn from public tables |
| `critic` | Tries every switch | The same as `search`, scored by [a trained judge](p96.md). Emerald only |
| `kakuna` | Whenever its model prefers to | Its own team and request, and the public lines Pokémon Showdown would show, over the whole battle |

Adding `~20` to a name replaces a fifth of its commands with random legal ones.

The new players still ignore some public information:

- what past damage and turn order say about the opponent's stats
- the trainer's name, which narrows the possible teams in a Tower
- how many turns a poison, weather or screen effect has left

An early version also ignored items and abilities after the game had named them.
Tests now compare what a player remembers with the true sets, and check that
changing hidden sets leaves the opening command alone. They do not check every
later turn.

## Practice

An entry pairs a complete ordered team with a player. For example, save
this as `match.json` and run
`python -m pokemon.practice match.json --deps DEPS --out report.json`
in the project environment.

```json
{
  "game": "emerald",
  "seed": 42,
  "repeats": 4,
  "entries": [
    {"team": "p80:1", "player": "plan"},
    {"team": "p80:1", "player": "gen3"},
    {"team": "p80:2", "player": "gen3"}
  ]
}
```

The number after `p80:` is the one-based position in the full list by
mean streak. Tied ranks still have separate positions. A team can also
be a [saved roster name](../tournaments/entries), a Showdown export
string or an array of sets with all six IVs and EVs. For a local file,
use `--team roster.txt` or `--team roster.json`. A Showdown export may omit
IVs and default to 31. Editing a guide entry preserves its recorded values.

The browser defaults to the same outside teams for all entries.
To play those teams from the CLI add `--against tower --against estimate
--against plan --window late`. In JSON set `"against": ["tower", "estimate", "plan"]`
and `"window": "late"`. Each repeat independently samples one Tower position
uniformly from 43 through 70. Use `all` for 1 through 70. The runner draws
a whole block of seven trainers and keeps the one at that position. Each
selected opposing program plays the same team against every entry, from
both seats. Count a repeat as one independent draw. The summary weights
programs equally. In this mode b starts after the last entry and indexes
the list of opposing programs. Omit both options for a round robin.

The browser offers seven entrant programs. The [table above](#what-can-a-player-see-and-do)
describes the four base programs. Random samples a command from the
available moves and switches. The two variants `estimate~20` and `plan~20`
sometimes substitute a random command. Search samples possible opponents
from a public generator. It gets no roster of submitted teams.

Each battle starts at full health with ordinary move PP. Both sides use
the same game, party size and level. The gallery runs Emerald singles
with three level 50 Pokémon. The CLI accepts `--game` blue, gold, sapphire,
emerald or platinum, `--size` 1–6 and `--level` 1–100. Use `gen3` only in
Sapphire or Emerald. Showdown checks each set for its generation with
trades allowed. This cannot establish that one save can supply every move
and item. The game’s [round robin](../tournaments) bans apply. Species
must be distinct. Tower games also require different held items unless
you choose `--repeat-items` or set `"repeatItems": true`.

In each report, `a` and `b` index entries from zero. Read the result string
two letters per seed, first with A on side one and then on side two.
From A's perspective, w means win, l loss, d draw and c turn limit.
A limit stops the battle after 1,000 turns. The matrix divides outright
wins by all battles. Each pair includes its first battle log and a count
of default commands after repeated rejections. Keep the seed, exact sets,
code hashes and simulator fingerprint when sharing a result.

To try a trusted local CommonJS player, use `--plugin mine=./my-player.cjs`
and `--player local:mine`. Export `create({seed, rules})`. It returns a
function of a Showdown side that chooses a command like `move 1` or
`switch 2`. Keep state inside the factory for reproducibility. A plugin
runs with your local permissions and can inspect hidden state. The
browser accepts only built-in players.

For a registered private mirror, run
`python -m pokemon.practice --enable-gallery "$HTTPS_ORIGIN" --deps "$DEPS"`
before rebuilding the editions. Supply the origin without a path.
The loopback gallery accepts one practice request at a time, for up to
12 entries and 256 battles, or eight battles with search. The simulator
has 80 seconds. Larger jobs can use the same request from the CLI.

## Ask for a particular kind of team

The team search takes a question as JSON. This asks for the best all-Water team
with at most one legendary Pokémon, judged by the two basic players:

```sh
uv run --locked --group pokemon python -m pokemon.tournament_teams emerald \
  --question '{"types":["Water"],"legendaries":1}' --name water \
  --deps "$deps" --out "$deps/teams"
```

| Constraint | Meaning |
|---|---|
| `include`, `exclude` | Species that must or may not appear |
| `types` | Every member needs at least one of these types |
| `distinct_types` | No two members share a type |
| `legendaries` | Most legendary or mythical members allowed |
| `most_stats` | Highest base stat total for one member |
| `judges` | Players whose results count |

A team is ranked by the worse of its results across the judges, each measured
against that judge's average. One set per species is considered, so the answer
can miss a better set of the same Pokémon.
