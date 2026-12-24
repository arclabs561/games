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
