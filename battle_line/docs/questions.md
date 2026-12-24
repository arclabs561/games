# Can you win three flags in a row by playing at the other end of the table?

You own flag 2. Here are its neighbors, numbered from the left.

| Flag | You | Opponent |
| --- | --- | --- |
| 1 | Three 7s | Red 1, 2 |
| 3 | Three 8s | Red 4, 5 |

Red 6 is face up at flag 4. You hold red 3. Both sides of flag 9 are empty.
No Tactics are on the table. Under the standard rules, what can you claim?

**Nothing yet.** A Wedge (three consecutive cards of one color) beats
three of a kind. Only red 3 can make either opposing Wedge. You know
your opponent can't get both. You even know they can't get *one*.
But a claim must identify the flag and prove it from public cards.

**Play red 3 at flag 9.** Both proofs now work. Claim 1 and 3. You win.

This is turn 19 of [a legal deal](../puzzles.py). Try it with the
[two-rule player](short.md). It can build a red 3–7–8 flush from its
hand. Starting with any of those three cards looks equally good to it.
It wins because red 3 happens to come first in hand. Add “play the
highest card” as a tie-break and it misses the win. Every legal red 3
placement wins immediately. No other card does.

## How many flags can one reveal unlock?

**Six is the maximum with Troops alone.** Count newly provable flags
away from the placement, before taking any claims. On turn 37 of
[`six_claims()`](../puzzles.py), play red 3 at flag 9. The first six
flags go from zero legal claims to six. Taking the first three ends
the game. Here R, B, G, Y, O and P abbreviate the six colors.

| Flag | You | Opponent | What R3 would give them |
| --- | --- | --- | --- |
| 1 | B7 O7 P7 | R1 R2 | Wedge |
| 2 | B8 O8 P8 | R4 R5 | Wedge |
| 3 | G4 G6 G9 | G3 Y3 | Three of a kind |
| 4 | B3 O10 Y6 | B1 G2 | Straight |
| 5 | O3 B10 P6 | G1 Y2 | Straight |
| 6 | P3 Y10 B6 | Y1 B2 | Straight |

R6 is at flag 7. All five other 3s are in the table above.
On the last three flags the opponent can reach at most 13 without
a straight. You have 19 on each. The same missing card therefore
matters in three different ways.

**Why six?** To unlock k other flags, you already placed at least
3k cards. The opponent has taken at least 3k turns by now. They
could never have passed for lack of slots, since slots never reopen
and each of those k flags still has a vacancy on their side. Nor can
they have emptied their hand (see below). So they placed at least
3k cards into at most 27 − k spaces. Hence 4k ≤ 27.

## How many flags do you have to check together?

In [Boggle](../../boggle/README.md), CUP and CAKE each fit on the dice.
CUPCAKE needs two Cs, a P and a K from just three dice. Try the same
test with Wedges. Give each flag two ordinary Troops and a common
pool of available cards. Can you finish every flag with a different card?
Ignore turn order, wild cards and terrain.

| Red cards down | Possible red completions if 9 is unavailable |
| --- | --- |
| 1, 2 | 3 |
| 4, 5 | 3 or 6 |
| 7, 8 | 6 |

Pick any two rows and you can finish both. Pick all three and you can't.
Could the first failure require checking four flags?

**Three always suffice.** Connect each flag to every card that would
finish its Wedge. A flag has at most two choices. A card of rank x
can serve the pairs immediately below it, straddling it or immediately
above it. The straddling pair shares a card with each of the other two,
so at most two of these pairs can be on the table.

Every connected component is therefore a path or a cycle. Pair off
neighbors around a cycle or along a path starting at a card. All flags
get a card unless a path has a flag at each end, including an isolated
flag. Such a path has k flags and k − 1 choices between them. All are
one color. Count the cards already down too. That's 3k − 1 distinct
cards in a color with only ten ranks. Hence k ≤ 3.

[Exhaustive check](../results/puzzles.json) for one color, ignoring flag
order, covers 13,528 layouts. Each uses disjoint pairs at distance one
or two and every possible subset of unused ranks as the pool. Brute
force found 1,728 minimal failures of size one, 64 of size two, five of
size three and none larger. A wider pair fails on its own.

**How soon can two live flags conflict?** With only their four Troops
visible and all other Troops available, none of 9,642 ordered live
layouts conflict. With one additional visible Troop, 24 of 528,408 do.
For a shared sole out x the two pairs must sit immediately below and
above it. Both x − 3 and x + 3 must be absent. One blocker works only
if a deck boundary handles the other end. That leaves x = 3 or 8,
six colors and two orders. These counts weight layouts equally.
Players choose which cards to expose.

**With Tactics the answer jumps to eight, every other flag.** In
[`eight_claims()`](../puzzles.py) you play red 3 at flag 9 on turn 49.
Replace P7, P8 and G6 above with Alexander, Cavalry and Shields.
Use all five non-red colors to make five mixed 1–2 pairs across flags
4–8, cycling the color of the 2. Add B4 Y7 G10 and O5 P9 G8 on your
side. All five pairs still need red 3.

How did your opponent spend 24 turns? Sixteen cards make the pairs.
Four go to flag 9, including R6. Fog and Mud also go there, as
permitted by this simulator. Redeploy discards one of the four Troops.
Scout spends the last turn. Your three wild cards let the opponent
play four Tactics without getting more than one ahead. The code checks
that no flag is provable before the reveal. This is also the earliest
possible turn for eight remote proofs from a Troop play, since filling
eight sides takes at least 24 earlier turns of your own.

## Can a legal deal leave both players stuck?

In [Egyptian Ratscrew](../../egyptian_ratscrew/nine-cards.md) a nine-card
deal keeps going even if you win every slap. Battle Line has a different
constraint. Every non-pass spends a fresh hand card. Scout returns
unplayed cards. Even Traitor and Redeploy spend a Tactic. There can be
at most 70 non-pass plays. Can play stop without a winner even when
both players take every available claim?

**Yes, after turn 29.** Use the simulator's [standard rules](rules.md).
Here is the [replay](../results/puzzles.json), with flags numbered 1–9
here and 0–8 in the file.

- First player builds five weak mixed-color 1–3–5 formations on the odd flags.
- Second player takes the four even flags with 8–9–10 Wedges, then
  plays red 2 at flag 1 and Fog at flag 9. Draw Troops six times, then
  Tactics eight times, drawing Fog first.
- First player has seven Troops and nowhere to put them. Each weak
  formation can still be beaten on public evidence. Second player
  holds seven Tactics and has played one more than the first player,
  so cannot play another. Both must pass. The engine records a stall
  after those two passes. This is a simulator result, with no official
  scoring ruling assumed.

**Why no earlier turn?** Both hands still contain seven cards between
turns this early. Ten Tactics cannot fill both hands. Whoever holds a
Troop must have filled their side of every open flag to be stuck. They
also filled every flag they claimed. The other player owns at most
four, leaving at least five filled sides of at least three cards each.
A turn adds at most one card to your own sides. The first opportunity
for a fifteenth placement is turn 29.

With Troops alone a forced stall is impossible. Once blocked, a player
stays blocked because no slots reopen. To empty a hand a player would
have to play through at least 23 of the first 46 draws and then play
seven more cards, exceeding 27 slots. So both still have Troops. If
both are blocked, every open flag is full on both sides, and someone
can claim it, with completion order settling ties. All nine flags
cannot be owned without a winner.

## What would change how you play?

1. **How often is the biggest move somewhere else?** Among positions
   with exactly one winning card, count how often it must go outside
   the winning run. Separate forced results from deals where an
   opponent had to cooperate to reach the position.
2. **What should you remember when you put your hand down?** Compare
   tracking only missing Wedge cards with tracking every exposed card.
   On the same deals measure missed winning turns, then test delayed
   recall and time per move with people. Boggle's gap between a legal
   word and a word someone actually finds matters here too.
3. **When does the order of draws matter?** In Ratscrew two schedules
   give each player half the slaps yet space them 35 or 57 plays apart.
   Hold the number of Tactics draws fixed here. Change which turns you
   draw them on. Separate stalls from losses and record the first turn
   where a player cannot use a Tactic that would save a flag.
4. **Can a player force a freeze against resistance?** The replay proves
   existence with cooperative draws. Fix those decks and let either
   player deviate. Can the other still force a stall? Then restrict
   decisions to what the player could actually observe.

Run `python -m battle_line.puzzles` from the repository root to regenerate
the counts and deals. [Tests](../../tests/test_battle_line_short.py)
check every legal play in the opening position.
