# Battle Line at the table

These notes describe one deal of Reiner Knizia's [Battle Line](https://content.cmpl.org/bg/BattleLine.pdf)
(GMT Games, 2007). The page references follow that scan.

## Setup and turns (page 1)

Place nine flags between two players. Each player builds a formation on
their own side of each flag. Win immediately by taking three neighboring
flags or five anywhere. Stop even if more claims are available.

Cut for high card to choose the dealer. Shuffle the 60 Troops, one of
each value from 1 through 10 in each of six colors. Deal seven to each
player. Shuffle the ten Tactics separately. The nondealer starts. The
simulator labels that seat P0 and skips the cut.

1. Play one card face up. You may pass only if you have no legal Troop
   play. You may still play a legal Tactics card instead.
2. Claim any flags you can prove, one at a time. You may decline.
3. Refill from either nonempty pile. Play continues without draws when
   both run out. A pass leaves your hand alone. Scout handles its own draw.

In the advanced game (page 4), move step 2 to the start of your turn.
That gives the opponent a chance to disrupt a formation you just made.

## Formations and proof (pages 2–3)

A side holds three cards unless Mud applies. Order within a side does
not affect its rank. Compare rows from the top down.

| Formation | Requirement |
| --- | --- |
| Wedge | Consecutive values of one color |
| Phalanx | All values equal |
| Battalion Order | All colors equal |
| Skirmish Line | Consecutive values |
| Host | Anything else |

Within a row, higher total wins. On equal totals in the same row,
the side completed first wins. Runs never wrap from 10 to 1.

You need a full side to claim. If the opponent has empty slots, consider
every way to fill them with distinct Troops that have yet to appear
face up. Include Troops in your own hand. Ignore unplayed Tactics.
A possible tie favors you because you finished first. A possible loss
blocks the claim. Once claimed, the flag and its cards are frozen.

[The evaluator](../rules.py) searches categories in order. For a run it
checks each interval from high to low. Wild cards must cover every missing
value that no available Troop supplies. A color constraint restricts
that search to one color at a time. The tests compare this shortcut
with explicit completions on small pools.

## Tactics (pages 3–4)

Count every Tactics card played, even if later discarded. You can play
one when your count is at most your opponent's before the play.

| Card | Effect |
| --- | --- |
| Alexander or Darius | Fill a slot with any color and value. Each player can play only one Leader per deal. |
| Companion Cavalry | Fill a slot with an 8 of any color. |
| Shield Bearers | Fill a slot with a 1, 2 or 3 of any color. |
| Fog | Compare sums alone at this flag. |
| Mud | Both sides need four cards here. Apply the same patterns to all four. |
| Scout | Draw three times, choosing a pile each time. Put two cards from hand back on their respective piles, in your chosen order. |
| Redeploy | Move one of your cards from an open flag to another legal spot at a different open flag, or discard it. |
| Deserter | Discard one opposing card from an open flag. |
| Traitor | Take an opposing Troop from an open flag and put it in any free slot on your side of an open flag. |

Resolve wild cards for the strongest possible formation when comparing.
Fog and Mud sit outside the slots. The last four cards in the table go
to the public discard area after use. Cards discarded by their effects
also stay visible. Scout returns stay private.

## Simulator conventions

- Scout requires three draws. The last card returned to a pile is on top.
- If Mud leaves a flag, each overfull side keeps its strongest triple.
  On a tie, keep the first triple in placement order. Discard the rest
  face up. Use the latest placement among retained cards for timing.
- Two consecutive turns with only a forced pass and no claim leave the
  position unchanged. The match runner reports a stall. It reports the
  turn limit separately if agents keep declining actions for 200 turns.
  Neither outcome awards a win.
- For a series scored at the table, the winner earns five points and
  starts next. The loser earns one per captured flag. The CLI runs
  independent deals with fixed seats instead.

## What a player knows

The public log records who acted, the turn and the move. It omits
the routine end of claims. Draws and Scout returns show the pile alone.
Your view includes the cards you returned, in top-first order. When
your opponent draws one, it moves into your known opposing cards.
It leaves that list on public play. A private fact never removes a
Troop from the public proof pool.

During play, TypeScript's `preview()` returns one forecast per move.
Each lists your provable claims and the opposing claims available on
that resulting layout. A standard win can involve several flags.
Danger means the opponent has enough provable flags on this layout.
Their next play could still change it. Advanced claims wait until the
next turn, so a preview never declares an immediate advanced win.
No preview looks at draws. The other method, `recommend(name)`, asks
a built-in policy to choose from the same observation and legal moves.

The scan gives no explicit procedure for removing Mud from a full
four-card side, a short Scout draw or a forced-pass loop. The conventions
above are local decisions. A moved card takes its new placement time.
The tests cover these choices separately from the printed examples.

The third method, `plans()`, returns the projected layout for each
legal play and the [finishes available from hand](planner.md).
A private ceiling can be lower than the opponent's public ceiling.
Only the public ceiling can justify a claim.

During an advanced play decision, `replies()` adds [counterplay estimates](replies.md)
to the plan table. It uses only what the acting player can know. A
risk estimate cannot authorize a claim.
