# What changed in the Pokémon player and team search

The newest entry comes first. Each one says what changed, what we learned and what it means for the next step. Where an entry links a plan, the plan holds the numbers and limits. [How the search works](evolve/README.md) explains the whole loop on one page.
"Points" are percentage points of win rate, and ± is one standard error.

## Where things stand

- **Goal:** players and teams that evolve against each other, and good teams for any player in any game.
- **Two loops.** `entities.py` begins at random: an entity is a player with a team, and tournaments decide who breeds ([guide](evolve/README.md)).
  `bank.py` improves two programs that we wrote ([guide](evolve/bank.md)). New work goes into the first.
- **Now:** teams that evolve with a trained network as a coach reach 49.1 ± 2.5% with a strong player against teams that people built, where average human teams have 47%. Without the coach they reach 36 to 40%.
  Players that Haiku changes in a long run are probably a little better than the ones they came from.
- **Open:** how to keep several line-ups alive in a run and whether that makes better teams, how to get teams of strong players past those of people, and how to find moves that are only good together.
- **Strongest player we can run:** Kakuna, a trained network. It won 62.9% where our hand-written planner won 52.9%.

## 31 December 2026

### A trained network as coach makes better teams

- Eight runs with the coach and eight of the same code and seeds without it. Kakuna, which neither coached nor chose anything, then played the 8 best teams of each run against 98 validation teams that people built, 3,136 battles.
- With the coach the teams win 49.1%, without it 36.5%: **+12.6 ± 4.1 points**, 3.06 errors where 2.4 were asked for before. Leaving out any one run gives +10.8 to +14.3. Shuffling the runs between the two groups gives as much in 0.5% of the cases.
- It is the first change by which evolved teams reach the level of average human teams (47%). That they are better is not shown.
- The true gain may be smaller: a test of this size mostly passes when luck helps. Runs with the coach differ much, from 40 to 59%.
- The teams do not have more support moves (1.5 a team, 3.1 without the coach), so that is not how it helps.
- Next: the coach goes into every run that seeks teams for a strong player, together with the hint below if whole runs confirm it.

### What people use is a good hint for changes of teams

- On 96 finished teams we changed one part of each Pokémon, once drawn evenly from all that is legal, once as often as people use it (Smogon's statistics). With Kakuna, 4,704 battles: unchanged 39.3%, by usage 37.3%, evenly 32.8%. Usage less even is +4.5 ± 1.2 points.
- So a change still costs a finished team a little, but a third as much. `usage=FILE` puts the hint into a run, where it fades to nothing by half time.
- Eight whole runs with it are under way.

### Looking ahead with four expected opponents helps a finished player

- The best evolved program looks one turn ahead and takes what is best on average over four programs that may sit opposite. Against Kakuna it wins 19.1% where it won 15.8% alone (+3.4 ± 0.8, 8,000 battles). It is 100 times slower, so it goes around the finished player and not into the run.

### A gain at home is a quarter as large against a strong stranger

- The best program of a run beats its first one by 14 points against programs of our own kind, and by 1.9 ± 0.8 points against Kakuna. In log-odds, 0.27 of the gain carries over (0.08 to 0.48).
- The practice battles do rank players in the right order. They overstate how much better one is.

### Support moves help a strong player's evolved teams a little, if at all

- We gave each Pokémon of 96 evolved teams that had no support move one in place of an attack, by a fixed rule. As a control, another set got a random attack there. Kakuna played each set against 98 validation teams, for the 12 runs the teams come from.
- With support moves the teams win 43.1%, as they were 39.3%: +3.8 ± 2.0 points. That is 1.9 errors, and 2.2 were asked for before, so it is not shown. A third of it comes from one of the 12 runs.
- A support move is better there than a random attack, by 7.0 ± 2.1 points. That is shown.
- A second strong network (`pokemon/ou`) saw less in them: +0.9 ± 1.6 points.
- Next: teams whose leader in practice uses such moves (next entry), so that evolution finds the ones that fit.

### A trained network can lead teams in practice

- With `trained=NET.pt` it leads both teams in 8 of the 16 practice battles of each team, and the best players of the run lead the others. It is nobody's parent and must not judge the teams afterwards.
- These are 384 battles in a generation of 48 teams. Played 128 at a time they take about 0.08 seconds each on a laptop. In 12 of 12 tries a battle ended the same way alone as among others.
- Whether teams get better by it was tested next, at the top of this day.

### Why the tests of Haiku's question showed nothing

- All eight used programs from generation 40 or later. There was nothing to find: of 305 edits, the tenth that did best in one half of the battles loses 0.3 points in the other half. Of 48 edits of early programs, the same tenth gains 2.5.
- So those versions of the question are not tested for gain, only for harm to programs that are already good. This corrects what the entries of 30 December suggest.
- Before a new test of this kind: check on battles that did not choose them whether the best edits gain anything there at all.

### Agreeing with a strong player does not order our better programs

- For 60 programs we counted how often they choose what the trained network finds likeliest. Among the weaker half, those that agree more win more (rank correlation +0.69). Among the stronger half they do not (-0.53, and +0.5 was asked for before), so this version is dropped.
- The stronger half is so close together that our battles can hardly rank it, so the test was weak there. The minus says nothing against agreeing.

## 30 December 2026

### Mating within a line-up does not keep several alive

- A line-up is the six species of a team. Runs end with one of them in nearly all teams, and a rare one used to mate outside itself most of the time. So we let teams mate only within their line-up (`within=1`).
- It made no difference to that: in all four runs without it and in the three finished runs with it, one line-up holds 43 to 47 of the 48 teams after 120 generations. By the rule from before this version is dropped, and strength was not measured.
- A fourth run stopped early (next entry), and could not have changed the verdict.
- Next to try is protecting which teams live on, and not who mates.

### Evolved teams have hardly any support moves

- The best teams of 12 runs have 1.6 ± 0.7 moves of 24 that do no damage. Human practice teams have 8.5 ± 0.2, and none of the 200 has fewer than 2.
- Human teams that lose theirs win only 36% against the originals with Kakuna (next but one entry). So this may be one reason why evolved teams do badly with strong players. It is not shown, since our own players may use such moves too badly for them to pay.

### A busy computer no longer ends a run

- One of eight runs stopped after generation 113 of 120. A worker had not said within 60 seconds what new programs choose, while the computer was very busy.
- A battle that is late got a second try with four times as long. Other questions did not, and a program whose check was late would even have been turned away as broken. We found no such case in the records of earlier runs.
- Now every question to a worker gets that second try, and an error keeps its words.
- Runs also left simulators behind: each look-up of the human teams started one that never stopped, so a run of 120 generations ended with about 175 of them and 7.7 GB of memory. They stop now once nothing uses them.

### A fault in how Kakuna judged teams

- With Kakuna on both sides, the two seats shared one memory of the opponents seen so far. Metamon copies it for each side, and our server did not, since 24 December.
- The server is mended, and the main comparisons were played again on validation teams. About three in ten battles got another winner, partly by other luck, but means of groups moved by about 3 points at most.
  The errors here hold the luck of the runs and of the foes, so they are larger than before:

  | Comparison | With the fault | Mended |
  | --- | --- | --- |
  | 128 less 16 practice battles, 20 generations each | +7.0 | +10.7 ± 2.8 |
  | the same in equal time | -0.7 | +2.0 ± 3.8 |
  | inborn values put right in finished teams | +5.1 | +3.0 ± 1.6 |

- On 101 human teams that nothing was ever chosen by, the first gain is +9.4 ± 3.4 points (44.9% to 54.3%). That is 2.7 errors where 2.57 were asked for, so it is confirmed, but narrowly. Five of six runs gained, by 7 to 22 points, and one did not.
- So more battles for each generation make better teams, at eight times the battles, and in equal time it is still open. For inborn values the sign is likely but not sure.
- The last three comparisons were played again as well (1,960 battles, validation teams):
  - Merged runs less single ones are +1.9 ± 3.3, and teams picked by a playoff less those picked by rating +1.5 ± 2.6. Neither is shown, as before.
  - Human teams with attacks in place of their support moves win 36.2 ± 3.6% against the originals. So support moves are worth something to Kakuna, which this finding had before too (30.1%).
- No battle is missing: the rows of all four rounds match their lists of planned battles, 18,526 in total.
- Not touched: Kakuna on one side only (its 62.9%), and everything that our own players measured.

### Whole runs with inborn values given: probably better, not shown

- Twelve runs in which teams have the best inborn values from the start ended 4.7 ± 3.4 points above twelve in which these evolve (39.3% against 34.5%, mended Kakuna, validation teams).
  The rule asked for 2.07 errors and this is 1.4. Giving them stays the default, since under these rules they cost nothing.
- Average human teams have 47.1% in the same battles, 7.9 ± 2.8 points more than the better of the two.

### Haiku does mend a program that is broken

- We switched off one important part in each of 8 good programs, worth 13 to 22 points, removed all traces of that, and asked Haiku the usual question. This tests the loop on gains that surely exist.
- An edit won back 9.2 ± 0.8 points on validation teams, a bit over half of the loss, and the best of three 78%. Undamaged programs gain -0.09 ± 0.09 by an edit.
  In 21 of 24 answers the text named the missing part, which was judged before the battles were looked at.
- The forecast ordered the edits much as the battles did (rank correlation 0.68), so good repairs are let through.
- So finding, mending and choosing work for large faults. In most of these the missing part could also be seen by reading the code.

### Small faults were hidden by the question, and a table of habits shows them

- Twelve parts that seemed worth 3 to 9 points were switched off in the same way. The programs lost 4.1 ± 1.3 points, and two edits each won back none of it: -0.15 ± 0.18. Only 4 of 24 answers named the missing part.
- Most of these programs switched too often. The question told how often, but not that good players do so less. It measured one choice at a time, and a habit that costs a little each time does not show there.
- So we gave a program and 8 good ones the same 1,070 recorded positions, and listed what it does more or less often than all 8. That needs no battles.
  The first lines point at the fault in 9 of 12 programs. A broken program gets 11.3 lines, its original 1.4. How many an original may get was not fixed before.
- With this table in the question an edit gains 1.6 ± 0.55 points more than without it, over the 12 faults (2.9 errors, 2.2 asked for before). 36% of the loss comes back, and 11 of 24 answers name the missing part.
- Seven of the 12 faults are of one kind, and they give nearly all of the gain.
- For 10 real programs of a long run, whose habits differ from those of the good ones, it is 0.26 ± 0.22 points with the table less without. That is not shown to help, and it does no visible harm.
  By the rule from before it is therefore in the question now, for changes and not for matings (`apart.py`). For 21 of 32 such late programs the table has nothing to say.
- For 12 programs that Haiku had just written from nothing it is 0.04 ± 0.40, beside the best rated of 24 such programs. So the table is proved for planted faults only, and nothing is claimed for real programs.

### Edits pay early in a run and hardly later

- An edit of a program written from nothing gains 0.9 ± 0.3 points on average over its parent, from 48 edits of 12 programs. An edit of 10 programs from late in a run gains 0.0 ± 0.2, from 40 edits.
  This was seen while testing something else, so a new test should confirm it.
- Asking four times and keeping the edit with the best forecast gains no more than one edit does: -0.2 ± 0.3 points early and 0.0 ± 0.2 late. The forecast can stop a bad edit, but it cannot choose among those of one program. Only battles can.

### Every player gains by looking ahead, so we need not evolve for it

- 12 players each played 240 validation battles alone and 240 with a look one turn ahead. All gained, 10.4 ± 1.4 points on average, and the differences between them are what luck gives.
- Those that are better alone are mostly better ahead too (rank correlation 0.74, and 0.7 was asked for before). So players evolve without it, at full speed, and it is put around whoever wins.

### Longer thinking and measured notes do not help Haiku to join programs

- High effort less low effort: -0.2 ± 0.3 points over 16 pairs of parents. Low writes a quarter of the words in a quarter of the time. The default stays, and low is the one to take when time or tokens are scarce.
- Notes with the measured worth of each part, less the same notes without: -0.5 ± 0.3. Not taken over.
- A small model on the laptop (Qwen3.5, 9 billion weights, 4 bits) could switch off 51 of 102 parts where Haiku managed 86. It is not good enough yet for writing players.

### Players from outside as coaches: not run

- Teams are led in practice by four players of one family, and coaches from outside should make them fit others too. By the rule from before a coach must be as strong as those four and judge teams otherwise.
  Three of four candidates are weaker, and the fourth judges just alike. So this version is put aside, and the idea waits for a player that is both.

### Many battles or many generations: level in the same time

- 20 generations with 128 practice battles a team take as long as 79 with 16. Kakuna won 0.7 ± 2.8 points less with the teams of the first, on validation teams, over six runs.
  So the number goes back to 16, as the rule from before says, and runs should be long. Neither is shown to be better: the truth may be about 5 points on either side.
- These are the numbers with the fault. Mended it is 2.0 ± 3.8 points more, still open.
- After 20 generations each, 128 battles stay ahead, by 10.7 ± 2.8 points mended. Whoever has time for few generations only should still take them.
- Not tried: 32 or 64 battles, and runs from the beginning.

### The teams of a run are chosen by new battles

- At the end of a run all living teams meet the same 100 human training teams, and `best.json` has them in that order. It takes a minute or two.
- The eight best by this win 1.3 ± 0.6 points more than the eight best by the run's own rating, on validation teams with our best new player, over 24 runs.
  That is just over the bar from before. In the 12 newer runs alone, which had no part in the idea, it is 1.2 ± 0.8.

### What makes Haiku write better programs

- One edit by Haiku loses 0.2 to 0.6 points on average, whatever the question says. That is from 16 programs, three edits each and 1,200 paired battles on validation teams per edit.
  Only choosing among several gains.
- Tried and not better: a stronger model, all checks written into the question, edits without effect sent back (0.25 ± 0.23 points worse), evidence added up over a whole run in place of single battles,
  and a task that asks for one idea with 60 lines of room for it. That last one made much bigger edits, and 14 of 48 were clearly worse and none clearly better.
- Tried and no worse: earlier changes told in one line each. They were a quarter of the question, so that stays.
- The costly choices that a question shows are exceptions. In all positions like them, none of the 14 kinds of better action gained clearly. No condition on a single fact, of 1,681 tried, held on battles that it was not found in.
  Three in four edits quote such a choice, and these lose 0.39 ± 0.12 points.

### Looking one turn ahead makes an evolved player much stronger

- Before each choice the best player of a long run tried its options in eight copies of the battle, where all that is hidden is replaced by guesses. It won 11.4 ± 2.7 points more over 600 battles on validation teams.
  In a second test with new teams and three other opponents it was 9.7 ± 2.4 points. The rule for that one was written before.
- In the copies the opponent plays like the player itself. Against rivals that do so more often the gain was larger:

  | Opponent | Chooses as our player does in | Gain |
  | --- | --- | --- |
  | `race.js` | 53% of positions | 4.6 ± 3.7 and 1.5 ± 3.5 |
  | best player of an earlier run | 68% | 10.4 ± 4.5 |
  | a first player | 71% | 14.2 ± 4.5 |
  | best player of the run before | 77% | 21.3 ± 4.2 |

- But a better guess about the opponent is not the way to more. With the very program of the opponent in the copies it won as much as before: -0.4 ± 1.6 points.
  Four more players as guesses, weighed by how well they foretold it, gave -1.9 ± 2.1. So we do not evolve a guesser, and what makes the gain differ between rivals is not known.
- It takes 70 to 80 ms for a choice, so it is not yet part of a run.

### Two ways to help Haiku join two programs, neither shown to help

- For 16 pairs of parents from a long run, Haiku joined each pair two times with each of four questions. Each of the 128 children then played the same 1,200 battles as its parents, on validation teams.
- Notes on what each part of a program does and why, passed on from parents to child: 0.40 ± 0.26 points more. That is 1.5 errors, and the rule from before asked for 2.5.
  A child with notes is more of a mixture: it chooses unlike its nearer parent in 5% of positions, where it was 0.4%. An answer is also twice as long, which alone could be the cause.
- A table of where the parents choose differently, and who was right: -0.06 ± 0.10 points. That form of it is dropped.
- With today's question a child is mostly a copy of the first parent. It wins 0.2 ± 0.4 points more than the mean of its parents.
- A plain rule without a model, which follows the second parent where recorded choices say that it does better, gains 0.7 ± 0.3 over the mean and 0.6 ± 0.4 over the parent that the records prefer. That was not enough for its rule either.

### Two in five parts of a program are clearly worth something

- For 32 programs Haiku named the parts, 221 in all, and wrote the smallest edit that switches each one off. We played 164 of the programs that this gave, 800 battles each on training teams.
- 65 parts are worth something by more than two errors, 96 cannot be told from nothing and 21 never change a choice. The typical part is worth 2.4 points, with an error of 2.1.
- No part does harm. The one that seemed to was level on 300 new pairs of teams, so cutting parts wins nothing.

### Parents that make up for each other cannot be told from saved battles

- For all pairs of 24 good programs we worked out how much a child would gain that takes the better kind of choice from each parent, from 37,204 positions in which every action had been measured.
- Two halves of the battles did not agree on which pairs are good: rank correlation -0.14 ± 0.16. So parents are still drawn by rating. Choices were only sorted into switch, attack and other.

### Numbers in a program, tuned by battles: no gain shown

- Programs have about 100 numbers that Haiku picked by hand. For the best player of a long run we tried 128 random changes of all its 99 numbers, each with its mirror image, in 102,400 battles.
- The tuned program won 0.8 ± 1.1 points more on validation teams. That is not shown.
- All numbers changed by a fifth at once hardly moved the result beyond luck. So this player does not hang on its exact numbers, and gains must come from what it does.
- One program only, and the best of its run. Early programs may differ.

### The question now explains the game

- It has how a turn, damage, chance, statuses and items work, and a table of all moves with what they do, without names. Before, 38 moves that did something special were not told apart, nor were the items that lock a move.
- A battle that is not over after 80 turns counts as half a win for both, which no program was told. A fifth of all battles in a run end so. Of 90 that were played on, 89 got a winner, half of them by turn 116.
- Below each costly choice stands what that kind of action was worth in all positions like it, and an edit is weighed by saved battles before it is handed in.
- With all of this an answer gains -0.09 ± 0.09 points, 0.07 ± 0.20 more than with the best question before. So it is no worse, and it is not shown to be better.
  Edits that change no choice are no longer sent back, as with that it was -0.27 ± 0.15.
- In eight versions of the question and with two models, the average single edit was not shown to gain. That speaks of these versions only: one edit at a time, by Haiku or Sonnet,
  to 16 programs from generation 40 or later of one run, when good edits had become rare. Programs from early in a run, several edits that belong together, and other ways to ask are not tried.

## 29 December 2026

### More battles for each team make better teams

- 128 practice battles for each team and generation in place of 16. Six runs that went on for 20 generations gained 7.0 ± 1.6 points more with it when Kakuna played
  their teams, on validation teams. All living teams gained, not only the eight that a run picks. It takes about 3.6 times as long. In the same time 16 battles did as well (30 December).
- Average human teams are still better: 46.6% with Kakuna, where these have 39.5%.
- These numbers have the fault of 30 December. Mended the gain is 10.7 ± 2.8 points.

### A gain of players that did not hold

- A run of 120 generations, with Haiku as the writer for 2.88 dollars, seemed to have made a player 6.1 ± 1.0 points better than its best first one. On 101 teams that nothing had been chosen by it was 2.3 ± 1.3,
  and the rule from before, three errors, was not met. It won more than half against each of the eight first players.
- So there are now three sets of human teams: one to practise with, one to choose by, and one that only confirms. Each look at the last is written down.

### Good programs were thrown away unseen

- New programs that chose like a parent in recorded positions of random play were dropped before any battle. Of 74 dropped ones, 57 choose otherwise in good play. Positions of good play now count too.

## 27 December 2026

### Good teams show who plays well

- With random teams there is little to decide. Sending in whoever makes the better trade of damage wins 52% against "use the strongest move" with random teams,
  66% with teams that people built and 72% with teams that a run had evolved. A second script gave 71% and 80% with the teams of two runs, and 56% with those of a third.
- So players are now judged with good teams. The exam with random teams gave the strong evolved player 57%.
- That exam was also lopsided. It had the same 40 pairs of teams from one side only, and a player got about 33% against itself. Each pair now meets twice, changed over.

### A player evolved from a random start

- Its rule: attack with the strongest move, leave when a teammate would hit much harder, sooner if much damage is coming, and send in the hardest hitter after a faint.
- The core was there in a random player, under a condition that was nearly always true. Mating freed it, a small change set how much harder is hard enough,
  and a last change made it watch the danger. No language model took part.
- Three other runs stayed at "use the strongest move".

### Teams keep getting better, players stop

- Two runs of 24 generations, the three teams that each run rates best, both sides led by the same player: against human teams with half of their members random they win
  5 and 10% at the beginning, 46 and 57% after 8 generations, 57 and 70% after 24. Against whole human teams 0, then 2 and 13%, then 5 and 18%.
- What they came to is close to what people play: Gengar, Tauros, Suicune, Raikou, Lapras and Rhydon in one run, Lapras, Snorlax, Zapdos, Blastoise and Suicune in the other,
  with Leftovers on some of them. Nobody named a Pokémon or an item to the loop.
- The three best-rated players won 64 and 68% against "use the strongest move" after 8 generations. One run then reached 78%, the other fell to 44%: its teams had become ten to thirteen species
  that heal, and its players learned to play those only. That run also had a player at 79% among its random starters, and lost it.
- In six runs with three seeds each, five found better players than "use the strongest move". With a branch of its own for whom to send in they won 71%, and without 64%.
  That is no proof with three seeds, and a second script agrees on both numbers and on the doubt.

### Changes to the loop

- The forecast of teams also looks at mean stats and the strength of attacks, and sixty teams with one change or more are made for each child. With three seeds there is no clear gain:
  6% against whole human teams instead of 2%, and 44% instead of 46% against half ones.
- Twelve children are made for each place, and a forecast from all battles so far chooses one. With random teams this showed no clear gain in two pairs of runs.
- Those twelve now all play differently. Before, about ten of them played exactly like somebody who was alive.
- A player has one branch for what to do and one for whom to send in after a faint. Of 240 random changes to "use the strongest move", 8 won 58 to 62% with this, and none without.
- Scoring faults are mended: teams in duels were dealt unevenly, slow workers counted as losses, and the luck control depended on results.

## 26 December 2026

### Small gains now stay, and we removed what was half finished

- **A new program leads if it gains more than its extra code costs.** Before, the gain had to be clear in one last check. All ten checks of the long run came out positive,
  and seven programs were thrown away. In a simulation where each edit is truly worth +0.2 or −0.2 points, the new rule gained 1.08 ± 0.06 points and the old one 0.24 ± 0.05.
  Later cycles offer to undo earlier edits, whole or in parts, so what came in by luck can go out again. The long run has not yet used this rule.
- **Undoing earlier edits had a fault**, which is fixed. A rare crash of one player now costs that contest and no longer ends the run.
- **A program that reads a field no position has is now an error.** Such a rule did nothing, and nobody was told.
- **Removed as unproven, not as refuted:** several leaders per player at once (worse than one leader in our simulations), evolving the settings of the look-ahead,
  letting it guess today's teams (no gain measured, with an error of 3 points), and a table that ranked edits before they played (no advantage in two tries).
- **Removed as finished:** the first loop, which bred whole programs (P126, P127), and the code of old studies. The search has about 2,800 lines less, and `bank.py` is the only loop.
  Commit 320a452 still has them.
- The check against Kakuna now includes the starting programs, in the same contests.

### Both players of the long run improved in the same cycle

- In cycle 4 of [P137](../experiments/plans/P137.md) the planner gained 2.0 ± 0.5 points and the short player 1.5 ± 0.4, each in 2,500 new contests.
  It was the first gain of the short player in this run. Of the eight attempts in the four cycles before, seven were rejected.
- Random edits supplied a copied rule in each winner, and a `min` turned into a `max` in the planner. No one asked for these.
- The language model supplied the ideas with a reason. In the planner: a rare chance to slow the foe does not make you faster, and a flinch or sleep stops the reply.
  In the short player: damage and healing at the end of a turn count in a duel, and leaving throws away raised stats but also sheds lowered ones.
  A model knows Pokémon from its training, so these ideas are not discoveries of evolution. What evolution did was to choose among them in battles.
- The battles confirmed each group of edits as a whole. They do not show that each idea in it is right.

### What the run found, and what we gave it

- **We gave it:** both starting programs, the facts a player can read (`rulebook.js` works out damage and effects), the way of scoring, and the advice in `edit.md`.
  Two edits that we put in by hand never got in, nor did parts cut from them.
- **It found:** the choice of edits. By signs of code, the planner is 97% as it was when this run started, 2% from the model and 1% from random edits.
  The short player is 93%, 6% and 1%. The planner it started with had already evolved in earlier runs.
- `python -m pokemon.evolve.ledger RUN` now shows who wrote each changed line of a leader, and counts edits we supply apart from the model's own.
  Applying the logged edits again gives the three winners of this run sign for sign, so the record is exact.
- New versions of the prompt show how strong people play. That is a hint from us. `PEOPLE` = 0 in a run's `settings.json` hides it, so a copy of the run can show what is found without it.
  The runs up to here did not have it.

### The model kept having the same ideas

- 121 different edits from the planner's conversations came down to about 43 ideas. It tried the real turn order 16 times, for −1.1 ± 0.3 points on average.
- The prompt now lists each idea once, with its mean gain, the number of tries, and the best and worst wording.
- The prompt also shows every field a player can read, with its type, its range and how often it is there. The table comes from real positions, so it cannot go out of date.

### Why edits rarely succeed

- Half of the model's edits change under 3.2% of battles. The 93 edits that changed under 10% gained about 0.03 points on average.
- Of the 16 that changed 10 to 30% of battles, 4 clearly gained (up to +1.0) and 4 clearly lost. Of the 12 that changed more, 11 clearly lost.
- The main cause is not weak ideas. Random edits had rewritten four lines of the planner in one winning bundle, and the model kept putting them back.
  Nothing told it that evolution had changed those lines on purpose. 44 of 138 model edits did this: 14 clearly lost and 1 clearly gained.
  The other 94 gave 6 clear gains and 2 clear losses.
- Trying one of the four lines, the real turn order, 11 times gave −1.27 ± 0.10 points together. Why the planner is better without it is not settled.
- Each line that evolution rewrote now carries a note with the original text, and the prompt lists the lines that evolution took out.
- Small real gains were thrown away. A program that is truly 0.5 points better passes the last check 23% of the time.
  The entry above changes that rule.
- Many small edits together do gain. Fifteen joined edits won 2.1 ± 0.4 points of health in new contests, and 24 whose own results were near zero won 1.4 ± 0.5.

### What strong people do

- The prompt now compares the program's choices with those of people in 8 situations.
  The table comes from 2.2 million recorded random battles of generations 1 to 4, for positions with 2 or 3 Pokémon left on both sides.
- Strong people switch more than weaker ones (17% against 11%) and attack less (58% against 64%). They heal and boost about equally often.
- Our planner switches in 9% of all positions, and in 1% when the foe is under half its HP. Strong people do so in 13%.
  This is a hint for the model. We have not tested whether more switching would win.

### A benchmark for the whole loop

- `bench.py` runs a version of the loop on saved cases and scores the result in battles that no run sees.
  Most cases hide one mistake in a good program and measure how much of the loss comes back.
- Many planted mistakes in the short player cost nothing we could measure, so they were replaced.
- The battles now include teams that people did well with. No run ever draws those teams.

### One Pokémon could stop the whole run

- The live test stopped with an error. One of the old hand-written players failed whenever Regigigas stood in a Platinum team.
  A random team with it would have ended the long run sooner or later.
- That player now handles it. A new test lets every Pokémon of all five games lead against each old player.
- The live test then passed from start to end with Haiku. On new battles the mended program won back 6.2 points. The mistake cost 5.6 in the same battles.

### The model now looks for mistakes before it proposes new ideas

- We reversed one sign in a good 70-line program, which cost it 7.1 ± 1.8 points. The comment above that line still said what it should do.
- With the old prompt, none of six first replies found it (three by Sonnet, three by Haiku). With one sentence that asks for mistakes, all six did. This is one mistake in one program.
- In the full loop, Haiku then mended it in its first reply (+11.0 ± 1.0 points).
- In a full loop with the old prompt, Sonnet missed it. Evolution won 8.0 ± 1.6 points back with a second wrong change that made up for the first.
  Battles alone cannot tell a correct program from such a pair. The model has to read the code as well.
- `tests/test_pokemon_live.py` repeats this with a real model: `POKEMON_LIVE=haiku pytest tests/test_pokemon_live.py`.

### The loop covers five games ([P137](../experiments/plans/P137.md))

- Players are now judged in five games, and each game has its own evolving teams.
- It also tried one new setting of the look-ahead per cycle. This was removed later, see above.
- An edit in several places is also judged in parts, so that one bad part does not sink a good one.
- A new leader drops code that never changes a choice. An edit that rarely acts is no longer thrown away because a small sample missed it.

### Four short cycles of random edits showed no gain in the players ([P136](../experiments/plans/P136.md))

- The planner gained 0.2 ± 0.2 points in 5,000 new contests, and the other program never changed.
- The last teams beat the random ones they began as, by 30 ± 1 points over an even match. That is a low bar. They met no teams from outside.

### The parts now run as one loop ([P137](../experiments/plans/P137.md))

- Conversations with Sonnet and the tuning of all numbers used to be separate commands. Both now supply edits in every cycle.
- A new step looks for the best team of each game and for the best one under a random condition, such as "Water or Bug, no legendaries".
- Every few cycles the leaders meet Kakuna, alone and looking ahead. The run does not learn from the result.
- The run logs the processor time and tokens of each step, so we can see which source of edits gives the most for its cost.
- Small numbers used to become zero when tuned, because only five decimals were kept. They now keep four digits.

### Short runs cannot tell Sonnet from random edits ([P134](../experiments/plans/P134.md))

- At equal computing cost, three of eight Sonnet conversations changed the good planner, and one of eight random cycles did.
- Sonnet's mean gain was 0.06 ± 0.11 points higher, so the question stays open. Most short runs find nothing.
- From now on both feed one loop that records the cost and gain of each source. New experiments start as forks of that loop.

### Looking ahead helps once it guesses who the opponent is ([P133](../experiments/plans/P133.md))

- The look-ahead now holds a library of players. It gives more trials to those that would have done what the opponent just did.
- It won 5.3 ± 1.7 points more battles against opponents outside its library, and 6.3 ± 1.8 more when the opponent was in it.
- A battle takes about 7 seconds of computing instead of 0.03, so evolution cannot use it in every battle.
- In recorded positions, knowing the hidden team is worth more than knowing the opponent's program. Better guesses of the team come next.

### Ideas that looked good on a first pass did not hold ([P135](../experiments/plans/P135.md))

- A cost for switching gained 1.6 ± 0.7 points in 1,200 contests and lost 0.8 ± 0.4 in 4,000 new ones.
- All eight conversations with Sonnet opened with the real turn order, which lost 1.2 ± 0.1 points each time on average.
- Two small ideas that several conversations repeated also failed on 10,000 new contests. They gained 0.04 ± 0.05 and 0.21 ± 0.11 points.
- Next, the edit search runs for several cycles with two programs and evolving teams ([P136](../experiments/plans/P136.md)).

### Looking ahead did not help while the opponent is unknown ([P133](../experiments/plans/P133.md))

- Any evolved player can now look ahead. It guesses the hidden parts of the opponent's team eight times, plays every option out in each guess and picks one that does clearly better.
- With fair guesses it won 0.9 ± 1.8 points fewer battles than without, at about 250 times the computing time.
- With the opponent's real program in its trials it won 9.2 ± 1.7 points more. So most of the 12.5 points below came from knowing the opponent.
- Next we find out whether it must predict the opponent's next action or its later play.

### The search improves a good planner for the first time ([P132](../experiments/plans/P132.md))

- One cycle of random code edits, without a language model, won 1.2 ± 0.3 points more battles. The best conversation with Sonnet added 0.6 ± 0.2.
- Sonnet passed the retest and Haiku did not. One of Sonnet's three conversations made most of the gain, so the next one may add nothing.
- The random edits help in an odd way. They make the planner assume that it moves first, so it attacks more and heals less when slower. We do not know why that helps.
- Looking ahead could give much more. When the planner played its options out before choosing, it won 12.5 ± 3.4 points more battles. Those trials used the opponent's real program, so a fair player would gain less.
- Valuing repeated boosts less helped twice: once in Sonnet's edit and once in one written by hand.
- Kakuna has not played these programs yet.

### The edit search takes fewer lucky edits and loses fewer good ones ([P132](../experiments/plans/P132.md))

- Several agents audited the search. In made-up banks without any real gain, about 2.7 edits per cycle still joined, and expected gains were several times the true ones.
- Edits that win the rounds now go in again one after another in 1,000 new contests. An edit stays if it adds more than its length costs. The program must then gain more than two errors.
- What a conversation measured now counts in the bank. In made-up banks, 2.6 of 3 good model edits reach the program, and 1.1 did before.
- An endless program stops in about a second, programs cannot change the language for each other, and a cycle that is cut short loses no edits.
- Four game facts were wrong in some positions: sleep, toxic damage, Counter and Mirror Coat, and a player's own abilities.
- The search now skips edits already judged on the same program. With an unchanged program, 39% to 61% of a second cycle's random tree edits were repeats.
- Tree edits also reach sums and conditions beside brackets, which they used to pass over. The running check of the search started before these last two changes.
- Earlier runs had these faults. Their results stand as measured, but the edits they chose were partly luck.

### More guesses make the look-ahead player stronger ([P120](../experiments/plans/P120.md))

- `search` guesses what it cannot see and plays each option out. With 32 guesses it beat its usual 8 in 63.0% of battles [58.5, 67.5], on new matchups in Emerald and Gold.
- A battle took about 2.4 times as long. Shorter trials saved time, but could cost more than 5 points.
- New team searches that use this player should ask for 32. The default stays at 8 so that earlier studies can be repeated.
- It has not met Kakuna or the evolved programs with 32 guesses.

## 25 December 2026

### The first run that evolved players and teams together ([P126](../experiments/plans/P126.md))

- With a language model, the best player beat the one evolved with numbers alone: 53.8% [51.8, 55.7]. Its team beat P110's by 9.4 points [3.7, 14.5].
- It did not clearly beat the player it started from: 52.0% [50.0, 54.1], corrected p .0502. One run per arm.

### A language model now tries its edits before the search gets them ([P132](../experiments/plans/P132.md))

- `talk.py` lets a model edit a program, play it on past matchups, read what changed and try again, for up to four rounds.
- Its edits then join the bank with all others. New battles pick the winners, and evolution can tune or rearrange them.
- On a damaged program, Sonnet recovered 7.5 ± 0.6 of 9.1 points. Haiku found one main repair and stopped improving.
- On the hand-written planner, which has no planted faults, neither model found a gain that held on new battles (+0.1 ± 0.2 and +0.0). At 300 contests the error is as large as the effects.
- A conversation refuses to start from a program that fails the check. P126's best program does fail it, so our first test on a good program was void.

### Prompts show evidence in place of examples

- `edit.md` asks for small replacements, where `writer.md` (removed after 320a452) asks for whole programs.
- `ledger.py` adds up all judged edits. It marks lines where changes helped or hurt, and lists which choices did better than others.
- Example positions are typical ones. They used to be the most extreme, which were mostly luck.

### Edits are judged one at a time ([P132](../experiments/plans/P132.md))

- Only battles that an edit changes are played. The old way mixed many edits in one program.
- At equal cost the new set beat the old one by 1.0 ± 0.3 points over two banks. All of that gain came from one bank, and the error does not count how banks differ.
- Letting at most two clear winners join per round added another 2.1 points on average, with fewer edits.

### Letting teams change moves, items and spreads did not help ([P130](../experiments/plans/P130.md))

- The chosen teams won 4.0 points less on average with one player and 10.4 less with another, so each Pokémon keeps its fixed set by default.
- The cause is open. The wider search had no more battles to spend.

### Teams now come from member ratings alone ([P130](../experiments/plans/P130.md))

- Knockouts still supply the battles. The next teams are drawn from one rating per Pokémon, and winners no longer mate.
- The full method, with mating, beat an equally long random search. It did not clearly beat ratings only: 55.9% [47.9, 63.4] and 52.0% [43.6, 60.6] with two players.

### Things that did not work

- **Two trials of evolving whole programs** gave no real gain. Ratings had looked up to 7 points too high ([P127](../experiments/plans/P127.md)).
- **Kakuna as a teacher:** copying its single choices did not help our programs ([P129](../experiments/plans/P129.md)).
- **"Switch to the best teammate when…"** hurt as a general rule. Of the 12 best rules, two passed a test on new players. Both say to finish a foe off, and they mend weak players without a clear gain for a good one ([P131](../experiments/plans/P131.md)).

These tests had faults that we later found. [P132](../experiments/plans/P132.md) lists which results deserve another try.

### Players may no longer use names ([P127](../experiments/plans/P127.md))

- Generated players cannot name a Pokémon, move or item. They must use general facts such as speed, damage and health.
- Programs became syntax trees, so evolution can change rules as well as numbers.

### A language model improved a player ([P121](results/p121.md))

- Five rounds of rewriting gave a player that beat its hand-written start in 62.3% of battles, on teams it had not met.

### Evolved teams fit the player that chose them ([P110](results/p110.md))

- With other players, or against teams that people built, the teams we wrote by hand usually did as well or better.
- This is why players and teams should evolve together.

## Earlier

The [study index](results/frontier-studies.md) covers studies up to P108.
