# How players and teams evolve

Both begin at random and improve only by winning battles. `entities.py` is the loop.
An earlier loop, `bank.py`, improves two programs that we wrote; it has [its own page](bank.md).

```bash
python -m pokemon.evolve.entities OUT SEED WORKERS generations=120 size=48 cups=12 code=haiku human dollars=3  # Haiku writes the players, for 3 dollars at most
python -m pokemon.evolve.entities OUT SEED WORKERS generations=8 size=45                      # players are trees, no model
```

## Who evolves

An **entity** is a player with a team. Each has a genome of its own.

| | Player | Team |
| --- | --- | --- |
| Genome | with `code=haiku` a JavaScript program, `act(state, notes)`. Otherwise two trees of blocks: what to do, such as `(best a.damage)`, and whom to send in after a faint, such as `(best give[to,foe])` | six Pokémon, each with moves, item, ability, nature, training and inborn values |
| At random | a program that Haiku writes from nothing, or two random trees | any six Pokémon of the game, with any legal parts |
| Mating | Haiku joins two programs. Trees: where the parents' trees differ, the child gets either branch | one parent's team, with one to three members of the other's |
| One change | Haiku edits the program. Trees: replace, delete, wrap or copy a branch, or nudge a number | a new Pokémon, one new part of a member, or another one that begins |

A program gets no names. It is told what a move would do, not what it is called.

## One generation

```text
play      players that are trees play knockouts, half of them with teams that are dealt out at random. Programs play
          rounds in which nobody is out, and get another random team in each. With `human`, half of these are
          human teams, but in generations without new programs none. Two champions of the past take part
fitness   rounds won. The player counts for what it won with any team,
          the team for what it won with any player
select    the best two stay, all others die. If players are programs, one in six stays: each is chosen for how
          good it is, less for each one like it that was chosen before
mate      each child has two parents for its player and two others for its team, among all who ever
          lived. Only the best 24 of each kind can be parents, by all battles so far, and one spread
          better is four times as likely. Whoever has many like it among the living is drawn less
          Three in ten children take player and team from one entity
change    four in five children change, in the player once or in the team once or more
choose    this makes twelve trees, all of which play differently, or one program, and sixty teams.
          A forecast picks one of each
```

The **forecast** learns from all battles so far. It expects two players to be about as good if they choose alike in
recorded positions, and two teams if they share Pokémon or have similar stats and attacks. It costs no battles.

With `human`, the recorded positions are of random play and of good play. A new program that chooses in all of them as a
parent does is dropped as a copy, before any battle. When there were positions of random play only, 74 of 516 programs that
Haiku had written were dropped so, and 57 of these do choose otherwise in good play, in at most one position in 20.
Whether any of them was better than its parent is not known.

With `human`, teams also spar with human teams under the four best players of the run. These judge teams much alike, so
teams can come to fit one family of players. `coaches=A.js,B.js` adds players from outside, who lead teams there too and are
nobody's parents. Whether this makes better teams is not tested: of four candidates three were weaker than the players of the
run and one judged teams just like them. Kakuna must not choose the coaches, or it could not confirm what comes of them.

`trained=NET.pt` lets a trained network of `pokemon/ou` lead both teams in 8 of the 16 sparring battles (`LED`), and the best
players of the run lead the others (`coach.py`). It is nobody's parent and rates no player. All its battles of a generation
are played in step by one process (`crowd.js`), 128 in about 10 seconds. `POKEMON_OU` names another folder of code for the
network than `pokemon/ou`. **Use it when you want teams for a strong player.** The best teams of eight runs with it won 49.1%
with Kakuna against teams that people built, those of eight runs without it 36.5% (+12.6 ± 4.1). The networks are not in this
repository.

`usage=FILE` hints at what people use. FILE has Smogon's monthly statistics of the format as compact JSON, which are not in
this repository. A new move, item, nature, training or ability is then drawn as often as people have it on that Pokémon,
always in the first generation, ever more seldom until half of the run (`FADE`), and never after that. New Pokémon, parts
copied from other teams, and fitness know nothing of it. It is off by default. One part changed on each Pokémon of 96 finished
teams won 37.3% with Kakuna if drawn by usage, 32.8% if drawn evenly (+4.5 ± 1.2), and 39.3% unchanged. Whether whole runs get
better teams by it is not known yet.

`EARLY=12` in `entities.py` has programs written after each of the first 12 generations and none later, in place of every
fifth. `effort=low` asks the model to think less.

With `model=haiku`, Haiku writes some branches of trees, and `critic=sonnet` reads prompts and answers and says what to
improve. Selection never listens to a model, only to battles.

## How Haiku changes a program

`author.py` asks. The question is `brief.md`, and Haiku sees:

- how the game works: order in a turn, damage, chance, statuses, stat stages, items (`mechanics.md`). Tests hold every number in it to the simulator
- what every field of a position means, with its type and range (`state.md`, `fields.py`)
- a table of all moves that players meet, without names: type, power, accuracy, what each one does, and how many Pokémon have it
- the program, and for mating the other parent's
- its result against every opponent so far, hardest first
- up to five choices that cost it most, out of five battles that it did not win: the position, all that it could do and how it rated that, what was better and by how much, and a line for the turns between
- which kinds of choices lost or gained in all of those battles, and loops of switches
- below each costly choice, what the better kind of action was worth in all measured positions of the run where it could be taken
- if it is changed and not mated, the best rated program of those that beat it
- up to twelve earlier changes, a line for each: the change in short, how many choices it changed, and its share of battles won

`blame.py` finds those choices. It plays a battle once more and tries every other action, in copies in which guesses stand for what the program could not know and both programs play
on. A few guesses choose where to look, and 48 new ones give the number that is shown. The choices that cost most are exceptions: of 14 kinds,
none of the better actions gained clearly in all positions like them. That is why the third point from the end is there. In 15 battles this took 34 to 235 processor seconds each, 68 in the middle one.

With `shows=battles` it is the older question, about three times as long, with up to three whole battles turn by turn and the best program of those that won (`author.md`). With `shows=desk` Haiku may also ask before it answers: how the program rates its actions in
some turn, what another action would have come to, what was tried before, and how a change of its own does in 200 battles beside the program as it is (`desk.py`). None of these count for who lives.

The three were compared on 16 written programs. Haiku changed each several times, and every child played 800 battles that were paired with
those of its parent, with Emerald's own rules:

| Question | Answers that can be used | List price of one of these | Points gained by a child | By the best child, chosen in 800 other battles |
|---|---|---|---|---|
| battles | 48 of 69 | 1.8 cents | -0.1 ± 0.3 | +0.6 ± 0.3 |
| moments | 128 of 128 | 0.4 cents | +0.1 ± 0.2 | +1.2 ± 0.4 |
| desk | 64 of 64 | 0.5 cents | +0.2 ± 0.4 | +1.0 ± 0.4 |

No question is shown to make better players, so the cheaper one is used. The best was chosen from 3, 8 and 4 children per parent. One
change is worth about nothing on average, and what gains is to choose among several.

It answers in parts, all of which are in the trace:

```text
SEEN     what in the battles or the program leads to the change, quoted
CAUSE    why the program chose so
IDEA     the general rule that it misses
UNLESS   when that rule is wrong
CHANGE   what to change
EXPECT   in which positions it will now choose what instead
         and then the change itself, as text to search and replace
```

A program that names a Pokémon or move, breaks a rule or needs too much work goes back with the fault, up to three times. So does one
that is over ten lines longer than its longer parent, as programs, and with them the questions, otherwise doubled in five generations.
About half of the edits choose in all recorded positions as a parent does, and are dropped without a battle. When they were sent back, all became
different, and an answer then won 0.29 ± 0.17 points less than before.

An edit is also weighed by saved battles, which costs no new ones. They tell what each action was worth in positions that were measured, so an edit is worth about what its choices were worth there.
An edit that is probably worse by that goes back with the cases in which it loses most, and the best try is handed in. On 133 edits this
number had a rank correlation of 0.40 with the points that they gained in battles, a few big losses among them. Among the 68 edits that this check let through it had
none (0.01 for 47, -0.13 for 21). Those it stopped were not played, and the others differ by less than luck, so what it is worth is open. It has to be
measured on programs of another run, with the stopped edits too, before a run relies on it.

All of this is one conversation through the `claude` program (`talk.py`), without tools. The checks run here and their result is the next message, so
the model sees each earlier try and what was wrong with it. Nothing before is ever rewritten, so the cache holds: in a measured conversation the
second message read all 24,055 tokens of the first from it.

A dearer model did not write better edits. Of 16 programs, three edits each, Sonnet's gained 0.09 ± 0.26 points more per answer than
Haiku's in 1,200 paired battles each, at 25 times the list price. Those that played cost 0.55 points with Haiku and 0.24 with Sonnet on average. How
many choices an edit changes says little of its worth (rank correlation -0.19, 60 edits).

At most sixteen children per generation get a new program. The others have a parent's and differ by their team, because teams
cost battles but no questions. Entities with the same program share one rating.

Programs are written after one generation in five. After the others only teams change (see [below](#can-teams-get-as-good-as-human-ones)).

## How one player came about

From the trace of a run without a language model. It wins 82 to 87% against `(best a.damage)` with teams from another run.

```text
#22   born at random   (when (or foe.active me.canHeal) ... (best (+ a.damage (if a.attack memory[1] (+ give[to,foe] -0.76)))))
                       a good rule, under a condition that is nearly always true. It wins little
#229  mated            (when me.status=badPoison ... the same rule)      now the rule is used nearly always
#277  mated, nudged    -0.76 -> -0.668                                   how much harder a teammate must hit
#315, #391, #401       mated three times                                 other branches come and go around it
#468  one change       memory[1] = -(take[me,foe] - 1.25)                it leaves sooner when much damage is coming
#496  mated            the best of the last generation
```

A team is mated by members. This child has Starmie from its second parent:

```text
#190  Chikorita  Latios   Gyarados  Metang  Kabutops  Smeargle
#217  Meganium   Politoed  Sunkern  Starmie  Breloom   Raikou
#230  Chikorita  Starmie  Gyarados  Metang  Kabutops  Smeargle
```

## Islands

`islands=main,challengers,young` runs several populations side by side. On `main` everybody plays everybody.
Challengers only play recent champions of `main`, to find their weak spots. `young` begins anew after each meeting.
A name such as `gold` makes an island for that game. Every three generations the best of each meet and some move.

## What a run leaves behind

A folder of structured files with every genome, parent, coin, candidate, battle and prompt. Its `README.md` lists them.
Begin with `story.md`, the run in words, and `progress.jsonl`, a line per generation with how good players and teams are,
also against human teams, what the model did, time and cost.

With `human`, the teams of a run are in `best.json`, the best first. All that live at the end meet the same 100 human teams of
the training set from both sides, led by the best living player. The rating of a run is a worse guide: over 24 runs of 120
generations the eight best by such battles won 1.3 ± 0.6 points more than the eight best by rating. That was on 49 validation
teams with our best new player on both sides, and just over what was asked for beforehand (2.24 errors, 2.07 needed).

## Is it real?

- **Luck control:** `luck` draws who lives and breeds by lot. What still happens is not evolution's merit.
- **Dummy genes** do nothing. A gene that spreads no faster than they do was only lucky.
- **Exams** use fixed opponents and are never used for breeding: random teams first, then teams that people built.

**Teams decide what good play is.** In the first run with written players, teams stayed near random. From the first two
generations to the last two, its players fell from 47.6 to 42.2% (-5.4 ± 1.5) against the same opponents with the human
teams of the exam. With the run's own teams they stayed about level (+1.1 ± 2.1). Teams that evolved alone for 14 generations were no better at telling who plays well.

With `human`, half of the knockouts are played with teams that people built. Players are judged by those and teams by the
others. A human team is never a parent. There are 200 for this and 200 others for the exam, and no two across the halves
share more than three Pokémon. For 16 programs, this is how the run's view of a player agreed with its strength in the
exam (1 is perfect, 0 a guess, 0.8 what the exam agrees with itself):

| Judged by battles with | Agreement |
| --- | --- |
| human teams | 0.55 |
| evolved teams of the same run | -0.04 |
| both together | 0.26 |
| evolved teams, in a run without human ones | -0.11 |

Each new program also has a trial of 360 battles with human teams before parents are chosen. The eight best older programs
play the same contests again, so none stays the best because it was lucky once. Knockouts alone gave a program about 50
battles, and then chance moves its result by as much as good and bad programs differ.

A battle counts by the health left on both sides, not only by who won. With the same contests for all who are compared,
one battle then tells 3.4 times as much about a player.

### What may be used for what

| Human teams | In the code | Who learns from them |
| --- | --- | --- |
| training, 200 | `human_teams("training")` | evolution, in every battle against human teams |
| validation, 200 | `human_teams("exam")` | people, who choose by them how the loop should be |
| test, 101 | `final_teams(why)` | nobody. They confirm what was chosen |

No team shares more than three Pokémon with a team of another set. The first two are older than this table. Many choices
were made by the second, such as 128 sparring battles, so a result with it is a little too good for whatever was chosen by
it. Each look at the third is written to `final-looks.jsonl` in the runs' folder with its reason, as a set that is looked
at again and again becomes one more validation set.

This does not keep everything apart. People use the same standard sets: 40% of the Pokémon in the validation teams and 35%
in the test teams are in a training team with the same moves, item and nature. So these are new teams and not new sets.
There is also only one judge much stronger than our players, Kakuna, for choices and for the last word alike. Nothing
breeds by it.

`python -m pokemon.evolve.outside_teams TEAMS.json OUT` plays finished teams with Kakuna against validation teams.

## Can teams get as good as human ones?

**Every number below in which Kakuna plays both sides is in doubt.** Found on 30 December 2026: `kakuna_server.py` gave both
seats one memory of the opponents seen so far and of whether one of them slept or was frozen. So each side was told a mix of
its own team and the other. Both arms of a comparison had the same fault, so differences may stand, but that is not shown.
The main ones are being played again with one memory for each seat. Battles with Kakuna on one side only, and all numbers of
our own players, are not touched.

Not yet. In a trial of teams alone they did, but only with the player that they had evolved with. That player leads both
sides here, and the human teams are 30 of the exam:

| Teams | Different teams tried | The best win against human teams |
| --- | --- | --- |
| the 8-generation run below | 390 | 0 to 7%, 1% on average |
| trial, children picked blindly | 1944 | 14% |
| trial, children picked by the forecast | 1944 | 25%, then down to 8% |
| the same, half of the battles against human sparring teams | 1944 | 52% |
| other human teams | | 46 to 50% |

One seed each, and the best eight teams of a generation. Without sparring, teams learned to beat each other.

The two sides were built for different rules. The human teams keep those of gen3ou on Pokémon Showdown, which bans Latios, one-hit knockouts and Double Team among others, plays
at level 100 and lets only one foe sleep at a time. Emerald's own tournament allows all of that at level 50. With `rules=gen3ou` a run plays by Showdown's rules, for a fair
comparison with human teams.

With three other players on both sides, the teams that won 52% won 27 to 30%. Human teams win 51 to 53% with all four.
So in a run the four best players take turns at leading every team, and `progress.jsonl` tells how teams do with a player
from outside and with the run's own best.

The whole loop with eight programs that were ready was slower. After 40 generations its best teams won 32% with the player
from outside and 17 to 20% with three others, and six species filled 91% of all places. To see what helps, 18 short runs of
14 generations each had one part taken out. This is how the best eight teams of each then did with four players, against
50 human teams of the exam:

| Taken out | Seeds in which the run was worse without it | Health left without it, against with it (in percent, 0 is even) |
| --- | --- | --- |
| choosing those that differ | 3 of 3 | -59 against -50 |
| counting the health left, not only wins | 3 of 3 | -57 against -50 |
| the same four leaders for all teams (each had its own player) | 2 of 3 | -51 against -50 |
| one knockout in a team generation (three were played) | 1 of 3 | -49 against -50, and 30% slower |

Three seeds are few: the first two are likely to help, the others show nothing. A new Pokémon that kept the item, nature and
training of the one before it did no better either, and is not in the code.

This loop was no better than the older one after 40 generations: with three seeds its best teams won 29, 13 and 24% with the
player from outside and 13% on average with three others, where the older one had 32 and 19%. But only half as many teams
were born, as half of all lived on. By the number of teams born both, and the trial, got better at about the same pace.

To see what a birth is worth, children of a run's best team with one blind change played the same battles as it:

| Change | Mean, in percent of the health | How much children truly differ |
| --- | --- | --- |
| one new part (move, item, nature, ...) | -1.5 to 0.5 | 1.6 |
| 3 to 8 new parts at once | -7 to 1 | 2 to 6 |
| a random new Pokémon | -8 to -15 | 4 |

A team's 16 battles have an error of 5 to 7, so one new part cannot be seen, and most new Pokémon are a lost birth. Three
changes came of this, each against the same six seeds, 14 generations each with as many battles as before:

| Change | Better by, in percent of the health | Seeds |
| --- | --- | --- |
| random teams in several rounds, in place of a knockout | 7.0 ± 3.4 | 4 of 6 |
| more changes at once, and few new Pokémon | 7.9 ± 3.6 | 4 of 6 |
| one in six lives on, in place of half | 11.2 ± 5.7 | 5 of 6 |
| all three | 5.0 ± 3.0 | 4 of 6 |
| all three, with six new seeds | 3.5 ± 2.5 | 3 of 6 |

The last line is the fair one, since the others share runs that happened to be poor. So the gain is small, and not certain.

Three times as many generations made far more difference. After 120 of them, with 4848 teams born, the best eight teams of
three runs won 68, 71 and 50% with the player from outside, and 38 to 70% with three others. But with Kakuna, a trained
network that is much stronger, on both sides they won 32, 29 and 31% (one error is 4), where the average human team is at
about 50. So they are good for the players that they evolved with, and worse than human teams in strong hands. These runs
kept Emerald's rules, and one-hit knockouts gave part of what they won.

Three more runs of that size played by the rules that human teams are built for (`rules=gen3ou`, 98 human teams of the exam):

| Both sides led by | The three runs | The average human team |
|---|---|---|
| Kakuna | 39, 36, 34% | 47% |
| the player from outside | 61, 54, 67% | 48% |
| three others | 45 to 66% | 48 to 50% |

One error is 3 to 4 points for a run and 2.1 for human teams with Kakuna. Together the runs are 10 ± 3 points below human teams with
Kakuna, so the other rules were not the main reason. The teams of earlier generations, best eight of each run, tell more:

| Generation | 20 | 40 | 60 | 80 | 100 | 120 |
|---|---|---|---|---|---|---|
| Kakuna | 6 | 14 | 31 | 28 | 29 | 36% |
| the player from outside | 20 | 40 | 52 | 55 | 57 | 60% |

From generation 40 to 120 both gained the same, 22 ± 3 and 21 ± 2 points. So the teams do not just fit the players that they evolved with
better and better, and what they learn holds in strong hands, but most of it came by generation 60. A better player takes away
most of their lead: with the player from outside on both sides they were 7.7 ± 2.5 points better than human teams, and
1.1 ± 2.8 when it looked one turn ahead. That change of 6.5 ± 3.2 is likely and not certain. Perhaps weak players leave the
weak points of a team unpunished, so that nothing is bred against them. This is not tested.

Few generations are bad, however many teams there are. Runs of three shapes had about as many births (4824 to 4992), three of
each:

| Both sides led by | 192 teams, 30 generations | 48 teams, 120 generations | 24 teams, 240 generations |
|---|---|---|---|
| Kakuna | 14, 17, 25% | 39, 36, 34% | 27, 34, 34% |
| the player from outside | 39, 39, 59% | 61, 54, 67% | 57, 65, 67% |

With Kakuna the 192 teams are 17.8 points behind the 48, with an error of 4.8 between starts. The 24 teams are 5.0 behind, with
an error of 3.9, so they are not shown to be worse, and there is no sign that they are better. The wide runs were still more
different at the end, with 21 to 29 species alive instead of 9 or 10.

The records of these runs showed where births were lost. The choice among the 60 teams that are made for each child hardly
followed what the forecast expected, the forecast knew nothing of single moves, and 6% of the children were copies. With all
of that changed, runs of 14 generations were better by 7.8 ± 4.4% of the health, in 5 of 6 seeds, and won 15.5% of battles
instead of 9.4. Two seeds gave most of it. It was also meant to keep teams more different, and there it failed: two teams
share 3.4 of 6 species instead of 3.0, as a better choice also agrees more on what is good.

At full length, 48 teams and 120 generations from the same three starts, the changes helped with written players and not clearly
with Kakuna:

| Both sides led by | Before | With the changes | Difference, and its error between starts |
|---|---|---|---|
| Kakuna | 39, 36, 34% | 47, 22, 52% | 4 ± 9 |
| the player from outside | 61, 54, 67% | 76, 59, 70% | 8 ± 4 |
| `fresh-61`, a program that did not lead the battles with human teams | 48, 45, 60% | 81, 60, 73% | 21 ± 6 |

Twelve more starts with the changes ended at 33 ± 2% with Kakuna. All fifteen are then 1.8 points behind the three from before,
with an error of 2.9, so nothing shows that the changes help a strong player. The twelve ran a slightly later version, in which
teams that live long stay in the list of parents. They were not played with the player from outside.

### A run settles on six species

The best eight teams of each of the six runs with 48 teams are variants of one team, with the same six species. Half of all teams
first had one same six by generation 15 to 27 in four of them, and by 67 and 68 in the others. After that 2469 children were born
with other species, and only twice did one of these take over. Probably a new Pokémon loses because nobody has worked on its
parts, while the old one has been improved for many generations, even if the new one could become better.

Improving the six still pays. Two runs of 24 teams had the same six at generation 120 and 240, and won 12 and 16 points more
with Kakuna at the end. But a run hardly leaves what it chose while its teams were bad. So three runs say little about a method:
to see a difference of 10 points with Kakuna takes about 15 starts for each. The written players give some guide to which run
is good. Over the nine runs of 48 or 24 teams the player from outside agrees with Kakuna with a correlation of 0.69, but the 95%
interval is 0.04 to 0.93.

### A finished run has little left to gain

Everything tried on finished runs gained little or nothing:

| Tried | Result |
|---|---|
| 40 more generations, from the best of three runs (47%) | 42% with Kakuna, three repeats |
| the best 16 teams of each of three runs, mixed (`founders=RUN,RUN`), 40 generations | 43% with Kakuna, three repeats |
| 160 single changes to a team, the best 16 tested on other opponents | -0.7 to +0.7 points for six teams |
| one new Pokémon, whose parts alone are then improved | +2.0 ± 1.1 points for 91,000 battles, two thirds of a run |
| the best eight teams chosen by some 400 battles each, not by the rating of the run | +2.2 ± 1.5 points with Kakuna. Later +1.3 ± 0.6 with our best new player over 24 runs, and now the default |

The two results on changes are with the player from outside. The rating of a run hardly orders the teams that live at its end:
it agrees with 400 battles at 0.06 where 1 is perfect, as most teams live for one generation and 16 battles with human teams.
But the differences that it misses are small for Kakuna.

What differs is the start. With Kakuna the fifteen runs of the last kind ended at 22 to 52%, where the average human team is
at 47 ± 2.

It is not shown that a good start can be told early. In twelve runs the share of battles that the living teams won against human ones at
generation 40 agrees with Kakuna at generation 120 at 0.14, with a 95% interval of -0.47 to 0.66. More than 0.50 was asked for
beforehand. Twelve runs would miss an agreement of 0.5 about half of the time. At generation 120 the same share agrees with
Kakuna at 0.77 (0.36 to 0.93), so it is a fair guide to which finished run is good.

The run that this share named as the best of the twelve, before Kakuna played, won 36.5 ± 3.0% of 392 new battles. That is 10.1 ± 3.1
points below the average human team, so the loop does not yet reach it. The run with Kakuna's own best result won 43.8 ± 3.3%.

A team needs many tries because much has to be right at once. This is what is left of human teams when one part of every
Pokémon is drawn at random: all moves 10%, inborn values 33%, items 35%, training 39%, one move 42%, nature 45%, all but
the species 1%.

So each team of a run plays against human teams of the sparring half in every generation. The forecast is told who won and
not what those teams consist of.

**How many such battles?** 16 for each team and generation, in long runs. More of them make a generation better and also
slower, and in the same time neither number is shown to be better. Six finished runs first went on for 20 generations with
each number. The eight best teams of each then met 98 human teams of the exam:

| Who plays both sides | Finished run | 20 more generations with 16 | With 128 | 128 less 16 |
| --- | --- | --- | --- | --- |
| our best new player | 61.5% | 61.8% | 70.1% | +8.4 ± 1.7 |
| Kakuna, mended | | 30.1% | 40.8% | +10.7 ± 2.8 |

The first error is over the six runs, the second also has the luck of the foes, who were the same for all runs. Until 30
December Kakuna's two seats shared one memory, and the gain was given as 7.0.

More battles could also only have made the choice of the eight best better, as ratings are surer with them. That is a small
part: with our best new player all 48 living teams of a run gained 6.3 ± 1.5, and the eight 6.9 ± 1.9 in the same battles
against 49 of those human teams. The rating of a run hardly orders its living teams: it agrees with new battles at 0.01 on
average with 16 battles and 0.31 with 128 (1 is perfect), and the eight best win less than one point more than all.

Late in a run only a quarter of the differences between teams in 16 battles were real, the rest was luck. But a generation
with 128 costs about four times the processor time.

**In the same time they are level.** The six runs with 16 battles went on to 79 generations, which took as long as 20 with
128. In both arms the eight teams were chosen anew, by battles of all 48 with 100 training teams:

| Who plays both sides, on validation teams | 79 generations with 16 | 20 with 128 | 128 less 16 |
| --- | --- | --- | --- |
| Kakuna, the eight, mended | 38.5% | 40.5% | +2.0 ± 3.8 |
| our best new player, all 48 | 67.2% | 69.6% | +2.3 ± 2.3 |

The rule from before was to go back to 16 unless 128 is ahead here. The truth may still be 5 points on either side. A run with
16 battles therefore needs its generations: from 20 to 79 all 48 teams gained 4.0 ± 2.2 points with our best new player. All
this is from runs in which nobody writes players. Programs are written after every fifth generation, so that more
generations also ask more questions of a model. Average human teams, at about 47% with Kakuna, are still better.

**What did not help:** to expect children to be nearer to their parents, so that a rating leans more on relatives. A child
may now differ from the mean of its parents by 1 in log-odds, give or take. With 0.05 to 0.5 instead, ratings from 16
recorded battles a generation agreed no better with the other 112 (at most +0.03 ± 0.03), and the eight best were no better.

## Has evolving helped written players?

Yes, a little in long runs: the second gained 2.7 points of 100 battles on teams that nothing was chosen by, and the first
probably 2.3, which is not confirmed. In short ones it made the average player better and the
best one not.

The long run had 120 generations under Showdown's rules, the same eight strong first players as twelve runs before it, and
Haiku changed or joined players after every fifth generation until 2.88 dollars were spent: 266 questions, 225 new
programs. Against the seven other first players, with human teams of the exam, the run's best new player won 57.0 ± 0.7%
and its best first player 50.9 ± 0.7%, so it gained 6.1 ± 0.9, or ± 1.0 if battles that share a team count as related.

**The 101 test teams, which nothing had been chosen by, did not confirm this.** The rule was written beforehand: half of 400
pairs of teams choose the best first player, the other half judge, and the gain has to be over three errors. It was 2.8 ±
1.9 there and 2.3 ± 1.3 in all pairs. The same first player came out best as in the run. The new player did win more than
half against each of the eight, 52.6 to 59.4 ± 1.6%, and 54.9% against the best of them. So it is probably better than those
it came from, but by less than the validation teams said.

**The run went on** for 120 more generations and 2.87 more dollars, with 128 sparring battles for each team and one player
from another run among its first ones. On validation teams its best new player won 60.7% against the same eight first players
and the best of the run before 55.6%: 5.0 ± 0.9 more, over the three errors that were asked for, and 54.7 ± 1.5% head to
head. **On the test teams this held at about half the size:** 58.2% and 55.5%, 2.7 more over 1,200 pairs of teams, and more
against each of the eight. The error is 0.6, so this is confirmed by the rule from before. It covers the luck and the choice of
teams and not another run, which could come out otherwise.

On validation teams the best player of the first run later won 53 to 54 ± 1.5% against the best first player and against the best
of 100 that were written from nothing, under both sets of rules. 41 written changes lie between it and the first players,
and 30 of these joined two programs.

Its teams did not gain. With Kakuna the eight best won 33.7 ± 3.6%, the twelve runs before it 33.0 on average, and average
human teams 46.6 ± 2.1%. A reason can be seen by letting one player lead both sides of the same battles, those of the 13
runs' teams against human ones:

| Who plays both sides | Evolved teams win | Agreement with Kakuna over the 13 runs |
| --- | --- | --- |
| `race.js` | 65.4% | 0.74 |
| best first player | 67.0% | 0.83 |
| best new player | 61.5% | 0.81 |
| Kakuna | 33.0% | |

All our players rate the runs in much the same order as Kakuna does, but find evolved teams better than human ones, where
Kakuna finds them worse. The better player is nearer by 5.5 ± 0.9 points and still far away. So teams learn to win among
players like ours. This is one run, and it could have shown a gain of teams only if that had been above 16 points.

The short runs, against the best of 100 that Haiku wrote from nothing, with the same opponents:

| Run | Flaw | Best evolved minus best of 100 |
| --- | --- | --- |
| 5 generations, own teams only | near random teams decided who plays well | +0.5 ± 2.1 (older, 13 exam teams) |
| 8 generations, with `human` | programs were drawn as parents nearly by lot, 0.04 in log-odds better than all, the best tenth 0.30 | +1.9 ± 2.0 |
| 8 generations, better programs preferred | none known | -0.3 ± 1.8, and 46.9 ± 2.0% head to head |

In the last of these, programs born from its parents won about 54% and those from nothing 49.2 ± 0.7%. That gain came in the
first generation. After it, not one of 49 new programs was clearly better than its better parent.
A run now sounds an alarm when parents are hardly better than those who could have been.

Looking one turn ahead (`ahead.js`) did help: +9.8 ± 2.3 with 8 guesses of what is hidden and +6.8 ± 1.9 with 24, over the
same 400 battles against `race.js`, where the player alone won 56.8%. All of 12 other players gained too, 10.4 ± 1.4 on average,
and the best ones stayed the best. So players evolve without it, and it is put around the winner of a run.
Against Kakuna, a strong neural player from outside, it matters whom it expects. With four of our programs as possible opponents
and the mean over them (`library` of four, `cover: 0`), the player won 19.1% instead of 15.8%: +3.4 ± 0.8 over 4,000 battles each, by a rule
written before. With itself as the only expected opponent the gain was +2.0 ± 1.0, and weighing the worst case (`cover: 0.5`) added nothing.

It compares the positions it reaches by the health left on both sides. Haiku also wrote 16 functions that say who is likely
to win from a position. They told winners apart about as well as health does (0.78 to 0.80, health 0.785, where 0.5 is a
guess), but none played better than it in 40 to 80 battles, and most played worse, because they made the player switch too often. The
look-ahead also needs its margin: if it leaves the program's own choice for any small gain in health, it wins 17.5 ± 7.3% less.

## What we know about making a better program

Sixteen programs that Haiku wrote from nothing each had children in different ways. The gain is in percent of battles won
against the same two opponents with human teams, child minus mother, with children that choose otherwise at all.

| Way | Children | Mean gain | Better by two errors | Worse by two errors |
| --- | --- | --- | --- | --- |
| Blind merge of two programs, difference by difference | 7 (8 more did not run, 1 was no different) | -39.6 ± 8.2 | 1 | 6 |
| Blind change of one place | 9 | -6.4 ± 4.6 | 0 | 3 |
| Haiku changes it, without battles | 14 | -0.3 ± 0.5 | 0 | 0 |
| Haiku changes it, with battles | 13 | -0.2 ± 0.9 | 1 | 1 |
| Haiku is asked for a large change | 13 | -5.9 ± 4.1 | 0 | 1 |
| Haiku joins two programs | 16 | +1.1 ± 2.7 | 3 | 2 |
| the same with the limit on length | 16 | -1.2 ± 1.9 | 1 | 3 |
| Sonnet changes it, with battles | 15 | +2.1 ± 1.0 | 2 | 0 |

So blind merging is for trees and teams, not for programs. Single changes by Haiku have not been shown to gain in the ways
tried so far. Its matings vary enough to choose from: compared with the middle of both parents they gain 1.3 ± 2.2.
In a later test with 1,200 battles for each child it was 0.2 ± 0.4, and most children were nearly copies of the first parent. Notes on
each part of a program, passed on to the child, made children more of a mixture. Their gain of 0.40 ± 0.26 is not shown.

Several rounds help programs that are not good yet. Haiku saw a table of what each action in recorded positions was worth,
played on to the end many times. After five rounds 16 programs won 1.7 ± 0.5 more. The eight strongest gained nothing:
-0.9 ± 1.4 when the table chose which change to keep, and 0.3 ± 0.7 when 800 battles chose.

Is going on better than asking as often at once? Eight programs were each changed 48 times in two ways: in six rounds of
eight, where the best child goes on if it beats its parent, or all from the first program, where the best of the 48 is
kept. 800 battles beside the parent chose, and 3,200 others with new teams and opponents gave these gains:

| Way | Points gained | After rounds 1 to 6 |
| --- | --- | --- |
| Six rounds of eight | +2.5 ± 0.8 | +0.2, +1.0, +1.5, +1.7, +2.1, +2.5 |
| 48 at once | +1.1 ± 0.4 | |
| Rounds less at once | +1.4 ± 0.8 | |

The errors are over the eight programs. Rounds help, but are not shown to be better than asking at once: that needed 2.4
errors, and this is 1.7. All programs met the same teams, and with the luck of these counted too the errors are 0.8, 0.5
and 0.9. Then the gain of 48 at once is not shown either. One program alone gained 6.6 points more by rounds, the other seven 0.7 on
average. All 704 questions cost 1.14 dollars at list price. In each round the kept child had gained 1.4 points in the
battles that chose it and 0.5 in the others.

The program that came out best was then played against nine others in new battles. It beat its own first version (56.6 ±
1.5%) and six more, but not clearly the two best earlier ones (52.1 ± 1.5% and 52.1 ± 1.6%).

**Does the model go in circles?** Hardly. In two long runs with 430 written children, 3 to 4% of their new lines had been in
an older ancestor and were deleted since. A [study of 121 other runs](https://arxiv.org/abs/2605.20086) found about 30%. In 17 of
the 430 only numbers changed.

**How often is a change refused?** Haiku was asked 516 times in these runs. 55 replies could not be used, 41 of them as the program
was too long, and 9 questions gave nothing after the second try. Would a linter find more? `oxlint` and a search for fields that
no position has were tried on the 439 programs that played: no undefined name, no unreachable code and no wrong field. 18 had
something unused and three the same key twice, which changes nothing. So there is no linter in the loop.

## Files

| File | What it does |
| --- | --- |
| `entities.py` | who lives where, and when |
| `arena.py` | battles, ratings, exams |
| `birth.py`, `forecast.py` | parents, mating, changes, and which child is born |
| `author.py`, `brief.md`, `author.md`, `fields.py` | players that a language model writes |
| `blame.py`, `blame.js`, `rated.js` | which choices lost a battle, and how a program rates its actions |
| `apart.py` | what a program does more or less often than good ones in the same positions |
| `desk.py` | what a language model may ask and try before it answers |
| `grow.py` | the language of players that are trees |
| `universe.py` | what a legal team is |
| `ideas.py`, `idea.md` | branches of trees from a language model |
| `record.py`, `critic.md` | the trace, and its critic |
| `rulebook.js`, `view.js`, `state.md` | what a player can see |
| `battles.py`, `worker.js`, `trace.js`, `talk.py` | running battles and language models |
| everything else | the [earlier loop](bank.md) and its studies |
