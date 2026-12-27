# The earlier loop

This is how `bank.py` works. The current loop is on [the first page](README.md).
Two player programs and the teams of five games improve against each other in one loop, `bank.py`.
The numbers below are the settings of the long run (P137). Each run can change them in its `settings.json`.

## The loop

```text
state, saved after every cycle:
  leaders = {planner: program, race: program}     # one current program per line, plain JavaScript
  banks   = {planner: [edits], race: [edits]}     # edits still worth a look
  teams   = {game: 32 teams of 3 + a log of all team battles}
  players = every earlier leader, both starts, 3 old hand-written players

every cycle:
  for each line:
    # 1. A language model proposes edits
    prompt = program with notes on each line + state.md + past edits and their results
             + positions where changed choices won or lost + how strong people play
    repeat up to 4 times:
      Sonnet writes up to 3 edits, each a search-and-replace
      check: it parses, names no Pokémon or move, runs, reads only fields that exist
      play each edit on up to 3,000 contests; answer with the gain ± error and what changed
      the best edit joins the draft if its gain is over 2 errors
    edits that are not clearly bad go to the bank

    # 2. Tuning: which way should the numbers move?
    make 24 pairs of copies, all decimals moved by random factors, one copy up and its twin down
    slope of a number = mean over pairs of (gap between twins * how that number moved)
    three step sizes of "move all numbers along their slope" go to the bank

    # 3. Fill the bank up to 120 edits
    + random changes to the syntax tree: swap, drop, copy a part, take a part from the other line's leader
    + random changes to one number
    + parts of the model's edits, and the way back to the last 3 leaders, whole and in parts
    drop any edit that chooses the same as the leader in recorded positions

    # 4. Judge the bank, about 24,000 battles in 10 rounds
    each round:
      all live edits play the same new contests against the current draft
      two edits at most join the draft if their gain is over 3 errors, and they do not touch the same text
      the worse half is dropped
    last round: every edit with a gain above its cost joins

    # 5. Retest on new battles
    each accepted edit must add something again in 1,000 contests, one on top of the other
    the whole draft plays the leader in 2,500 contests. If it wins more than its extra code costs, it leads
    code that never changed a choice is cut

  # 6. Teams, for each game, 80 times
  two knockouts among the 32 teams; a random leader plays both sides
  fit one rating per Pokémon to all battles so far, with its uncertainty
  draw 32 new teams from those ratings; one team in three gets a random member

  # 7. Every second cycle, only to look
  best team per game, and the best under a random condition such as "no legendaries"
  leaders and starting programs against Kakuna, a trained network. No choice depends on it
```

## What one measurement is

```text
contest = (game, team X, team Y, luck, opponent)      # half of the teams evolved, half random
          two battles: the program has X, then the program has Y
opponent = 1/2 start or old player, 1/4 a current leader, 1/4 an earlier leader
gap  = 50 * sum over both battles of (health left of own team - of the other team), edit minus leader
cost = 0.5 points per 1,000 words of extra code
```

Only battles in which the edit chose differently are played again, since all others end the same.
Steps 1 to 4 count health left, which tells more per battle. The last check counts wins.

## What a player is

```text
act(state, notes) -> number of the action
state   = what rulebook.js computes from public information: health, damage each way, speed, effects of each action
allowed = arithmetic on the state. No names, no randomness, no files, limited steps
```

`race.js` scores each action by how it changes the race to knock the other out. The planner tries each action against
each reply, plays the duels out with simple formulas, and mixes the opponent's likely reply with its worst one.

## What evolves and what is given

| Evolves | Given by us |
| --- | --- |
| the code and numbers of both players | both starting programs |
| which three Pokémon stand together | each Pokémon's moves, items and stats |
| | `rulebook.js`: what a player can know, and all damage formulas |
| | the scoring, the settings, the prompt and the table of human play |

## Trying an idea, and looking at a run

Copy the folder of the run, change one setting or one part of the code, and continue both.
`python -m pokemon.evolve.progress RUN` draws the share of battles won against Kakuna, cycle by cycle, next to the starting program's.

## Where to be suspicious

- **Opponents are mostly our own.** A gain here need not be a gain against anyone else. In 5,000 new contests the
  leaders of the long run after five cycles beat their starts by 1.2 ± 0.3 points (planner) and 0.9 ± 0.3 (race).
- **`rulebook.js` is written by hand**, 520 lines with lists of move names, and it repeats what the simulator already knows.
  Its effects are bespoke: many fields stand for one move. [P139](../../experiments/plans/P139.md) replaces them.
- **Team ratings use every battle since the start**, also those played by leaders that are long gone.
- **One leader per line.** Nothing keeps a second, different way of playing alive.
- **Both sides of a team battle are played by the same program**, so a team is rated for how our players use it.
