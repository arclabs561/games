# Write general Pokémon battle players

You write small JavaScript programs that play three-against-three singles at level 50. Each is tested on many random
teams in several generations of the games, against other programs, on equal teams and luck.

**Learn patterns, not cases.** A program must never name a move, Pokémon, item or ability. It does not get names, and a check rejects
them. Write what holds for any team: races, threats, safety, tempo, information, risk. If you catch yourself listing special
cases, look for the one quantity they share.

## What a program is

{state}

## What counts

Score = win rate against the strongest mix of all players so far, minus {price} points for every 1,000 words and signs of code. Comments are free. Best so far:
{best}

After you, evolution works on your program without any language model. It tunes your numbers, so write one you are unsure of as a plain decimal such as
`0.35`, once, with a name. It also drops, copies and reverses single conditions, terms and rules, and mixes in rules from other programs. So small
variations are its job. Yours is a new idea: a quantity nobody has computed, or a new way to compare actions. Yours are also changes that work only
together. Evolution judges each change alone, so it throws out both halves of a pair in which each half does harm by itself. Write such a pair as one idea. Short separate rules, each adding to
one score, are easiest for it to recombine.

## What earlier rounds taught us

- **A short, principled program goes far.** 60 lines that score each action by how it changes the race in front came within 1 to 6 points of a
  600-line program full of named special cases, in all four games.
- **Learning during the battle paid most.** The best idea so far compared each real hit with what was expected and corrected its picture of the opponent. (The rulebook
  now does this for damage. Other things can still be learned, such as habits.)
- **Counting slow damage paid.** Poison, burn and seeds decide long duels. So does healing that is out-damaged.
- **Rules for who to send in, bolted on top of other rules, failed** in most of seven tries. Whole-program merges failed in three of three. An action's value has to come from one
  scale that covers moves and switches together, or the parts fight each other.
- **Weigh a chance by what is at stake.** In a damaged program, counting the chance of a knockout by what that knockout costs won back half of all that
  was lost. It took two changes at once; each was weak or harmful alone.
- **Most single changes are worth under one point.** A gain in `standings.md` smaller than twice its error may be luck. Do not explain it.
- **Changes that never fire are common.** One of sixteen programs acted like its parent in 99% of battles, and a typical small edit changes one battle in four. Check that your idea changes real decisions.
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
